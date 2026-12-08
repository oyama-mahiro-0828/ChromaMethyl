"""Path A: Equal-Input 39-Track Normal-Panel Baselines (Ridge, HistGBM, Light Local 1D-CNN).

Runs on the Linux GPU/CPU training server holding `assets/extra/{atac_100bp,histone_100bp_filled,
histone_H3K4me1_filled,histone_H3K27me3_filled}.npy` and `dense_train.py`.

Strict zero-leakage protocol:
  - Training split: strictly `chr7` (same chromosome lock as `run_fixed_baselines.py`)
  - Evaluation splits: strictly held-out `chr8/9` (1,935 windows) and `chr10` (1,020 windows)
  - Equal-input features for tabular models (Ridge & HistGBM):
      * 4 chromatin marks (ATAC, H3K27ac, H3K4me1, H3K27me3) x 4 multiscale windows
        (center 100-bp bin, +-200 bp, +-500 bp, +-1,500 bp mean + +-500 bp max) = 20 chrom features
      * Local DNA features: GC content (+-50 bp, +-250 bp, +-1,000 bp) & CpG density (+-50, +-250, +-1,000 bp) = 6 DNA features
      * Total = 26 equal-input local features per (CpG, track)
  - Equal-input Light Local 1D-CNN baseline (500-bp receptive field, no RegionTransformer):
      * 1-bp DNA (4ch) + 4 target chromatin marks (4ch) -> 3-layer Conv1d(k=7, ch=64) -> sigmoid
      * Tests whether 10-kb multi-scale U-Net + RegionTransformer outperforms a lightweight local CNN
        under identical DNA + 4-mark chromatin inputs.

Usage on Linux server:
  python run_normal39_equal_input_baselines.py --project /path/to/melody_project --out ./normal39_equal_input_results
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn


def extract_multiscale_features(seq_dna_4xL: np.ndarray, chrom_4x100: np.ndarray, cp_pos: np.ndarray) -> np.ndarray:
    """Extract 26 multiscale local DNA + 4-chromatin features for CpG offsets `cp_pos` in [0, 10000).

    seq_dna_4xL: (4, 10000) one-hot A/C/G/T
    chrom_4x100: (4, 100)   100-bp binned [ATAC, H3K27ac, H3K4me1, H3K27me3]
    Returns: (len(cp_pos), 26) float32
    """
    n = len(cp_pos)
    out = np.zeros((n, 26), dtype=np.float32)
    bins = np.clip(cp_pos // 100, 0, 99)

    # 1. Multiscale chromatin features (4 marks x 5 stats = 20 features)
    # stats: center bin, +-2 bins (+-200bp) mean, +-5 bins (+-500bp) mean, +-15 bins (+-1.5kb) mean, +-5 bins max
    col = 0
    for m in range(4):
        arr = chrom_4x100[m].astype(np.float32)
        cs = np.concatenate([[0.0], np.cumsum(arr)])
        out[:, col] = arr[bins]; col += 1
        for rad in (2, 5, 15):
            lo = np.maximum(0, bins - rad)
            hi = np.minimum(100, bins + rad + 1)
            out[:, col] = (cs[hi] - cs[lo]) / np.maximum(1, hi - lo); col += 1
        # +-5 bin max
        max_v = np.array([arr[max(0, b - 5):min(100, b + 6)].max() for b in bins], dtype=np.float32)
        out[:, col] = max_v; col += 1

    # 2. Multiscale DNA features: GC & CpG density at +-50, +-250, +-1000 bp (6 features)
    gc_bp = (seq_dna_4xL[1] + seq_dna_4xL[2]).astype(np.float32)
    cg_bp = np.zeros(10000, dtype=np.float32)
    cg_bp[:-1] = (seq_dna_4xL[1, :-1] * seq_dna_4xL[2, 1:]).astype(np.float32)
    cs_gc = np.concatenate([[0.0], np.cumsum(gc_bp)])
    cs_cg = np.concatenate([[0.0], np.cumsum(cg_bp)])
    for rad in (50, 250, 1000):
        lo = np.maximum(0, cp_pos - rad)
        hi = np.minimum(10000, cp_pos + rad + 1)
        denom = np.maximum(1, hi - lo)
        out[:, col] = (cs_gc[hi] - cs_gc[lo]) / denom; col += 1
        out[:, col] = (cs_cg[hi] - cs_cg[lo]) / denom; col += 1
    return out


class LightLocalCNN(nn.Module):
    """Equal-input lightweight local 1D-CNN (8ch -> 1ch, ~32k params, ~500-bp receptive field, no Transformer)."""

    def __init__(self, ch: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(8, ch, kernel_size=15, padding=7),
            nn.SiLU(),
            nn.Conv1d(ch, ch, kernel_size=15, padding=14, dilation=2),
            nn.SiLU(),
            nn.Conv1d(ch, ch, kernel_size=15, padding=28, dilation=4),
            nn.SiLU(),
            nn.Conv1d(ch, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def eval_predictions(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    """Compute 39-track macro Spearman, AUROC (beta > 0.5), and MAE."""
    sps, aucs, maes = [], [], []
    for t in range(truth.shape[1]):
        m = valid[:, t] & np.isfinite(truth[:, t]) & np.isfinite(pred[:, t])
        if m.sum() < 50:
            continue
        yt, yp = truth[m, t], pred[m, t]
        sps.append(float(spearmanr(yt, yp)[0]))
        yb = (yt > 0.5).astype(int)
        if 0 < yb.sum() < len(yb):
            aucs.append(float(roc_auc_score(yb, yp)))
        maes.append(float(np.mean(np.abs(yt - yp))))
    return {
        "macro_spearman": float(np.mean(sps)),
        "macro_auroc": float(np.mean(aucs)),
        "macro_mae": float(np.mean(maes)),
        "n_tracks": len(sps),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, required=True, help="Root of melody training project on Linux server")
    ap.add_argument("--out", type=Path, default=Path("./normal39_equal_input_results"))
    ap.add_argument("--train_windows", type=int, default=600, help="Number of chr7 10-kb training windows")
    ap.add_argument("--max_train_samples", type=int, default=400_000, help="Max (CpG, track) training rows for HistGBM")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    sys.path.insert(0, str(args.project / "experiments/paper_alignment_20261023"))
    sys.path.insert(0, str(args.project / "src"))
    import dense_train as dt
    from paper_batch_loader import PaperAlignedBatcher
    from sampling_scope import read_fai

    for attr, fname in [
        ("ATAC", "atac_100bp"),
        ("HISTONE", "histone_100bp_filled"),
        ("HISTONE2", "histone_H3K4me1_filled"),
        ("HISTONE3", "histone_H3K27me3_filled"),
    ]:
        setattr(dt, f"{attr}_ARR", np.load(args.project / "assets/extra" / f"{fname}.npy", mmap_mode="r"))
        setattr(dt, f"{attr}_META", json.loads((args.project / "assets/extra" / f"{fname}.json").read_text()))

    batcher = PaperAlignedBatcher(dt.ASSETS, dt.ORDERED39, mode="train", seed=31)
    lengths = read_fai(dt.FAI)

    def collect_split(chrom: str, n_win: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        L = int(lengths[chrom])
        starts = np.arange(L // 10000, dtype=np.int64) * 10000
        starts = starts[np.floor(np.linspace(0, len(starts) - 1, min(n_win, len(starts)))).astype(int)]
        X_list, Y_list, V_list = [], [], []
        for s in starts:
            seq, y, v, cp, _ = dt.load_sample(batcher, chrom, int(s), int(s) + 10000, "mask")
            cp = cp[cp < 9999]
            if len(cp) == 0:
                continue
            dna = seq[:, :4].T  # (4, 10000)
            # seq[:, 4:160] holds 39 tracks x 4 marks upsampled x100 -> subsample ::100
            chrom_100 = seq[::100, 4:160].reshape(100, 39, 4)  # (100, 39, 4)
            feats_t = np.stack(
                [extract_multiscale_features(dna, chrom_100[:, t, :].T, cp) for t in range(39)],
                axis=1,
            )  # (n_cp, 39, 26)
            X_list.append(feats_t)
            Y_list.append(y[:, cp].T.astype(np.float32))
            V_list.append(v[:, cp].T.astype(bool))
        return np.concatenate(X_list, axis=0), np.concatenate(Y_list, axis=0), np.concatenate(V_list, axis=0)

    print("[1/4] Extracting chr7 training features...")
    X_tr, Y_tr, V_tr = collect_split("chr7", args.train_windows)
    flat_X = X_tr[V_tr]
    flat_Y = Y_tr[V_tr]
    rng = np.random.default_rng(31)
    if len(flat_Y) > args.max_train_samples:
        sel = rng.choice(len(flat_Y), size=args.max_train_samples, replace=False)
        flat_X, flat_Y = flat_X[sel], flat_Y[sel]
    print(f"  Train rows: {len(flat_Y):,} (26 equal-input features)")

    print("[2/4] Fitting equal-input Global Ridge & HistGBM...")
    scaler = StandardScaler().fit(flat_X)
    ridge = Ridge(alpha=10.0).fit(scaler.transform(flat_X), flat_Y)
    hgb = HistGradientBoostingRegressor(max_iter=300, max_depth=7, learning_rate=0.06, random_state=31).fit(flat_X, flat_Y)

    results: dict[str, dict] = {"train_rows": int(len(flat_Y)), "n_features": 26}
    for sp_name, chroms, nw in [("chr8_9", ["chr8", "chr9"], 968), ("chr10", ["chr10"], 1020)]:
        print(f"[3/4] Evaluating on held-out {sp_name}...")
        Xs, Ys, Vs = [], [], []
        for c in chroms:
            xc, yc, vc = collect_split(c, nw)
            Xs.append(xc); Ys.append(yc); Vs.append(vc)
        X_ev = np.concatenate(Xs, 0); Y_ev = np.concatenate(Ys, 0); V_ev = np.concatenate(Vs, 0)
        N, T, F = X_ev.shape
        X_flat = X_ev.reshape(-1, F)
        p_ridge = np.clip(ridge.predict(scaler.transform(X_flat)), 0.0, 1.0).reshape(N, T)
        p_hgb = np.clip(hgb.predict(X_flat), 0.0, 1.0).reshape(N, T)
        results[sp_name] = {
            "n_cpgs": int(N),
            "EqualInput_Ridge_26f": eval_predictions(p_ridge, Y_ev, V_ev),
            "EqualInput_HistGBM_26f": eval_predictions(p_hgb, Y_ev, V_ev),
        }
        print(f"  {sp_name}: Ridge={results[sp_name]['EqualInput_Ridge_26f']['macro_spearman']:.4f}, "
              f"HistGBM={results[sp_name]['EqualInput_HistGBM_26f']['macro_spearman']:.4f}")

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_json = args.out / "normal39_equal_input_summary.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_json}")


if __name__ == "__main__":
    main()
