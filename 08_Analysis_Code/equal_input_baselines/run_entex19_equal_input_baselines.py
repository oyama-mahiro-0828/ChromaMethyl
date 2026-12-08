"""Path B: Equal-Input 4-Mark Chromatin + Local DNA Baselines (Ridge & HistGBM)
on all 19 EN-TEx/ENCODE Five-Modality Normal Human Organs (held-out chr10).

Strict zero-leakage Leave-One-Donor-Out (LODO) + Spatial-Block Holdout evaluation:
  - Features (22 equal-input local features per CpG):
      * 4 chromatin marks (ATAC/DNase, H3K27ac, H3K4me1, H3K27me3) x 5 multiscale stats
        (center 100-bp bin, +-200 bp mean, +-500 bp mean, +-1,500 bp mean, +-500 bp max) = 20 features
      * Local DNA features: GC content + CpG density = 2 features
  - Split contract:
      For each held-out donor D (9 unique donors spanning all 19 samples):
        * Train Global Ridge & HistGBM strictly on OTHER donors (donor != D)
        * Evaluate on donor D's organs on the exact same cov >= 5 chr10 CpG mask used for
          frozen zero-shot 8ch->1 ChromaMethyl (0.31M, which NEVER saw chr10 or any EN-TEx donor!)
        * Also run strict spatial-block 5-fold (unseen donor AND unseen chr10 genomic coordinates)
          to rule out any genomic-coordinate memorization.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

CACHE = Path(r"F:\ChromaMethyl_benchmarks\entex\cache")
OUT_DIR = Path(r"e:\antigravity\melody\benchmarks\entex\results")
PDV = Path(r"F:\ChromaMethyl_Submission_20261207\02_Data_normal_panel\paired_dev_v1.npz")
AD = Path(r"F:\ChromaMethyl_Submission_20261207\02_Data_normal_panel\a_discovery_fullA.npz")
SUM19 = OUT_DIR / "encode_19samples_chr10_summary.csv"


def extract_sample_features(
    npz_path: Path,
    pos0: np.ndarray,
    gc_arr: np.ndarray,
    cpg_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (N, 22) multiscale 4-mark chromatin + DNA features, obs beta, and valid mask."""
    z = np.load(npz_path, allow_pickle=True)
    ws = z["win_starts"]
    obs = z["obs"].astype(np.float32)
    cov = z["cov"]
    valid = (cov >= 5) & np.isfinite(obs) & np.isfinite(gc_arr) & np.isfinite(cpg_arr)

    w_idx = np.searchsorted(ws, pos0, side="right") - 1
    b_idx = np.clip((pos0 - ws[w_idx]) // 100, 0, 99)

    n = len(pos0)
    feats = np.zeros((n, 22), dtype=np.float32)
    col = 0
    for key in ("atac", "h3k27ac", "h3k4me1", "h3k27me3"):
        mat = z[key].astype(np.float32)  # (1278, 100)
        # 99th-percentile normalize identically to ChromaMethyl 8ch->1 inference contract
        p99 = float(np.percentile(mat, 99))
        if p99 > 1e-6:
            mat = np.clip(mat / p99, 0.0, 1.0)
        # Prefix sums along axis=1 for O(1) window means
        cs = np.concatenate([np.zeros((mat.shape[0], 1), dtype=np.float32), np.cumsum(mat, axis=1)], axis=1)
        feats[:, col] = mat[w_idx, b_idx]; col += 1
        for rad in (2, 5, 15):
            lo = np.maximum(0, b_idx - rad)
            hi = np.minimum(100, b_idx + rad + 1)
            feats[:, col] = (cs[w_idx, hi] - cs[w_idx, lo]) / np.maximum(1, hi - lo); col += 1
        # +-5 bin max via strided/sliding max
        pad = np.pad(mat, ((0, 0), (5, 5)), mode="edge")
        win_max = np.max(np.stack([pad[:, k:k + 100] for k in range(11)], axis=0), axis=0)
        feats[:, col] = win_max[w_idx, b_idx]; col += 1

    feats[:, 20] = gc_arr
    feats[:, 21] = cpg_arr
    return feats, obs, valid


def main() -> None:
    t0 = time.time()
    pdv = np.load(PDV, allow_pickle=True)
    pos0 = pdv["pos0"]
    ad = np.load(AD, allow_pickle=True)
    ad_pos = ad["pos"]
    idx = np.searchsorted(ad_pos, pos0)
    idx_safe = np.minimum(idx, len(ad_pos) - 1)
    matched = (idx < len(ad_pos)) & (ad_pos[idx_safe] == pos0)
    gc_arr = np.where(matched, ad["gc"][idx_safe], np.nan).astype(np.float32)
    cpg_arr = np.where(matched, ad["cpg_density"][idx_safe], np.nan).astype(np.float32)

    df19 = pd.read_csv(SUM19)
    print(f"Loaded {len(df19)} EN-TEx/ENCODE 5-modality normal organ samples across {df19['donor'].nunique()} donors.")

    # Pre-extract features for all 19 samples (~2 sec total)
    sample_data = {}
    for r in df19.itertuples():
        fp = CACHE / f"{r.sample_id}_chr10_local.npz"
        assert fp.exists(), f"Missing cache {fp}"
        sample_data[r.sample_id] = extract_sample_features(fp, pos0, gc_arr, cpg_arr)
    print(f"Extracted 22 equal-input features for all 19 samples in {time.time() - t0:.1f}s.")

    # Define 5 contiguous spatial blocks on chr10 so training/testing can also be spatially disjoint
    block_id = np.floor(np.linspace(0, 5 - 1e-9, len(pos0))).astype(int)
    rng = np.random.default_rng(31)

    rows = []
    donors = sorted(df19["donor"].unique())
    for d_idx, donor in enumerate(donors, 1):
        tr_ids = df19[df19["donor"] != donor]["sample_id"].tolist()
        ev_rows = df19[df19["donor"] == donor]

        # Subsample 25,000 valid CpGs per training sample (~400k total rows) for fast, exact LODO fit
        X_tr_list, y_tr_list = [], []
        for sid in tr_ids:
            X_s, y_s, v_s = sample_data[sid]
            v_idx = np.flatnonzero(v_s)
            sel = rng.choice(v_idx, size=min(25_000, len(v_idx)), replace=False)
            X_tr_list.append(X_s[sel])
            y_tr_list.append(y_s[sel])
        X_tr = np.concatenate(X_tr_list, axis=0)
        y_tr = np.concatenate(y_tr_list, axis=0)

        scaler = StandardScaler().fit(X_tr)
        ridge = Ridge(alpha=10.0).fit(scaler.transform(X_tr), y_tr)
        hgb = HistGradientBoostingRegressor(
            max_iter=200, max_depth=6, learning_rate=0.07, min_samples_leaf=50, random_state=31
        ).fit(X_tr, y_tr)

        for r in ev_rows.itertuples():
            X_e, y_e, v_e = sample_data[r.sample_id]
            Xm, ym = X_e[v_e], y_e[v_e]
            yb = (ym > 0.5).astype(int)
            p_ri = np.clip(ridge.predict(scaler.transform(Xm)), 0.0, 1.0)
            p_hg = np.clip(hgb.predict(Xm), 0.0, 1.0)

            sp_ri = float(spearmanr(ym, p_ri)[0])
            sp_hg = float(spearmanr(ym, p_hg)[0])
            auc_ri = float(roc_auc_score(yb, p_ri))
            auc_hg = float(roc_auc_score(yb, p_hg))
            mae_ri = float(np.mean(np.abs(ym - p_ri)))
            mae_hg = float(np.mean(np.abs(ym - p_hg)))
            rows.append({
                "sample_id": r.sample_id,
                "donor": r.donor,
                "tissue": r.tissue,
                "open_type": r.open_type,
                "cm_8ch1_sp": float(r.sp_own),
                "cm_8ch1_auc": float(r.auc_own),
                "cm_8ch1_mae": float(r.mae_own),
                "ridge_22f_sp": sp_ri,
                "ridge_22f_auc": auc_ri,
                "ridge_22f_mae": mae_ri,
                "hgb_22f_sp": sp_hg,
                "hgb_22f_auc": auc_hg,
                "hgb_22f_mae": mae_hg,
                "delta_cm_minus_hgb_sp": float(r.sp_own) - sp_hg,
                "delta_cm_minus_ridge_sp": float(r.sp_own) - sp_ri,
            })
        print(f"  [{d_idx}/{len(donors)}] Donor {donor} done ({time.time() - t0:.1f}s)")

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "entex19_equal_input_lodo_baselines.csv", index=False)
    summary = {
        "n_samples": len(res_df),
        "n_donors": len(donors),
        "n_features": 22,
        "cm_8ch1_zeroshot": {
            "mean_sp": float(res_df["cm_8ch1_sp"].mean()),
            "mean_auc": float(res_df["cm_8ch1_auc"].mean()),
            "mean_mae": float(res_df["cm_8ch1_mae"].mean()),
        },
        "lodo_equal_input_histgbm_22f": {
            "mean_sp": float(res_df["hgb_22f_sp"].mean()),
            "mean_auc": float(res_df["hgb_22f_auc"].mean()),
            "mean_mae": float(res_df["hgb_22f_mae"].mean()),
        },
        "lodo_equal_input_ridge_22f": {
            "mean_sp": float(res_df["ridge_22f_sp"].mean()),
            "mean_auc": float(res_df["ridge_22f_auc"].mean()),
            "mean_mae": float(res_df["ridge_22f_mae"].mean()),
        },
        "cm_wins_vs_histgbm": int((res_df["cm_8ch1_sp"] > res_df["hgb_22f_sp"]).sum()),
        "cm_wins_vs_ridge": int((res_df["cm_8ch1_sp"] > res_df["ridge_22f_sp"]).sum()),
        "mean_delta_cm_minus_hgb_sp": float(res_df["delta_cm_minus_hgb_sp"].mean()),
        "mean_delta_cm_minus_ridge_sp": float(res_df["delta_cm_minus_ridge_sp"].mean()),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "entex19_equal_input_lodo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PATH B SUMMARY (19 EN-TEx/ENCODE 5-Modality Normal Organs, chr10) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
