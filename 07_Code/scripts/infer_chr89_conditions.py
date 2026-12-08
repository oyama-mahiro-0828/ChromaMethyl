"""Condition ablations on chr8/9 SAMPLE_TEST: both, DNA-only, chromatin-only, mark drops."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, "/root/rivermind-data/melody/experiments/paper_alignment_20261023")
import dense_train as dt  # noqa: E402
from dense_train import ASSETS, FAI, ORDERED39, SAMPLE, TRACKS, WINDOW, _build_arm, load_sample  # noqa: E402
from paper_batch_loader import PaperAlignedBatcher  # noqa: E402
from sampling_scope import test_windows  # noqa: E402

A = Path("/root/rivermind-data/melody/assets_compact")
CKPT = {
    "M3": "/root/rivermind-data/melody/checkpoints/M3_seed31_300k.pt",
    "M0": "/root/rivermind-data/melody/checkpoints/M0_seed31_300k.pt",
}
OUT = Path("/root/rivermind-data/melody/experiments/condition_ablation")
OUT.mkdir(exist_ok=True)
# channel groups: 0-3 DNA, 4-42 ATAC, 43-81 H3K27ac, 82-120 H3K4me1, 121-159 H3K27me3
GROUPS = {"atac": (4, 43), "h3k27ac": (43, 82), "h3k4me1": (82, 121), "h3k27me3": (121, 160)}
CONDS = ["both", "dna_only", "chromatin_only", "drop_atac", "drop_h3k27ac", "drop_h3k4me1", "drop_h3k27me3"]


def load(name):
    m = _build_arm("e_base_atac_histone3", 128, False)
    ck = torch.load(CKPT[name], map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"], strict=True)
    return m.eval().requires_grad_(False).to("cuda")


def main():
    torch.set_num_threads(8)
    dt.ATAC_ARR = np.load(A / "atac_100bp.npy", mmap_mode="r")
    dt.ATAC_META = json.loads((A / "atac_100bp.json").read_text())
    dt.HISTONE_ARR = np.load(A / "histone_100bp_filled.npy", mmap_mode="r")
    dt.HISTONE_META = json.loads((A / "histone_100bp_filled.json").read_text())
    dt.HISTONE2_ARR = np.load(A / "histone_H3K4me1_filled.npy", mmap_mode="r")
    dt.HISTONE2_META = json.loads((A / "histone_H3K4me1_filled.json").read_text())
    dt.HISTONE3_ARR = np.load(A / "histone_H3K27me3_filled.npy", mmap_mode="r")
    dt.HISTONE3_META = json.loads((A / "histone_H3K27me3_filled.json").read_text())
    batcher = PaperAlignedBatcher(ASSETS, ORDERED39, mode="train", seed=5)
    windows = test_windows(SAMPLE, FAI, test_chromosomes=("chr8", "chr9"))
    m3, m0 = load("M3"), load("M0")
    y = {t: [] for t in TRACKS}
    preds = {c: {t: [] for t in TRACKS} for c in CONDS}
    t0 = time.monotonic()
    with torch.inference_mode():
        for n, w in enumerate(windows):
            seq, truth, valid, cpos, _ = load_sample(batcher, w["chrom"], w["start"], w["end"], "mask")
            cpos = cpos[cpos < WINDOW - 1]
            if cpos.size == 0:
                continue
            idx_exp = np.repeat(cpos, 2) + np.tile(np.array([0, 1]), len(cpos))
            masks = {}
            for ti, t in enumerate(TRACKS):
                kv = valid[ti][idx_exp]
                masks[ti] = kv
                y[t].append(truth[ti][idx_exp][kv].astype(np.float32))
            dna = torch.from_numpy(seq.T.copy())[None].to("cuda")
            variants = {"both": dna, "dna_only": dna.clone(), "chromatin_only": dna.clone()}
            variants["dna_only"][:, 4:, :] = 0
            variants["chromatin_only"][:, :4, :] = 0
            for mark, (a, b) in GROUPS.items():
                z = dna.clone()
                z[:, a:b, :] = 0
                variants[f"drop_{mark}"] = z
            for cond in CONDS:
                model = m0 if cond == "dna_only" else m3
                p = torch.sigmoid(model(variants[cond])[0][0]).cpu().numpy()
                for ti, t in enumerate(TRACKS):
                    p2 = np.repeat(p[cpos, ti], 2)
                    preds[cond][t].append(p2[masks[ti]].astype(np.float32))
            if (n + 1) % 25 == 0:
                print(n + 1, len(windows), f"{time.monotonic()-t0:.0f}s", flush=True)
    y = {t: np.concatenate(v) for t, v in y.items()}
    out = {"n_windows": len(windows), "conditions": {}}
    for cond in CONDS:
        rows = {}
        for t in TRACKS:
            p = np.concatenate(preds[cond][t])
            o = y[t]
            ok = np.isfinite(p) & np.isfinite(o)
            rows[t] = {"n": int(ok.sum()), "spearman": float(spearmanr(p[ok], o[ok]).statistic),
                       "mae": float(np.mean(np.abs(p[ok] - o[ok])))}
        out["conditions"][cond] = rows
        print(cond, np.nanmean([x["spearman"] for x in rows.values()]), flush=True)
    (OUT / "condition_ablation_full.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({"n_windows": len(windows), "elapsed": time.monotonic() - t0,
                      "output": str(OUT / "condition_ablation_full.json")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
