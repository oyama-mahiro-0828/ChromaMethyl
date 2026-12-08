"""CPU-only chr8/9 SAMPLE_TEST evaluation for M0/M3 (no TTA)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/root/rivermind-data/melody/experiments/paper_alignment_20261023")
import dense_train as dt
from dense_train import ASSETS, FAI, ORDERED39, SAMPLE, TRACKS, WINDOW, _build_arm, load_sample, atomic_json
from figure2_benchmark import TrackMetrics
from paper_batch_loader import PaperAlignedBatcher
from sampling_scope import test_windows

A = Path("/root/rivermind-data/melody/assets/extra")
CKPT = {
    "M3": "/root/rivermind-data/melody/runs/auto_fair_m3_s31_20261103/checkpoint_300000.pt",
    "M0": "/root/rivermind-data/melody/runs/auto_fair_m0_s31_20261103/checkpoint_300000.pt",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["M0", "M3"], required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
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
    if args.limit:
        windows = windows[: args.limit]
    model = _build_arm("e_base_atac_histone3", 128, False)
    ck = torch.load(CKPT[args.model], map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    model.eval().requires_grad_(False)
    accs = {t: TrackMetrics(seed=1000 + i) for i, t in enumerate(TRACKS)}
    t0 = time.monotonic()
    with torch.inference_mode():
        for n, w in enumerate(windows):
            seq, truth, valid, cpos, _ = load_sample(
                batcher, w["chrom"], w["start"], w["end"], "mask")
            cpos = cpos[cpos < WINDOW - 1]
            if cpos.size == 0:
                continue
            if args.model == "M0":
                seq = seq.copy()
                seq[:, 4:] = 0
            dna = torch.from_numpy(seq.T.copy())[None]
            prob = torch.sigmoid(model(dna)[0][0]).cpu().numpy()
            for ti, name in enumerate(TRACKS):
                p = np.repeat(prob[cpos, ti], 2)
                idx = np.repeat(cpos, 2) + np.tile(np.array([0, 1]), len(cpos))
                y = truth[ti][idx]
                kv = valid[ti][idx]
                p, y = p[kv], y[kv]
                if len(y):
                    accs[name].update(p, y)
            if (n + 1) % 100 == 0:
                print(f"{n+1}/{len(windows)} {time.monotonic()-t0:.0f}s", flush=True)
    rows = [{"track": t, "n": int(m.n), "Spearman": m.spearman(), "AUC": m.auc(),
             "MAE": m.mae()} for t, m in accs.items()]
    sp = [r["Spearman"] for r in rows if np.isfinite(r["Spearman"])]
    au = [r["AUC"] for r in rows if np.isfinite(r["AUC"])]
    res = {"format": "dense_cpu_chr89_eval_v1", "model": args.model,
           "checkpoint": CKPT[args.model], "split": "sample_test_chr89",
           "windows": len(windows), "tta": False,
           "macro": {"Spearman": float(np.mean(sp)), "AUC": float(np.mean(au)),
                     "MAE": float(np.nanmean([r["MAE"] for r in rows]))},
           "tracks": rows, "elapsed_seconds": time.monotonic() - t0}
    atomic_json(Path(args.output), res)
    print(json.dumps(res["macro"]), flush=True)


if __name__ == "__main__":
    main()
