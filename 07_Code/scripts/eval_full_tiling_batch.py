"""Batched full-tiling inference for ChromaMethyl clean, M3 and M0.

Runs on the same chr8/9 full tiling window list for every checkpoint.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path("/root/rivermind-data/melody/experiments/paper_alignment_20261023")
sys.path.insert(0, str(HERE))
import dense_train as dt  # noqa: E402
from dense_train import ASSETS, ORDERED39, TRACKS, WINDOW, _build_arm, atomic_json, load_sample, sanitize  # noqa: E402
from paper_batch_loader import PaperAlignedBatcher  # noqa: E402
import figure2_benchmark as F2  # noqa: E402
from figure2_benchmark import TrackMetrics  # noqa: E402

ASSETS_EXTRA = Path("/root/rivermind-data/melody/assets_compact")
for _attr, _name in (("ATAC", "atac_100bp"), ("HISTONE", "histone_100bp_filled"),
                     ("HISTONE2", "histone_H3K4me1_filled"), ("HISTONE3", "histone_H3K27me3_filled")):
    setattr(dt, _attr + "_ARR", np.load(ASSETS_EXTRA / (_name + ".npy"), mmap_mode="r"))
    setattr(dt, _attr + "_META", json.loads((ASSETS_EXTRA / (_name + ".json")).read_text()))

CHECKPOINTS = {
    "clean": "/root/rivermind-data/melody/checkpoints/clean_300k.pt",
    "m3": "/root/rivermind-data/melody/checkpoints/M3_seed31_300k.pt",
    "m0": "/root/rivermind-data/melody/checkpoints/M0_seed31_300k.pt",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=CHECKPOINTS, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.set_num_threads(32)
    device = torch.device(args.device)

    batcher = PaperAlignedBatcher(ASSETS, ORDERED39, mode="train", seed=5)
    windows = [{"chrom": c, "start": s, "end": s + WINDOW}
               for c, s in F2._tile(batcher.genome, ["chr8", "chr9"])]
    if args.limit:
        windows = windows[:args.limit]
    print(f"model={args.model} windows={len(windows)} batch={args.batch}", flush=True)

    ck = torch.load(CHECKPOINTS[args.model], map_location="cpu", weights_only=False)
    model = _build_arm("e_base_atac_histone3", 128, False)
    model.load_state_dict(ck["model"], strict=True)
    model.to(device).eval().requires_grad_(False)
    print(f"step={ck.get('step')} params={sum(p.numel() for p in model.parameters())}", flush=True)

    accs = {t: TrackMetrics(seed=1000 + i) for i, t in enumerate(TRACKS)}
    t0 = time.monotonic()
    with torch.inference_mode():
        for b0 in range(0, len(windows), args.batch):
            batch = windows[b0:b0 + args.batch]
            seqs, truths, valids, cposs = [], [], [], []
            for w in batch:
                seq, truth, valid, cpos, _ = load_sample(
                    batcher, w["chrom"], w["start"], w["end"], "mask"
                )
                seqs.append(seq.T.copy())
                truths.append(truth)
                valids.append(valid)
                cposs.append(cpos)
            dna = torch.from_numpy(np.stack(seqs)).float().to(device)
            pred = torch.sigmoid(model(dna)[0]).cpu().numpy()
            for j, cpos in enumerate(cposs):
                keep = cpos < WINDOW - 1
                cpos = cpos[keep]
                if cpos.size == 0:
                    continue
                p_all = pred[j]
                y_all = truths[j]
                v_all = valids[j]
                for ti, name in enumerate(TRACKS):
                    p = np.repeat(p_all[cpos, ti], 2)
                    idx = np.repeat(cpos, 2) + np.tile(np.array([0, 1]), len(cpos))
                    y = y_all[ti][idx]
                    kv = v_all[ti][idx]
                    p, y = p[kv], y[kv]
                    if len(y):
                        accs[name].update(p, y)
            if (b0 + len(batch)) % 500 == 0:
                print(f"{b0+len(batch)}/{len(windows)} {time.monotonic()-t0:.0f}s", flush=True)

    rows = []
    for t, m in accs.items():
        rows.append({"track": t, "n": int(m.n), "Spearman": m.spearman(),
                     "AUC": m.auc(), "MAE": m.mae()})
    sp = [r["Spearman"] for r in rows if np.isfinite(r["Spearman"])]
    au = [r["AUC"] for r in rows if np.isfinite(r["AUC"])]
    res = {
        "format": "full_tiling_batch_eval_v1",
        "model": args.model,
        "checkpoint": CHECKPOINTS[args.model],
        "step": int(ck.get("step", 0)),
        "split": "chr8_chr9_full_tiling",
        "windows": len(windows),
        "batch": args.batch, "device": args.device,
        "macro": {
            "Spearman": float(np.mean(sp)),
            "AUC": float(np.mean(au)),
            "MAE": float(np.nanmean([r["MAE"] for r in rows])),
            "tracks_defined": len(sp),
        },
        "tracks": rows,
        "elapsed_seconds": time.monotonic() - t0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, sanitize(res))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
