"""Evaluate the released Melody-MT-39 checkpoint on the same full tiling windows."""
import argparse
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

HERE = Path("/root/rivermind-data/melody/experiments/paper_alignment_20261023")
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/root/rivermind-data/melody/official_melody")
from dense_train import ASSETS, ORDERED39, TRACKS, WINDOW, atomic_json, load_sample, sanitize  # noqa: E402
from paper_batch_loader import PaperAlignedBatcher  # noqa: E402
import figure2_benchmark as F2  # noqa: E402
from figure2_benchmark import TrackMetrics  # noqa: E402
from official_melody_model import Melody  # noqa: E402

CKPT = Path("/root/rivermind-data/melody/official_melody/Melody-MT-39.pth")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device)

    batcher = PaperAlignedBatcher(ASSETS, ORDERED39, mode="train", seed=5)
    windows = [{"chrom": c, "start": s, "end": s + WINDOW}
               for c, s in F2._tile(batcher.genome, ["chr8", "chr9"])]
    if args.limit:
        windows = windows[:args.limit]
    print(f"official Melody windows={len(windows)} batch={args.batch}", flush=True)

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = Melody(Namespace(cpg_cls_n=7), n_track=39)
    missing, unexpected = model.load_state_dict(ck["model_state_dict"], strict=False)
    print("load", len(missing), len(unexpected), "step", ck.get("step"), flush=True)
    model.to(device).eval().requires_grad_(False)

    accs = {t: TrackMetrics(seed=1000 + i) for i, t in enumerate(TRACKS)}
    t0 = time.monotonic()
    with torch.inference_mode():
        for b0 in range(0, len(windows), args.batch):
            batch = windows[b0:b0 + args.batch]
            dnas, truths, valids, cposs = [], [], [], []
            for w in batch:
                seq, truth, valid, cpos, _ = load_sample(
                    batcher, w["chrom"], w["start"], w["end"], "mask"
                )
                # load_sample returns channels x width; first four are DNA.
                if seq.shape[0] == 160:
                    dna_in = seq[:4].copy()
                elif seq.shape[1] == 160:
                    dna_in = seq[:, :4].T.copy()
                else:
                    dna_in = seq.T.copy()
                dnas.append(dna_in)
                truths.append(truth)
                valids.append(valid)
                cposs.append(cpos)
            dna = torch.from_numpy(np.stack(dnas)).float().to(device)
            logits = model(dna)[0]
            pred = torch.sigmoid(logits).cpu().numpy()
            for j, cpos in enumerate(cposs):
                cpos = cpos[cpos < WINDOW - 1]
                if cpos.size == 0:
                    continue
                for ti, name in enumerate(TRACKS):
                    p = np.repeat(pred[j, ti, cpos], 2)
                    idx = np.repeat(cpos, 2) + np.tile(np.array([0, 1]), len(cpos))
                    y = truths[j][ti][idx]
                    kv = valids[j][ti][idx]
                    p, y = p[kv], y[kv]
                    if len(y):
                        accs[name].update(p, y)
            if (b0 + len(batch)) % 100 == 0:
                print(f"{b0+len(batch)}/{len(windows)} {time.monotonic()-t0:.0f}s", flush=True)

    rows = []
    for t, m in accs.items():
        rows.append({"track": t, "n": int(m.n), "Spearman": m.spearman(),
                     "AUC": m.auc(), "MAE": m.mae()})
    sp = [r["Spearman"] for r in rows if np.isfinite(r["Spearman"])]
    au = [r["AUC"] for r in rows if np.isfinite(r["AUC"])]
    res = {
        "format": "official_melody_full_tiling_eval_v1",
        "checkpoint": str(CKPT), "step": int(ck.get("step", 0)),
        "split": "chr8_chr9_full_tiling", "windows": len(windows),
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
