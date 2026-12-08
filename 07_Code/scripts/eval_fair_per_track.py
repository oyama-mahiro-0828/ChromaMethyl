"""Per-track evaluation of a fair Melody checkpoint on chr8/9, chr10 and full tiling."""
import argparse
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/root/rivermind-data/melody/experiments/paper_alignment_20261023")
sys.path.insert(0, "/root/rivermind-data/melody/official_melody")

import figure2_benchmark as F2  # noqa: E402
from dense_train import ASSETS, FAI, ORDERED39, SAMPLE, TRACKS, WINDOW, atomic_json, load_sample  # noqa: E402
from figure2_benchmark import TrackMetrics  # noqa: E402
from paper_batch_loader import PaperAlignedBatcher  # noqa: E402
from sampling_scope import test_windows  # noqa: E402
from official_melody_model import Melody  # noqa: E402


def make_windows(split, batcher):
    if split == "sample_test":
        return test_windows(SAMPLE, FAI, test_chromosomes=("chr8", "chr9"))
    if split == "sample_valid":
        return test_windows(SAMPLE, FAI, test_chromosomes=("chr10",))
    if split == "full_tiling":
        return [{"chrom": c, "start": s, "end": s + WINDOW}
                for c, s in F2._tile(batcher.genome, ["chr8", "chr9"])]
    raise ValueError(split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--split", choices=["sample_test", "sample_valid", "full_tiling"], required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()

    batcher = PaperAlignedBatcher(ASSETS, ORDERED39, mode="train", seed=5)
    windows = make_windows(args.split, batcher)
    if args.limit:
        windows = windows[:args.limit]

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ck.get("model_state_dict", ck.get("model"))
    if state and next(iter(state)).startswith("model."):
        state = {k[len("model."):]: v for k, v in state.items()}
    if state and next(iter(state)).startswith("module."):
        state = {k[len("module."):]: v for k, v in state.items()}
    model = Melody(Namespace(cpg_cls_n=7), n_track=39)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"load missing={len(missing)} unexpected={len(unexpected)} step={ck.get('step')}", flush=True)
    model = model.to("cuda").eval().requires_grad_(False)

    accs = {t: TrackMetrics(seed=1000 + i) for i, t in enumerate(TRACKS)}
    t0 = time.monotonic()
    with torch.inference_mode():
        for b0 in range(0, len(windows), args.batch):
            batch = windows[b0:b0 + args.batch]
            dnas, truths, valids, cposs = [], [], [], []
            for w in batch:
                seq, truth, valid, cpos, _ = load_sample(batcher, w["chrom"], w["start"], w["end"], "mask")
                dnas.append(seq[:4].copy() if seq.shape[0] == 160 else seq[:, :4].T.copy())
                truths.append(truth)
                valids.append(valid)
                cposs.append(cpos)
            dna = torch.from_numpy(np.stack(dnas)).float().to("cuda")
            pred = torch.sigmoid(model(dna)[0]).cpu().numpy()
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
            if (b0 + len(batch)) % 200 == 0:
                print(f"{b0+len(batch)}/{len(windows)} {time.monotonic()-t0:.0f}s", flush=True)

    rows = []
    for name, m in accs.items():
        rows.append({"track": name, "n": int(m.n), "Spearman": m.spearman(),
                     "AUC": m.auc(), "MAE": m.mae()})
    sp = [r["Spearman"] for r in rows if np.isfinite(r["Spearman"])]
    au = [r["AUC"] for r in rows if np.isfinite(r["AUC"])]
    res = {
        "format": "fair_melody_per_track_v1",
        "checkpoint": str(args.checkpoint),
        "step": int(ck.get("step", 0)),
        "split": args.split,
        "windows": len(windows),
        "batch": args.batch,
        "macro": {"Spearman": float(np.mean(sp)), "AUC": float(np.mean(au)),
                  "MAE": float(np.nanmean([r["MAE"] for r in rows])),
                  "tracks_defined": len(sp)},
        "tracks": rows,
        "elapsed_seconds": time.monotonic() - t0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, res)
    print(f"{args.split}: Spearman {res['macro']['Spearman']:.4f} "
          f"AUC {res['macro']['AUC']:.4f} MAE {res['macro']['MAE']:.4f}", flush=True)


if __name__ == "__main__":
    main()
