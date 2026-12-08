"""ARID1A WT/KO model prediction on GPU with overlay tracks."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/root/rivermind-data/melody/experiments/paper_alignment_20261023")
import dense_train as dt  # noqa: E402
from dense_train import ASSETS, ORDERED39, TRACKS, WINDOW, _build_arm, load_sample  # noqa: E402
from paper_batch_loader import PaperAlignedBatcher  # noqa: E402

A = Path("/root/rivermind-data/melody/assets_compact_chr10")
OVER = Path("/root/rivermind-data/melody/experiments/arid1a_overlay")
CKPT = "/root/rivermind-data/melody/checkpoints/M3_seed31_300k.pt"
TRACK = "GSM5652359_Gastric-fundus-Epithelial-Z000000RX"
IDX = TRACKS.index(TRACK)


def load_model():
    m = _build_arm("e_base_atac_histone3", 128, False)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"], strict=True)
    return m.eval().requires_grad_(False).to("cuda")


def base_arrays():
    return {
        "atac": np.load(A / "atac_100bp.npy", mmap_mode="r"),
        "h3k27ac": np.load(A / "histone_100bp_filled.npy", mmap_mode="r"),
        "h3k4me1": np.load(A / "histone_H3K4me1_filled.npy", mmap_mode="r"),
        "h3k27me3": np.load(A / "histone_H3K27me3_filled.npy", mmap_mode="r"),
    }


def set_condition(cond, base):
    atac = np.array(base["atac"], dtype=np.float32)
    k27 = np.array(base["h3k27me3"], dtype=np.float32)
    atac[IDX, :] = np.load(OVER / f"atac_{cond}.npy")
    k27[IDX, :] = np.load(OVER / f"h3k27me3_{cond}.npy")
    dt.ATAC_ARR = atac
    dt.ATAC_META = json.loads((A / "atac_100bp.json").read_text())
    dt.HISTONE_ARR = base["h3k27ac"]
    dt.HISTONE_META = json.loads((A / "histone_100bp_filled.json").read_text())
    dt.HISTONE2_ARR = base["h3k4me1"]
    dt.HISTONE2_META = json.loads((A / "histone_H3K4me1_filled.json").read_text())
    dt.HISTONE3_ARR = k27
    dt.HISTONE3_META = json.loads((A / "histone_H3K27me3_filled.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--condition", choices=["wt", "ko"], required=True)
    ap.add_argument("--bins", default="/root/rivermind-data/melody/experiments/arid1a_model_bins.csv")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--sample", type=int, default=None)
    args = ap.parse_args()
    torch.set_num_threads(8)
    df = pd.read_csv(args.bins)
    if args.sample and args.sample < len(df):
        df = df.sample(n=args.sample, random_state=20261112).sort_values("bin").reset_index(drop=True)
    model = load_model()
    base = base_arrays()
    set_condition(args.condition, base)
    batcher = PaperAlignedBatcher(ASSETS, ORDERED39, mode="train", seed=5)
    vals = []
    t0 = time.monotonic()
    for start_i in range(0, len(df), args.batch):
        chunk = df.iloc[start_i:start_i + args.batch]
        xs = []
        for r in chunk.itertuples(index=False):
            ws = int(r.start)
            seq, truth, valid, cpos, _ = load_sample(batcher, "chr10", ws, ws + WINDOW, "mask")
            xs.append(seq.T.copy())
        x = torch.from_numpy(np.stack(xs)).to("cuda")
        with torch.inference_mode():
            p = torch.sigmoid(model(x)[0]).cpu().numpy()
        for j in range(len(xs)):
            vals.append(float(p[j, :, IDX].mean()))
        if (start_i // args.batch) % 100 == 0:
            print(args.condition, start_i, len(df), f"{time.monotonic()-t0:.0f}s", flush=True)
    df[f"pred_m3_{args.condition}"] = vals
    df.to_csv(args.output, index=False)
    print(json.dumps({"n": len(df), "condition": args.condition, "track": TRACK,
                      "elapsed_seconds": time.monotonic() - t0, "output": args.output}, indent=2), flush=True)


if __name__ == "__main__":
    main()
