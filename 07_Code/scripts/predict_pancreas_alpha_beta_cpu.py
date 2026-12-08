"""CPU inference for sorted pancreatic alpha/beta cells on chr10."""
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
CKPT = {
    "M3": "/root/rivermind-data/melody/checkpoints/M3_seed31_300k.pt",
    "M0": "/root/rivermind-data/melody/checkpoints/M0_seed31_300k.pt",
}
ALPHA_IDX = next(i for i, t in enumerate(TRACKS) if "Pancreas-Alpha" in t)
BETA_IDX = next(i for i, t in enumerate(TRACKS) if "Pancreas-Beta" in t)


def load_model(name):
    m = _build_arm("e_base_atac_histone3", 128, False)
    ck = torch.load(CKPT[name], map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"], strict=True)
    return m.eval().requires_grad_(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    torch.set_num_threads(64)
    device = torch.device("cpu")
    df = pd.read_csv(args.csv)
    if args.offset:
        df = df.iloc[args.offset:].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    dt.ATAC_ARR = np.load(A / "atac_100bp.npy", mmap_mode="r")
    dt.ATAC_META = json.loads((A / "atac_100bp.json").read_text())
    dt.HISTONE_ARR = np.load(A / "histone_100bp_filled.npy", mmap_mode="r")
    dt.HISTONE_META = json.loads((A / "histone_100bp_filled.json").read_text())
    dt.HISTONE2_ARR = np.load(A / "histone_H3K4me1_filled.npy", mmap_mode="r")
    dt.HISTONE2_META = json.loads((A / "histone_H3K4me1_filled.json").read_text())
    dt.HISTONE3_ARR = np.load(A / "histone_H3K27me3_filled.npy", mmap_mode="r")
    dt.HISTONE3_META = json.loads((A / "histone_H3K27me3_filled.json").read_text())
    batcher = PaperAlignedBatcher(ASSETS, ORDERED39, mode="train", seed=5)
    m3 = load_model("M3").to(device)
    m0 = load_model("M0").to(device)
    rows = []
    t0 = time.monotonic()
    for start_i in range(0, len(df), args.batch):
        chunk = df.iloc[start_i:start_i + args.batch]
        xs, meta = [], []
        for r in chunk.itertuples(index=False):
            pos = int(r.pos0)
            ws = pos - WINDOW // 2
            we = ws + WINDOW
            if ws < 0:
                continue
            seq, truth, valid, cpos, _ = load_sample(batcher, "chr10", ws, we, "mask")
            off = pos - ws
            near = np.where(np.abs(cpos - off) <= 1)[0]
            if near.size == 0:
                continue
            ci = int(near[np.argmin(np.abs(cpos[near] - off))])
            xs.append(seq.T.copy())
            meta.append((r.probe_id, pos, int(cpos[ci])))
        if not xs:
            continue
        x = torch.from_numpy(np.stack(xs)).to(device)
        with torch.inference_mode():
            p3 = torch.sigmoid(m3(x)[0]).cpu().numpy()
            x0 = x.clone()
            x0[:, 4:, :] = 0
            p0 = torch.sigmoid(m0(x0)[0]).cpu().numpy()
        for j, (probe, pos, cp) in enumerate(meta):
            rows.append({
                "probe_id": probe, "pos0": pos, "cpg_offset": cp,
                "pred_m3_alpha": float(p3[j, cp, ALPHA_IDX]),
                "pred_m3_beta": float(p3[j, cp, BETA_IDX]),
                "pred_m0_alpha": float(p0[j, cp, ALPHA_IDX]),
                "pred_m0_beta": float(p0[j, cp, BETA_IDX]),
            })
        if (start_i // args.batch) % 50 == 0:
            print(f"{start_i}/{len(df)} {time.monotonic()-t0:.0f}s rows={len(rows)}", flush=True)
    out = pd.DataFrame(rows).drop_duplicates("probe_id")
    out.to_csv(args.output, index=False)
    print(json.dumps({"input": len(df), "predicted": len(out),
                      "elapsed_seconds": time.monotonic() - t0,
                      "output": args.output}, indent=2), flush=True)


if __name__ == "__main__":
    main()
