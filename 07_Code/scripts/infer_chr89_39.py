"""Infer M3/M0 at all CpGs in the 1,935 chr8/9 SAMPLE_TEST windows."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/root/rivermind-data/melody/experiments/paper_alignment_20261023")
import dense_train as dt  # noqa: E402
from dense_train import ASSETS, FAI, ORDERED39, SAMPLE, TRACKS, WINDOW, _build_arm, load_sample  # noqa: E402
from paper_batch_loader import PaperAlignedBatcher  # noqa: E402
from sampling_scope import test_windows  # noqa: E402

A = Path("/root/rivermind-data/melody/assets/extra")
CKPT = {
    "M3": "/root/rivermind-data/melody/runs/auto_fair_m3_s31_20261103/checkpoint_300000.pt",
    "M0": "/root/rivermind-data/melody/runs/auto_fair_m0_s31_20261103/checkpoint_300000.pt",
}


def load(name):
    m = _build_arm("e_base_atac_histone3", 128, False)
    ck = torch.load(CKPT[name], map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"], strict=True)
    return m.eval().requires_grad_(False)


def main():
    torch.set_num_threads(32)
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
    chrom, pos, p3s, p0s = [], [], [], []
    t0 = time.monotonic()
    with torch.inference_mode():
        for n, w in enumerate(windows):
            seq, truth, valid, cpos, _ = load_sample(batcher, w["chrom"], w["start"], w["end"], "mask")
            cpos = cpos[cpos < WINDOW - 1]
            if cpos.size == 0:
                continue
            dna = torch.from_numpy(seq.T.copy())[None]
            p3 = torch.sigmoid(m3(dna)[0][0]).cpu().numpy()
            x0 = dna.clone()
            x0[:, 4:, :] = 0
            p0 = torch.sigmoid(m0(x0)[0][0]).cpu().numpy()
            p3s.append(p3[cpos].astype(np.float32))
            p0s.append(p0[cpos].astype(np.float32))
            chrom.append(np.full(cpos.size, w["chrom"]))
            pos.append(w["start"] + cpos)
            if (n + 1) % 100 == 0:
                print(f"{n+1}/{len(windows)} {time.monotonic()-t0:.0f}s rows={sum(len(x) for x in pos)}", flush=True)
    out = "/root/chr89_pred_39.npz"
    np.savez_compressed(out, chrom=np.concatenate(chrom), pos=np.concatenate(pos),
                        pred_m3=np.concatenate(p3s), pred_m0=np.concatenate(p0s),
                        tracks=np.array(TRACKS))
    print(json.dumps({"output": out, "rows": int(sum(len(x) for x in pos)),
                      "elapsed_seconds": time.monotonic() - t0}, indent=2), flush=True)


if __name__ == "__main__":
    main()
