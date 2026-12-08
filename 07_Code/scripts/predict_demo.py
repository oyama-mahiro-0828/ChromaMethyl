"""Minimal reproducible inference demo & checkpoint sanity check for ChromaMethyl.

Usage:
    python scripts/predict_demo.py --ckpt ../04_Models/M3_seed31_300k.pt
    python scripts/predict_demo.py --all ../04_Models
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from chromamethyl import load_checkpoint  # noqa: E402


def verify_one(ckpt_path: Path, device: str = "cpu") -> None:
    model, meta = load_checkpoint(ckpt_path, device=device, strict=True)
    x = torch.zeros((1, meta["in_channels"], 10000), dtype=torch.float32, device=device)
    # Set valid one-hot DNA base 'A' in channel 0
    x[:, 0, :] = 1.0
    with torch.no_grad():
        out = model(x)
    if isinstance(out, dict):
        logits = out["base_logits"]
    elif isinstance(out, (tuple, list)):
        logits = out[0]
    else:
        logits = out
    probs = torch.sigmoid(logits)
    assert probs.shape == (1, 10000, meta["n_track"]), f"Unexpected shape: {probs.shape}"
    assert torch.isfinite(probs).all(), "Non-finite output detected"
    print(
        f"[OK] {meta['checkpoint']:32s} | C_in={meta['in_channels']:3d} | "
        f"d={meta['d_model']:3d} | T={meta['n_track']:2d} | "
        f"params={meta['trainable_parameters']:,} | out={tuple(probs.shape)} | "
        f"mean_beta={float(probs.mean()):.4f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="ChromaMethyl checkpoint load & forward-pass demo")
    ap.add_argument("--ckpt", type=Path, help="Path to a single .pt checkpoint")
    ap.add_argument("--all", type=Path, help="Directory containing .pt checkpoints to verify")
    ap.add_argument("--device", default="cpu", help="Torch device (default: cpu)")
    args = ap.parse_args()

    if args.all:
        ckpts = sorted(args.all.glob("*.pt"))
        if not ckpts:
            raise FileNotFoundError(f"No .pt files found in {args.all}")
        for p in ckpts:
            verify_one(p, device=args.device)
    elif args.ckpt:
        verify_one(args.ckpt, device=args.device)
    else:
        ap.error("Provide either --ckpt <file.pt> or --all <dir>")


if __name__ == "__main__":
    main()
