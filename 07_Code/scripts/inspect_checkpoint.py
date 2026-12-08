"""Inspect a ChromaMethyl checkpoint without loading the training stack."""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    print("top-level keys:", sorted(ckpt.keys()))
    state = ckpt.get("model", {})
    n = sum(v.numel() for v in state.values() if hasattr(v, "numel"))
    print("model tensors:", len(state), "tensor elements:", n)
    print("parameters (metadata):", ckpt.get("parameters"))
    print("step:", ckpt.get("step"))


if __name__ == "__main__":
    main()
