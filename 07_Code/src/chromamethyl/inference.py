"""Out-of-the-box checkpoint loader and forward-pass helper for all released ChromaMethyl checkpoints."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from dense_base_arm import BaseDecoderArm, BaseDecoderArmV2  # noqa: E402
from melody_next.model import MelodyNextConfig  # noqa: E402


def load_checkpoint(
    ckpt_path: str | Path,
    device: str | torch.device = "cpu",
    *,
    strict: bool = True,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load any released ChromaMethyl `.pt` checkpoint into its exact PyTorch module.

    Automatically infers ``in_channels``, ``d_model``, ``n_track`` and decoder variant
    directly from the checkpoint state dict so all seven released checkpoints
    (normal 39-track M0/M3/clean_300k, zero-shot 8ch->1, and pan-cancer 4ch/5ch)
    load cleanly with ``strict=True``.
    """
    path = Path(ckpt_path)
    obj = torch.load(str(path), map_location=device, weights_only=False)
    state = obj["model"] if isinstance(obj, dict) and "model" in obj else obj

    stem_w = state["encoder.stem.weight"]
    d_model = int(stem_w.shape[0])
    in_channels = int(stem_w.shape[1])

    # Identify output track count from the final base-resolution head
    head_key = next(
        (k for k in reversed(list(state.keys())) if k.endswith(".weight") and "head" in k and state[k].ndim == 3),
        None,
    )
    if head_key is None:
        head_key = next(k for k in reversed(list(state.keys())) if k.endswith(".weight") and state[k].ndim == 3)
    n_track = int(state[head_key].shape[0])

    # Detect V2 (GroupNorm inside decoder blocks) vs V1 and aux count channels
    use_v2 = any("aux_norm.weight" in k or "up_h2.4.weight" in k for k in state.keys())
    aux_count_ch = 1
    for k, v in state.items():
        if "count" in k and k.endswith(".weight") and v.ndim >= 1:
            aux_count_ch = int(v.shape[0])
            break

    cfg = MelodyNextConfig(dna_channels=in_channels, d_model=d_model)
    if use_v2:
        model = BaseDecoderArmV2(config=cfg, n_track=n_track)
    else:
        model = BaseDecoderArm(config=cfg, n_track=n_track, aux_count_channels=aux_count_ch)

    model.load_state_dict(state, strict=strict)
    model.to(device)
    model.eval()

    n_trainable = sum(p.numel() for p in model.parameters())
    meta: dict[str, Any] = {
        "checkpoint": path.name,
        "in_channels": in_channels,
        "d_model": d_model,
        "n_track": n_track,
        "trainable_parameters": n_trainable,
        "step": obj.get("step") if isinstance(obj, dict) else None,
        "epoch": obj.get("epoch") if isinstance(obj, dict) else None,
    }
    return model, meta
