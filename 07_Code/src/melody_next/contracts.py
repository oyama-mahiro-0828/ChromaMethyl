from __future__ import annotations

import torch


def validate_model_inputs(
    dna: torch.Tensor,
    cpg_positions: torch.Tensor,
    query_mask: torch.Tensor,
    *,
    window_length: int | None = None,
) -> None:
    if dna.ndim != 3:
        raise ValueError("dna must have shape [batch, 4, length]")
    if dna.shape[1] != 4:
        raise ValueError("dna must contain exactly four channels")
    if dna.shape[0] == 0:
        raise ValueError("dna batch must contain at least one window")
    if dna.dtype != torch.float32:
        raise ValueError("dna must use float32")
    if window_length is not None and dna.shape[-1] != window_length:
        raise ValueError(f"dna length must equal configured window_length={window_length}")
    if cpg_positions.device != dna.device or query_mask.device != dna.device:
        raise ValueError("dna, cpg_positions and query_mask must use the same device")
    if not torch.isfinite(dna).all():
        raise ValueError("dna values must be finite")
    if dna.shape[-1] < 2:
        raise ValueError("dna length must contain at least one complete CpG")

    if cpg_positions.ndim != 2:
        raise ValueError("cpg_positions must have shape [batch, queries]")
    if cpg_positions.shape[0] != dna.shape[0]:
        raise ValueError("cpg_positions batch size must match dna")
    if cpg_positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("cpg_positions must use an integer dtype")

    if query_mask.shape != cpg_positions.shape:
        raise ValueError("query_mask and cpg_positions must have the same shape")
    if query_mask.dtype != torch.bool:
        raise ValueError("query_mask must be bool")

    valid_positions = cpg_positions[query_mask]
    if valid_positions.numel() and (
        (valid_positions < 0).any()
        or (valid_positions >= dna.shape[-1] - 1).any()
    ):
        raise ValueError(
            "each valid CpG C position must satisfy 0 <= position < length - 1"
        )

