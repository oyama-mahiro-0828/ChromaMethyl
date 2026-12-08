from __future__ import annotations

import torch


def region_centers(num_regions: int, stride: int) -> torch.Tensor:
    if num_regions <= 0:
        raise ValueError("num_regions must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")
    index = torch.arange(num_regions, dtype=torch.float32)
    return index * float(stride) + (float(stride) - 1.0) / 2.0


def cpg_centers(cpg_positions: torch.Tensor) -> torch.Tensor:
    if cpg_positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("cpg_positions must use an integer dtype")
    return cpg_positions.to(torch.float32) + 0.5


def normalized_signed_distance(
    distance_bp: torch.Tensor,
    window_length: int,
) -> torch.Tensor:
    if window_length <= 1:
        raise ValueError("window_length must be greater than one")
    scale = torch.log1p(
        distance_bp.new_tensor(float(window_length))
    )
    signed_log = torch.sign(distance_bp) * torch.log1p(torch.abs(distance_bp))
    return signed_log / scale


def physical_coord_to_feature_coord(
    physical_coord: torch.Tensor,
    stride: int,
) -> torch.Tensor:
    if stride <= 0:
        raise ValueError("stride must be positive")
    offset = (float(stride) - 1.0) / 2.0
    return (physical_coord - offset) / float(stride)

