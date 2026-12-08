from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import normalized_signed_distance


class ChannelLayerNorm(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class LocalResidualBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 9, dilation: int = 1) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.norm = ChannelLayerNorm(dim)
        self.expand = nn.Linear(dim, 2 * dim)
        self.depthwise = nn.Conv1d(
            2 * dim,
            2 * dim,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=2 * dim,
        )
        self.project = nn.Linear(2 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x)
        y = self.expand(y.transpose(1, 2)).transpose(1, 2)
        y = F.silu(self.depthwise(y))
        y = self.project(y.transpose(1, 2)).transpose(1, 2)
        return x + y


class DistanceBias(nn.Module):
    def __init__(self, heads: int, window_length: int, hidden: int = 16) -> None:
        super().__init__()
        self.heads = heads
        self.window_length = window_length
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, heads),
        )

    def forward(self, distance_bp: torch.Tensor) -> torch.Tensor:
        normalized = normalized_signed_distance(distance_bp, self.window_length)
        return self.net(normalized.unsqueeze(-1))


class RegionTransformerLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        ffn_multiplier: int,
        window_length: int,
        dropout: float,
        gated: bool = False,
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by region heads")
        self.gated = gated
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.gate = nn.Parameter(torch.ones(1)) if gated else None
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_multiplier * dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_multiplier * dim, dim),
        )
        self.dropout = nn.Dropout(dropout)
        self.distance_bias = DistanceBias(heads, window_length)

    def forward(self, x: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(
            batch, tokens, 3, self.heads, self.head_dim
        )
        q, k, v = qkv.unbind(dim=2)
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k)
        scores = scores / math.sqrt(self.head_dim)
        distances = centers[None, :] - centers[:, None]
        bias = self.distance_bias(distances).permute(2, 0, 1)
        weights = torch.softmax(scores + bias.unsqueeze(0), dim=-1)
        attended = torch.einsum("bhqk,bkhd->bqhd", weights, v)
        attended = attended.reshape(batch, tokens, -1)
        attn_out = self.dropout(self.out(attended))
        if self.gate is not None:
            attn_out = self.gate * attn_out
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class QueryCrossAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        window_length: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by query heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.memory_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.distance_bias = DistanceBias(heads, window_length)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        query_centers: torch.Tensor,
        region_centers: torch.Tensor,
        query_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, queries, tracks, _ = query.shape
        regions = memory.shape[1]

        normalized_memory = self.memory_norm(memory)
        keys = self.k_proj(normalized_memory).reshape(
            batch, regions, self.heads, self.head_dim
        )
        values = self.v_proj(normalized_memory).reshape(
            batch, regions, self.heads, self.head_dim
        )
        # The decoder supplies q=LN(...). Applying another LN here would
        # change the specified query, particularly after its affine is learned.
        q = self.q_proj(query.flatten(1, 2))
        q = q.reshape(batch, queries * tracks, self.heads, self.head_dim)

        scores = torch.einsum("bqhd,bkhd->bhqk", q, keys)
        scores = scores / math.sqrt(self.head_dim)

        distances = (
            region_centers[None, None, :]
            - query_centers[:, :, None]
        )
        bias = self.distance_bias(distances).permute(0, 3, 1, 2)
        # Broadcast over the track axis instead of materialising a
        # [B, H, Q*T, R] copy of a bias that is identical for every track.
        scores = scores.reshape(batch, self.heads, queries, tracks, regions)
        weights = torch.softmax(scores + bias.unsqueeze(3), dim=-1)
        weights = weights.reshape(batch, self.heads, queries * tracks, regions)
        attended = torch.einsum("bhqk,bkhd->bqhd", weights, values)
        attended = attended.reshape(batch, queries, tracks, self.heads * self.head_dim)
        attended = self.out_proj(attended)
        attended = self.dropout(attended)
        return attended * query_mask[:, :, None, None].to(attended.dtype)

