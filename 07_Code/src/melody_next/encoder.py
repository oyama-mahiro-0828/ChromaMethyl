from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .geometry import physical_coord_to_feature_coord, region_centers
from .layers import LocalResidualBlock, RegionTransformerLayer


@dataclass(frozen=True)
class EncoderOutput:
    h0: torch.Tensor
    h1: torch.Tensor
    h2: torch.Tensor
    region_memory: torch.Tensor

    def __iter__(self):
        yield self.h0
        yield self.h1
        yield self.h2
        yield self.region_memory


class ErefEncoder(nn.Module):
    def __init__(self, config, dilations: tuple[int, ...] = (1, 1, 1, 1),
                 region_gate: bool = False) -> None:
        super().__init__()
        if len(dilations) != 4 or any(d <= 0 for d in dilations):
            raise ValueError("dilations must contain four positive integers")
        if config.window_length % 100:
            raise ValueError("window_length must be divisible by 100")
        if config.window_length // 100 != config.region_tokens:
            raise ValueError(
                "region_tokens must equal window_length / 100 for E-ref"
            )
        dim = config.d_model
        self.stem = nn.Conv1d(
            config.dna_channels,
            dim,
            kernel_size=17,
            padding=8,
        )
        self.h0_block = LocalResidualBlock(dim, dilation=dilations[0])
        self.pool1 = nn.AvgPool1d(kernel_size=4, stride=4)
        self.h1_block = LocalResidualBlock(dim, dilation=dilations[1])
        self.pool2 = nn.AvgPool1d(kernel_size=5, stride=5)
        self.h2_block = LocalResidualBlock(dim, dilation=dilations[2])
        self.pool3 = nn.AvgPool1d(kernel_size=5, stride=5)
        self.region_block = LocalResidualBlock(dim, dilation=dilations[3])
        self.layers = nn.ModuleList(
            RegionTransformerLayer(
                dim=dim,
                heads=config.region_heads,
                ffn_multiplier=config.ffn_multiplier,
                window_length=config.window_length,
                dropout=config.dropout,
                gated=region_gate,
            )
            for _ in range(config.region_layers)
        )
        centers = region_centers(config.region_tokens, stride=100)
        self.register_buffer("region_centers", centers, persistent=True)

    def forward(self, dna: torch.Tensor) -> EncoderOutput:
        x = self.stem(dna)
        h0 = self.h0_block(x)
        h1 = self.h1_block(self.pool1(h0))
        h2 = self.h2_block(self.pool2(h1))
        memory = self.region_block(self.pool3(h2))
        memory = memory.transpose(1, 2)
        for layer in self.layers:
            memory = layer(memory, self.region_centers.to(memory.device))
        return EncoderOutput(
            h0=h0,
            h1=h1,
            h2=h2,
            region_memory=memory,
        )


class MultiScaleAnchors(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        dim = config.d_model
        self.window_length = config.window_length
        self.project = nn.Linear(4 * dim, dim)

    @staticmethod
    def _gather_index(features: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        batch, channels, _ = features.shape
        expanded = index[:, None, :].expand(batch, channels, -1)
        return torch.gather(features, dim=2, index=expanded).transpose(1, 2)

    @staticmethod
    def _linear_sample(
        features: torch.Tensor,
        coordinate: torch.Tensor,
    ) -> torch.Tensor:
        length = features.shape[-1]
        coordinate = coordinate.clamp(0.0, float(length - 1))
        left = torch.floor(coordinate).to(torch.long)
        right = (left + 1).clamp_max(length - 1)
        weight = (coordinate - left.to(coordinate.dtype)).unsqueeze(-1)
        left_features = MultiScaleAnchors._gather_index(features, left)
        right_features = MultiScaleAnchors._gather_index(features, right)
        return left_features * (1.0 - weight) + right_features * weight

    def forward(
        self,
        h0: torch.Tensor,
        h1: torch.Tensor,
        h2: torch.Tensor,
        cpg_positions: torch.Tensor,
        query_mask: torch.Tensor,
    ) -> torch.Tensor:
        positions = cpg_positions.clamp(0, self.window_length - 2)
        h0_c = self._gather_index(h0, positions)
        h0_g = self._gather_index(h0, positions + 1)

        center = positions.to(h0.dtype) + 0.5
        h1_anchor = self._linear_sample(
            h1,
            physical_coord_to_feature_coord(center, stride=4),
        )
        h2_anchor = self._linear_sample(
            h2,
            physical_coord_to_feature_coord(center, stride=20),
        )
        anchored = self.project(
            torch.cat((h0_c, h0_g, h1_anchor, h2_anchor), dim=-1)
        )
        return anchored * query_mask[:, :, None].to(anchored.dtype)

