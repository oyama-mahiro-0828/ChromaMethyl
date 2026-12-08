from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .contracts import validate_model_inputs
from .decoder import MTDecoder
from .encoder import ErefEncoder, MultiScaleAnchors
from .geometry import cpg_centers, region_centers


@dataclass(frozen=True)
class MelodyNextConfig:
    dna_channels: int = 4
    window_length: int = 10000
    d_model: int = 128
    region_tokens: int = 100
    region_heads: int = 4
    region_layers: int = 2
    ffn_multiplier: int = 4
    num_tracks: int = 39
    dropout: float = 0.0
    a1_rank: int = 16

    def __post_init__(self) -> None:
        if self.dna_channels < 1:
            raise ValueError("dna_channels must be positive")
        if self.window_length <= 1:
            raise ValueError("window_length must be greater than one")
        if self.d_model <= 0:
            raise ValueError("d_model must be positive")
        if self.region_tokens <= 0:
            raise ValueError("region_tokens must be positive")
        if self.region_heads <= 0 or self.d_model % self.region_heads:
            raise ValueError("d_model must be divisible by region_heads")
        if self.region_layers <= 0:
            raise ValueError("region_layers must be positive")
        if self.ffn_multiplier <= 0:
            raise ValueError("ffn_multiplier must be positive")
        if self.num_tracks != 39:
            raise ValueError("this MT scaffold fixes num_tracks to 39")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.a1_rank <= 0:
            raise ValueError("a1_rank must be positive")


class MelodyNextMT(nn.Module):
    def __init__(self, config: MelodyNextConfig, query_mode: str = "S") -> None:
        super().__init__()
        self.config = config
        self.query_mode = query_mode
        self.encoder = ErefEncoder(config)
        self.anchors = MultiScaleAnchors(config)
        self.track_embeddings = nn.Embedding(config.num_tracks, config.d_model)
        self.decoder = MTDecoder(config, query_mode=query_mode)
        centers = region_centers(config.region_tokens, stride=100)
        self.register_buffer("region_centers", centers, persistent=True)

    def forward(
        self,
        dna: torch.Tensor,
        cpg_positions: torch.Tensor,
        query_mask: torch.Tensor,
        track_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        validate_model_inputs(dna, cpg_positions, query_mask, window_length=self.config.window_length)
        if dna.device != self.encoder.stem.weight.device:
            raise ValueError("model and input tensors must use the same device")
        track_ids = self._normalize_track_ids(
            track_ids,
            batch=dna.shape[0],
            queries=cpg_positions.shape[1],
        )
        if cpg_positions.shape[1] == 0:
            return dna.new_empty((dna.shape[0], 0, self.config.num_tracks))
        cpg_positions = torch.where(query_mask, cpg_positions.to(torch.long), 0)
        encoded = self.encoder(dna)
        anchored = self.anchors(
            encoded.h0,
            encoded.h1,
            encoded.h2,
            cpg_positions,
            query_mask,
        )
        conditions = self.track_embeddings(track_ids)
        return self.decoder(
            anchors=anchored,
            track_embeddings=conditions,
            memory=encoded.region_memory,
            query_centers=cpg_centers(cpg_positions),
            region_centers=self.region_centers.to(encoded.region_memory.device),
            query_mask=query_mask,
        )

    def _normalize_track_ids(
        self,
        track_ids: torch.Tensor | None,
        batch: int,
        queries: int,
    ) -> torch.Tensor:
        if track_ids is None:
            base = torch.arange(
                self.config.num_tracks,
                device=self.track_embeddings.weight.device,
                dtype=torch.long,
            )
            return base.expand(batch, queries, -1)
        if track_ids.dtype != torch.long:
            raise ValueError("track_ids must use torch.long")
        if track_ids.device != self.track_embeddings.weight.device:
            raise ValueError("track_ids and model must use the same device")
        if track_ids.ndim not in (1, 2, 3):
            raise ValueError("track_ids must have one, two or three dimensions")
        if track_ids.shape[-1] != self.config.num_tracks:
            raise ValueError("track_ids must contain all 39 track IDs")
        canonical = torch.arange(self.config.num_tracks, device=track_ids.device)
        if not torch.equal(track_ids.sort(dim=-1).values, canonical.expand_as(track_ids)):
            raise ValueError("track_ids must be a permutation of 0..38 without duplicates")
        if track_ids.ndim == 1:
            if track_ids.numel() != self.config.num_tracks:
                raise ValueError("one-dimensional track_ids must contain 39 IDs")
            return track_ids.expand(batch, queries, -1)
        if track_ids.ndim == 2:
            if track_ids.shape != (queries, self.config.num_tracks):
                raise ValueError(
                    "two-dimensional track_ids must have shape [queries, 39]"
                )
            return track_ids.unsqueeze(0).expand(batch, -1, -1)
        if track_ids.ndim == 3:
            expected = (batch, queries, self.config.num_tracks)
            if track_ids.shape != expected:
                raise ValueError(
                    f"three-dimensional track_ids must have shape {expected}"
                )
            return track_ids
        raise ValueError("track_ids must have one, two or three dimensions")

