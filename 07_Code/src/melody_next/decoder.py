from __future__ import annotations

import torch
from torch import nn

from .layers import QueryCrossAttention


class MTDecoder(nn.Module):
    def __init__(self, config, query_mode: str) -> None:
        super().__init__()
        if query_mode not in {"S", "S_film", "A0", "A0g", "A1"}:
            raise ValueError("query_mode must be S, S_film, A0, A0g or A1")
        self.query_mode = query_mode
        dim = config.d_model
        self.h_proj = nn.Linear(dim, dim)
        self.e_proj = nn.Linear(dim, dim)
        self.residual_norm = nn.LayerNorm(dim)
        self.cross_attention = QueryCrossAttention(
            dim=dim,
            heads=config.region_heads,
            window_length=config.window_length,
            dropout=config.dropout,
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, config.ffn_multiplier * dim),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.ffn_multiplier * dim, dim),
        )
        self.prediction = nn.Sequential(
            nn.Linear(3 * dim, dim),
            nn.SiLU(),
            nn.Linear(dim, 1),
        )

        # S_film: keep one shared attention, then modulate the shared readout
        # per track. Zero-init means the arm starts exactly at S.
        self.film = None
        if query_mode == "S_film":
            self.film = nn.Linear(dim, 2 * dim)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

        # A0g: separate normalisation for the anchor and track branches, with a
        # zero-initialised gate. At gate=0 this is S; the gate is learned.
        self.h_norm = None
        self.e_norm = None
        self.query_gate = None
        if query_mode == "A0g":
            self.h_norm = nn.LayerNorm(dim)
            self.e_norm = nn.LayerNorm(dim)
            self.query_gate = nn.Parameter(torch.zeros(1))

        self.a1_interaction = None
        if query_mode == "A1":
            rank = config.a1_rank
            self.a1_interaction = nn.ModuleDict(
                {
                    "h": nn.Linear(dim, rank, bias=False),
                    "e": nn.Linear(dim, rank, bias=False),
                    "out": nn.Linear(rank, dim),
                }
            )
            nn.init.zeros_(self.a1_interaction["out"].weight)
            nn.init.zeros_(self.a1_interaction["out"].bias)

    def forward(
        self,
        anchors: torch.Tensor,
        track_embeddings: torch.Tensor,
        memory: torch.Tensor,
        query_centers: torch.Tensor,
        region_centers: torch.Tensor,
        query_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, queries, dim = anchors.shape
        tracks = track_embeddings.shape[2]

        if self.query_mode in {"S", "S_film"}:
            shared_residual = self.residual_norm(self.h_proj(anchors))
            shared_query = shared_residual[:, :, None, :]
            attended = self.cross_attention(
                query=shared_query,
                memory=memory,
                query_centers=query_centers,
                region_centers=region_centers,
                query_mask=query_mask,
            )
            shared_output = self._query_ffn(
                shared_query,
                attended,
            )
            if self.film is not None:
                gamma, beta = self.film(track_embeddings).chunk(2, dim=-1)
                selected_output = shared_output * (1.0 + gamma) + beta
            else:
                selected_output = shared_output.expand(-1, -1, tracks, -1)
        else:
            h_add = self.h_proj(anchors)[:, :, None, :]
            e_add = self.e_proj(track_embeddings)
            if self.query_mode == "A0g":
                residual_query = self.h_norm(h_add) + self.query_gate * self.e_norm(e_add)
                attention_query = residual_query
            else:
                additive = h_add + e_add
                residual_query = additive
                attention_query = additive
                if self.a1_interaction is not None:
                    product = (
                        self.a1_interaction["h"](anchors)[:, :, None, :]
                        * self.a1_interaction["e"](track_embeddings)
                    )
                    attention_query = additive + self.a1_interaction["out"](product)

                residual_query = self.residual_norm(residual_query)
                attention_query = self.residual_norm(attention_query)
            attended = self.cross_attention(
                query=attention_query,
                memory=memory,
                query_centers=query_centers,
                region_centers=region_centers,
                query_mask=query_mask,
            )
            selected_output = self._query_ffn(residual_query, attended)

        expanded_anchors = anchors[:, :, None, :].expand(-1, -1, tracks, -1)
        expanded_conditions = track_embeddings.expand(-1, queries, -1, -1)
        fused = torch.cat(
            (selected_output, expanded_anchors, expanded_conditions),
            dim=-1,
        )
        logits = self.prediction(fused).squeeze(-1)
        return logits * query_mask[:, :, None].to(logits.dtype)

    def _query_ffn(
        self,
        residual_query: torch.Tensor,
        attended: torch.Tensor,
    ) -> torch.Tensor:
        first = residual_query + attended
        return first + self.ffn(self.ffn_norm(first))

