"""Base-resolution decoder arm (E-base): true per-base output for dense supervision.

The E-dense arm upsampled 100 region tokens x100, so every base inside a 100 bp
block shared one value and the model could not separate CpG from background.
This decoder keeps the Eref encoder and adds a U-Net style path back to 10,000 bp:

  region memory (100) -> h2 grid (500) -> h1 grid (2500) -> h0 grid (10000) -> 39 tracks

with concatenative long skips from the encoder at each scale, mirroring the
paper's U-Net decoder while keeping the multi-scale region representation.

``BaseDecoderArm`` preserves the original 2026-10-27 architecture exactly
(no decoder normalization, 39-channel count regression).  ``BaseDecoderArmV2``
is the opt-in version with GroupNorm in every decoder block and a single
channel for the track-independent CpG-count target.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from melody_next.model import MelodyNextConfig
from melody_next.encoder import ErefEncoder


def _block(cin: int, cout: int, *, norm: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Conv1d(cin, cout, kernel_size=3, padding=1)]
    if norm:
        layers.append(nn.GroupNorm(1, cout))
    layers.append(nn.SiLU())
    layers.append(nn.Conv1d(cout, cout, kernel_size=3, padding=1))
    if norm:
        layers.append(nn.GroupNorm(1, cout))
    layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class BaseDecoderArm(nn.Module):
    def __init__(
        self,
        config: MelodyNextConfig | None = None,
        n_track: int = 39,
        dilations: tuple[int, ...] | None = None,
        use_norm: bool = False,
        aux_count_channels: int = 39,
        use_residual_shortcut: bool = False,
        upsample_mode: str = "nearest",
        encoder_dilations: tuple[int, ...] = (1, 1, 1, 1),
        region_gate: bool = False,
        use_25bp: bool = False,
    ) -> None:
        super().__init__()
        if aux_count_channels <= 0:
            raise ValueError("aux_count_channels must be positive")
        if upsample_mode not in {"nearest", "linear"}:
            raise ValueError("upsample_mode must be nearest or linear")
        self.config = config or MelodyNextConfig()
        dim = self.config.d_model
        self.use_norm = use_norm
        self.aux_count_channels = aux_count_channels
        self.upsample_mode = upsample_mode
        self.use_25bp = use_25bp
        self.encoder = ErefEncoder(self.config, dilations=encoder_dilations,
                                   region_gate=region_gate)
        region_layers: list[nn.Module] = [nn.Conv1d(dim, dim, 1)]
        if use_norm:
            region_layers.append(nn.GroupNorm(1, dim))
        region_layers.append(nn.SiLU())
        self.region_proj = nn.Sequential(*region_layers)
        self.up_h2 = _block(2 * dim, dim, norm=use_norm)
        self.up_h1 = _block(2 * dim, dim, norm=use_norm)
        self.up_h0 = _block(2 * dim, dim, norm=use_norm)
        self.up_h25 = _block(2 * dim, dim, norm=use_norm) if use_25bp else None
        if use_residual_shortcut:
            self.up_h2_res = nn.Conv1d(2 * dim, dim, kernel_size=1)
            self.up_h1_res = nn.Conv1d(2 * dim, dim, kernel_size=1)
            self.up_h0_res = nn.Conv1d(2 * dim, dim, kernel_size=1)
            for layer in (self.up_h2_res, self.up_h1_res, self.up_h0_res):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        else:
            self.up_h2_res = None
            self.up_h1_res = None
            self.up_h0_res = None
        head_layers: list[nn.Module] = [nn.Conv1d(dim, dim, kernel_size=3, padding=1)]
        if use_norm:
            head_layers.append(nn.GroupNorm(1, dim))
        head_layers.extend([nn.SiLU(), nn.Conv1d(dim, n_track, kernel_size=1)])
        self.head = nn.Sequential(*head_layers)
        if dilations:
            blocks = []
            for d in dilations:
                layers: list[nn.Module] = [
                    nn.Conv1d(dim, dim, kernel_size=3, padding=d, dilation=d)
                ]
                if use_norm:
                    layers.append(nn.GroupNorm(1, dim))
                layers.append(nn.SiLU())
                blocks.append(nn.Sequential(*layers))
            self.dilate = nn.Sequential(*blocks)
        else:
            self.dilate = None
        self.aux_norm = nn.GroupNorm(1, dim) if use_norm else nn.Identity()
        self.aux_region = nn.Conv1d(dim, n_track, kernel_size=1)
        self.aux_count = nn.Conv1d(dim, aux_count_channels, kernel_size=1)

    def set_region_gate(self, value: float) -> None:
        for layer in self.encoder.layers:
            gate = getattr(layer, "gate", None)
            if gate is not None:
                gate.data.fill_(float(value))

    def _upsample(self, x: torch.Tensor, size: int) -> torch.Tensor:
        if self.upsample_mode == "linear":
            return F.interpolate(x, size=size, mode="linear", align_corners=False)
        return F.interpolate(x, size=size, mode="nearest")

    def forward(self, dna: torch.Tensor):
        enc = self.encoder(dna)
        h0, h1, h2 = enc.h0, enc.h1, enc.h2
        memory = enc.region_memory.transpose(1, 2)          # (B, dim, 100)

        x = self.region_proj(memory)
        if self.up_h25 is not None:
            h25 = F.adaptive_avg_pool1d(h1, 400)
            x = self._upsample(x, h25.shape[-1])
            x = self.up_h25(torch.cat((x, h25), dim=1))
        x = self._upsample(x, h2.shape[-1])
        cat2 = torch.cat((x, h2), dim=1)
        x = self.up_h2(cat2)
        if self.up_h2_res is not None:
            x = x + self.up_h2_res(cat2)
        x = self._upsample(x, h1.shape[-1])
        cat1 = torch.cat((x, h1), dim=1)
        x = self.up_h1(cat1)
        if self.up_h1_res is not None:
            x = x + self.up_h1_res(cat1)
        x = self._upsample(x, h0.shape[-1])
        cat0 = torch.cat((x, h0), dim=1)
        x = self.up_h0(cat0)
        if self.up_h0_res is not None:
            x = x + self.up_h0_res(cat0)

        if self.dilate is not None:
            x = x + self.dilate(x)
        logits = self.head(x).transpose(1, 2)               # (B, 10000, 39)
        region = self.aux_norm(enc.region_memory.transpose(1, 2))
        return logits, self.aux_region(region).transpose(1, 2), \
            self.aux_count(region).transpose(1, 2)


class BaseDecoderArmV2(BaseDecoderArm):
    """E-base with decoder normalization and a 1-channel count head.

    This is a new arm rather than a change to ``BaseDecoderArm`` so existing
    checkpoints keep loading with the original module layout.
    """

    def __init__(
        self,
        config: MelodyNextConfig | None = None,
        n_track: int = 39,
        dilations: tuple[int, ...] | None = None,
        region_gate: bool = False,
    ) -> None:
        super().__init__(
            config=config,
            n_track=n_track,
            dilations=dilations,
            use_norm=True,
            aux_count_channels=1,
            region_gate=region_gate,
        )


class BaseDecoderArmV2Gate(BaseDecoderArmV2):
    """V2 with a learnable scalar gate on each region-attention residual."""

    def __init__(
        self,
        config: MelodyNextConfig | None = None,
        n_track: int = 39,
        dilations: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__(
            config=config,
            n_track=n_track,
            dilations=dilations,
            region_gate=True,
        )


class BaseDecoderArmV4(BaseDecoderArm):
    """E-base V2 plus a 25 bp decoder stage/skip; keeps the 1.2M-class trunk."""

    def __init__(
        self,
        config: MelodyNextConfig | None = None,
        n_track: int = 39,
        dilations: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__(
            config=config,
            n_track=n_track,
            dilations=dilations,
            use_norm=True,
            aux_count_channels=1,
            use_25bp=True,
        )


class BaseDecoderArmFusion(BaseDecoderArmV2):
    """DNA + ATAC + histone with modality-specific encoders and cross-attention."""

    def __init__(self, config: MelodyNextConfig | None = None, n_track: int = 39,
                 dilations: tuple[int, ...] | None = None) -> None:
        cfg = MelodyNextConfig(d_model=(config.d_model if config else 128), dna_channels=4)
        super().__init__(cfg, n_track=n_track, dilations=dilations)
        dim = cfg.d_model
        mk = lambda: nn.Sequential(
            nn.Conv1d(39, dim, 3, padding=1), nn.GroupNorm(1, dim), nn.SiLU(),
            nn.Conv1d(dim, dim, 3, padding=1), nn.GroupNorm(1, dim), nn.SiLU())
        self.atac_enc = mk()
        self.hist_enc = mk()
        self.fusion = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.fusion_norm = nn.LayerNorm(dim)
        self.fusion_gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor):
        dna = x[:, :4]
        enc = self.encoder(dna)
        h0, h1, h2 = enc.h0, enc.h1, enc.h2
        atac = self.atac_enc(x[:, 4:43, ::100]).transpose(1, 2)
        hist = self.hist_enc(x[:, 43:82, ::100]).transpose(1, 2)
        tokens = torch.cat([atac, hist], dim=1)
        q = enc.region_memory
        attn, _ = self.fusion(q, tokens, tokens)
        memory = self.fusion_norm(q + self.fusion_gate * attn)

        memory_t = memory.transpose(1, 2)
        y = self.region_proj(memory_t)
        y = self._upsample(y, h2.shape[-1])
        c2 = torch.cat((y, h2), dim=1)
        y = self.up_h2(c2)
        if self.up_h2_res is not None:
            y = y + self.up_h2_res(c2)
        y = self._upsample(y, h1.shape[-1])
        c1 = torch.cat((y, h1), dim=1)
        y = self.up_h1(c1)
        if self.up_h1_res is not None:
            y = y + self.up_h1_res(c1)
        y = self._upsample(y, h0.shape[-1])
        c0 = torch.cat((y, h0), dim=1)
        y = self.up_h0(c0)
        if self.up_h0_res is not None:
            y = y + self.up_h0_res(c0)
        logits = self.head(y).transpose(1, 2)
        region = self.aux_region(self.aux_norm(memory_t)).transpose(1, 2)
        count = self.aux_count(self.aux_norm(memory_t)).transpose(1, 2)
        return logits, region, count


class BaseDecoderArmRNA(BaseDecoderArmV2):
    """82-channel model with an RNA-conditioned per-track output head."""

    def __init__(self, config: MelodyNextConfig | None = None, n_track: int = 39,
                 dilations: tuple[int, ...] | None = None, rna_embedding=None) -> None:
        cfg = MelodyNextConfig(d_model=(config.d_model if config else 128), dna_channels=82)
        super().__init__(cfg, n_track=n_track, dilations=dilations)
        emb = torch.zeros((n_track, 32)) if rna_embedding is None else torch.as_tensor(rna_embedding).float()
        self.register_buffer("rna_embedding", emb)
        self.rna_proj = nn.Linear(32, cfg.d_model)
        self.rna_bias = nn.Parameter(torch.zeros(n_track))

    def forward(self, dna: torch.Tensor):
        enc = self.encoder(dna)
        h0, h1, h2 = enc.h0, enc.h1, enc.h2
        memory = enc.region_memory.transpose(1, 2)
        x = self.region_proj(memory)
        x = self._upsample(x, h2.shape[-1])
        c2 = torch.cat((x, h2), dim=1)
        x = self.up_h2(c2)
        if self.up_h2_res is not None:
            x = x + self.up_h2_res(c2)
        x = self._upsample(x, h1.shape[-1])
        c1 = torch.cat((x, h1), dim=1)
        x = self.up_h1(c1)
        if self.up_h1_res is not None:
            x = x + self.up_h1_res(c1)
        x = self._upsample(x, h0.shape[-1])
        c0 = torch.cat((x, h0), dim=1)
        x = self.up_h0(c0)
        if self.up_h0_res is not None:
            x = x + self.up_h0_res(c0)
        if self.dilate is not None:
            x = x + self.dilate(x)
        q = self.rna_proj(self.rna_embedding)              # (39, dim)
        logits = torch.einsum("td,bdl->btl", q, x) + self.rna_bias[None, :, None]
        logits = logits.transpose(1, 2)
        region = self.aux_norm(enc.region_memory.transpose(1, 2))
        return logits, self.aux_region(region).transpose(1, 2), self.aux_count(region).transpose(1, 2)


class BaseDecoderArmGated(BaseDecoderArmV2):
    """82-channel early fusion with per-track modality gates and dropout."""

    def __init__(self, config: MelodyNextConfig | None = None, n_track: int = 39,
                 dilations: tuple[int, ...] | None = None, dropout_p: float = 0.15) -> None:
        cfg = MelodyNextConfig(d_model=(config.d_model if config else 128), dna_channels=82)
        super().__init__(cfg, n_track=n_track, dilations=dilations)
        self.gate_atac = nn.Parameter(torch.full((n_track,), 4.0))
        self.gate_hist = nn.Parameter(torch.full((n_track,), 4.0))
        self.gate_dna = nn.Parameter(torch.full((1,), 4.0))
        self.dropout_p = float(dropout_p)

    def gate_penalty(self):
        return torch.sigmoid(self.gate_atac).mean() + torch.sigmoid(self.gate_hist).mean()

    def forward(self, x: torch.Tensor):
        dna = x[:, :4] * torch.sigmoid(self.gate_dna)
        atac = x[:, 4:43] * torch.sigmoid(self.gate_atac)[None, :, None]
        hist = x[:, 43:82] * torch.sigmoid(self.gate_hist)[None, :, None]
        if self.training and self.dropout_p > 0:
            b = x.shape[0]
            da = (torch.rand(b, 1, 1, device=x.device) > self.dropout_p).to(x.dtype)
            dh = (torch.rand(b, 1, 1, device=x.device) > self.dropout_p).to(x.dtype)
            atac = atac * da
            hist = hist * dh
        return super().forward(torch.cat([dna, atac, hist], dim=1))


class BaseDecoderArmSparse(nn.Module):
    """CpG-sparse competitor: no 1 bp dense 256ch decoder.

    The encoder produces h1 (4 bp), h2 (20 bp) and 100 region tokens.  A small
    query decoder reads those features plus local DNA at CpG positions and
    scatters predictions back to the dense 10 kb output for the benchmark.
    """

    def __init__(self, config: MelodyNextConfig | None = None, n_track: int = 39,
                 dilations: tuple[int, ...] | None = None) -> None:
        super().__init__()
        self.config = config or MelodyNextConfig()
        self.n_track = n_track
        dim = self.config.d_model
        self.encoder = ErefEncoder(self.config, dilations=dilations or (1, 1, 1, 1))
        self.aux_norm = nn.GroupNorm(1, dim)
        self.aux_region = nn.Conv1d(dim, n_track, kernel_size=1)
        self.aux_count = nn.Conv1d(dim, 1, kernel_size=1)
        self.query = nn.Sequential(
            nn.Linear(4 * dim + 13, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, n_track),
        )

    @staticmethod
    def _cpg_mask(dna: torch.Tensor) -> torch.Tensor:
        # both C and G positions of every CpG are scored by the benchmark
        is_c = dna[:, 1, :] > 0.5
        is_g = dna[:, 2, :] > 0.5
        m = torch.zeros_like(is_c)
        m[:, :-1] = is_c[:, :-1] & is_g[:, 1:]
        m[:, 1:] |= is_c[:, :-1] & is_g[:, 1:]
        return m

    def forward(self, dna: torch.Tensor):
        enc = self.encoder(dna)
        h0, h1, h2 = enc.h0, enc.h1, enc.h2
        memory = enc.region_memory                     # (B, 100, dim)
        B, dim, _ = h1.shape
        mask = self._cpg_mask(dna)
        counts = mask.sum(dim=1)
        nmax = int(counts.max().item()) if counts.numel() else 1
        nmax = max(nmax, 1)
        pos = torch.zeros((B, nmax), dtype=torch.long, device=dna.device)
        qvalid = torch.zeros((B, nmax), dtype=torch.bool, device=dna.device)
        for b in range(B):
            idx = mask[b].nonzero(as_tuple=False).flatten()
            n = int(idx.numel())
            if n:
                pos[b, :n] = idx
                qvalid[b, :n] = True

        def gather_time(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
            # x: (B, dim, T), p: (B, N) -> (B, N, dim)
            idx = p.unsqueeze(1).expand(-1, x.shape[1], -1)
            return torch.gather(x, 2, idx).transpose(1, 2)

        h0g = gather_time(h0, torch.clamp(pos, max=h0.shape[2] - 1))
        h1g = gather_time(h1, torch.clamp(pos // 4, max=h1.shape[2] - 1))
        h2g = gather_time(h2, torch.clamp(pos // 20, max=h2.shape[2] - 1))
        mem_idx = torch.clamp(pos // 100, max=memory.shape[1] - 1)
        memg = torch.gather(memory, 1, mem_idx.unsqueeze(-1).expand(-1, -1, dim))
        local = []
        for off in (-1, 0, 1):
            p = torch.clamp(pos + off, 0, dna.shape[2] - 1)
            local.append(torch.gather(dna, 2, p.unsqueeze(1).expand(-1, 4, -1)).transpose(1, 2))
        feat = torch.cat([h0g, h1g, h2g, memg, *local,
                          (pos.float() / self.config.window_length).unsqueeze(-1)], dim=-1)
        logits = self.query(feat)                      # (B, N, 39)
        dense = torch.zeros((B, self.config.window_length, self.n_track),
                            dtype=logits.dtype, device=logits.device)
        for b in range(B):
            n = int(counts[b].item())
            if n:
                dense[b, pos[b, :n]] = logits[b, :n]
        region = self.aux_region(self.aux_norm(memory_t)).transpose(1, 2)
        count = self.aux_count(self.aux_norm(memory_t)).transpose(1, 2)
        return dense, region, count


class BaseDecoderArmV3(BaseDecoderArm):
    """Structural probe: V2 + dilated encoder + residual decoder shortcuts + linear upsampling.

    The three decoder shortcut projections are zero-initialised, so loading a V2
    checkpoint with ``strict=False`` starts numerically at V2 except for the
    intentional dilation / interpolation changes.
    """

    def __init__(
        self,
        config: MelodyNextConfig | None = None,
        n_track: int = 39,
        dilations: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__(
            config=config,
            n_track=n_track,
            dilations=dilations,
            use_norm=True,
            aux_count_channels=1,
            use_residual_shortcut=True,
            upsample_mode="linear",
            encoder_dilations=(1, 2, 2, 4),
        )
