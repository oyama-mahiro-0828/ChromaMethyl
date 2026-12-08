#!/usr/bin/env python3
"""Figure 1 — ChromaMethyl-Style Two-Tier Pure-Vector Architecture & Transfer Framework.

Built strictly following ChromaMethyl Fig. 1 editorial grammar (zero AI KPI cards,
zero pastel checkerboards, zero redundant locus tracks, zero fake bar histograms):
  - Panel a (Top Tier): Core ChromaMethyl Architecture
      Row 1A: Borderless PyMOL 3D Nucleosome (PDB 1KX5, 1.94 Å) -> Input feature
              capsules (10-kb DNA 4ch + 100-bp Chromatin) -> slender vertical pastel
              encoder/transformer/decoder modules with orthogonal 90-deg connectors ->
              mini L-axis CpG probability glyph.
      Row 1B: Three borderless pale-tinted zoom-in cards directly beneath Row 1A:
              (1) Multi-Scale Chromatin-Sequence Fusion (1 / 4 / 20 bp kernels)
              (2) 2x Region Transformer (100 tokens: Local-aware & Global-aware Attn)
              (3) BaseArmV2 U-Net Skip Decoder & Dual-Resolution Supervision
  - Panel b (Bottom-Left & Center): Unified Normal-to-Cancer Transfer & Deployment
      Left neutral-grey matched inputs -> Center split into upper ice-blue zone
      (39-track Normal Panel 1.54 M + Zero-shot Unseen Transfer 8ch->1 Frozen) and
      lower mint-sage zone (Pan-Cancer 5ch ATAC 1.19 M, strict 5-fold OOF 339+65,
      LOCO + AML quantile calibration).
  - Panel c (Bottom-Right): Mechanistic & Biological Readouts
      Buttercream zone with 3 clean ChromaMethyl readout modules linking directly to
      manuscript proofs (Figs. 2-8, Extended Data Figs. 1-12).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np

from figstyle_pub import (
    DOUBLE_COL_W,
    PAL,
    add_pdb_render,
    apply_pub_style,
    save_pub_fig,
)

# ---------------------------------------------------------------------------
# Exact ChromaMethyl Fig. 1 Palette
# ---------------------------------------------------------------------------
ZONE_GREY = "#F3F4F6"
ZONE_CREAM = "#FCF7E8"
ZONE_PEACH = "#FAF0E9"
ZONE_BLUE = "#EEF3F8"
ZONE_SAGE = "#EFF6EE"

MOD_BLUE = "#D4E3F0"
MOD_GOLD = "#F8DE8C"
MOD_PEACH = "#F7D7BE"
MOD_SAGE = "#D2E3C3"
MOD_MAUVE = "#E6CEE0"
MOD_CREAM = "#FDF3DC"

STROKE = "#2C3238"
INK = "#1E2329"
MUTED = "#555D66"
RED_TRAIN = "#D94136"
BLUE_FROZEN = "#2F7EC2"


def _kx(ax: plt.Axes) -> float:
    """Data-unit X/Y ratio so geometric circles and squares render at exact 1:1 physical aspect."""
    fig = ax.figure
    bb = ax.get_position()
    w_in = max(bb.width * fig.get_figwidth(), 1e-4)
    h_in = max(bb.height * fig.get_figheight(), 1e-4)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return ((x1 - x0) / w_in) / ((y1 - y0) / h_in)


def _zone(ax: plt.Axes, x: float, y: float, w: float, h: float, fc: str, r: float = 0.14, z: float = 1) -> None:
    """Borderless pale-tinted ChromaMethyl background zone."""
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
        fc=fc, ec="none", zorder=z,
    ))


def _mod(
    ax: plt.Axes, x: float, y: float, w: float, h: float, fc: str,
    label: str = "", fs: float = 5.4, fw: str = "bold", rot: float = 0.0,
    r: float = 0.08, lw: float = 0.70, ec: str = STROKE, ls: str = "-",
    z: float = 4, text_col: str = INK, sub: str = "", sub_fs: float = 4.4,
) -> None:
    """Crisp ChromaMethyl rounded module block."""
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
        fc=fc, ec=ec, lw=lw, ls=ls, zorder=z,
    ))
    if label:
        cx, cy = x + w / 2.0, y + h / 2.0
        if sub and rot == 0.0:
            ax.text(cx, cy + h * 0.16, label, ha="center", va="center",
                    fontsize=fs, fontweight=fw, color=text_col, zorder=z + 1)
            ax.text(cx, cy - h * 0.21, sub, ha="center", va="center",
                    fontsize=sub_fs, color=MUTED, zorder=z + 1)
        else:
            ax.text(cx, cy, label, ha="center", va="center", rotation=rot,
                    fontsize=fs, fontweight=fw, color=text_col, linespacing=1.12, zorder=z + 1)


def _arr(
    ax: plt.Axes, pts: list[tuple[float, float]], col: str = "#22262A",
    lw: float = 0.72, ls: str = "-", head: bool = True, z: float = 6,
) -> None:
    """Strictly orthogonal (or straight) polyline ending with a crisp triangular arrowhead."""
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=col, lw=lw, ls=ls, solid_capstyle="butt",
                solid_joinstyle="miter", zorder=z)
    p0, p1 = pts[-2], pts[-1]
    if head:
        ax.add_patch(FancyArrowPatch(
            p0, p1, arrowstyle="-|>", mutation_scale=5.8, linewidth=lw, color=col,
            linestyle=ls, capstyle="butt", joinstyle="miter", zorder=z + 0.2,
            shrinkA=0.0, shrinkB=0.4,
        ))
    else:
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=col, lw=lw, ls=ls, zorder=z)


def _op_circle(ax: plt.Axes, x: float, y: float, sym: str = "+", r_y: float = 0.145, z: float = 7) -> None:
    """Exact 1:1 physical circle operator (⊕ or ⊗)."""
    kx = _kx(ax)
    rx, ry = r_y * kx, r_y
    ax.add_patch(Ellipse((x, y), 2 * rx, 2 * ry, fc="#FFFFFF", ec=STROKE, lw=0.72, zorder=z))
    if sym == "+":
        ax.plot([x - rx * 0.56, x + rx * 0.56], [y, y], color=STROKE, lw=0.80, zorder=z + 0.2)
        ax.plot([x, x], [y - ry * 0.56, y + ry * 0.56], color=STROKE, lw=0.80, zorder=z + 0.2)
    elif sym == "x":
        d = 0.44
        ax.plot([x - rx * d, x + rx * d], [y - ry * d, y + ry * d], color=STROKE, lw=0.80, zorder=z + 0.2)
        ax.plot([x - rx * d, x + rx * d], [y + ry * d, y - ry * d], color=STROKE, lw=0.80, zorder=z + 0.2)


def _status_badge(ax: plt.Axes, x: float, y: float, kind: str, r_y: float = 0.105, z: float = 8) -> None:
    """Crisp vector Trainable (red dot/ring) or Frozen (ice-blue 6-spoke crystal) badge."""
    kx = _kx(ax)
    rx, ry = r_y * kx, r_y
    if kind == "train":
        ax.add_patch(Ellipse((x, y), 2.15 * rx, 2.15 * ry, fc="#FDEAE8", ec=RED_TRAIN, lw=0.62, zorder=z))
        ax.add_patch(Ellipse((x, y), 1.05 * rx, 1.05 * ry, fc=RED_TRAIN, ec="none", zorder=z + 0.2))
    else:
        ax.add_patch(Ellipse((x, y), 2.15 * rx, 2.15 * ry, fc="#E8F3FC", ec=BLUE_FROZEN, lw=0.62, zorder=z))
        for deg in (0, 60, 120):
            rad = np.deg2rad(deg)
            dx, dy = np.cos(rad) * rx * 0.72, np.sin(rad) * ry * 0.72
            ax.plot([x - dx, x + dx], [y - dy, y + dy], color=BLUE_FROZEN, lw=0.68, zorder=z + 0.2)


def _dashed_capsule(
    ax: plt.Axes, x: float, y: float, w: float, h: float,
    pill_cols: list[str], horizontal: bool = True,
    highlight_frac: tuple[float, float] | None = None,
    highlight_col: str = MOD_MAUVE, z: float = 4,
) -> None:
    """ChromaMethyl signature dashed rounded capsule enclosing aligned pastel feature pills."""
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.07",
        fc="#FFFFFF", ec="#454C54", lw=0.58, ls="--", zorder=z,
    ))
    n = len(pill_cols)
    pad_x = 0.055 if horizontal else 0.05
    pad_y = 0.048 if horizontal else 0.05
    if horizontal:
        gap = 0.045
        pw = (w - 2 * pad_x - (n - 1) * gap) / n
        ph = h - 2 * pad_y
        for i, c in enumerate(pill_cols):
            px = x + pad_x + i * (pw + gap)
            ax.add_patch(FancyBboxPatch(
                (px, y + pad_y), pw, ph, boxstyle="round,pad=0.0,rounding_size=0.035",
                fc=c, ec="#59616B", lw=0.35, zorder=z + 0.3,
            ))
        if highlight_frac is not None:
            f0, f1 = highlight_frac
            hx = x + pad_x + f0 * (w - 2 * pad_x)
            hw = (f1 - f0) * (w - 2 * pad_x)
            ax.add_patch(FancyBboxPatch(
                (hx, y + 0.025), hw, h - 0.05, boxstyle="round,pad=0.0,rounding_size=0.04",
                fc=highlight_col, alpha=0.55, ec="#8F5C83", lw=0.55, zorder=z + 0.6,
            ))
    else:
        gap = 0.040
        ph = (h - 2 * pad_y - (n - 1) * gap) / n
        pw = w - 2 * pad_x
        for i, c in enumerate(pill_cols):
            py = y + h - pad_y - (i + 1) * ph - i * gap
            ax.add_patch(FancyBboxPatch(
                (x + pad_x, py), pw, ph, boxstyle="round,pad=0.0,rounding_size=0.035",
                fc=c, ec="#59616B", lw=0.35, zorder=z + 0.3,
            ))


def _draw_attn_square(ax: plt.Axes, x: float, y: float, side_y: float, mode: str = "local", z: float = 5) -> None:
    """Exact 1:1 physical square Local (diagonal-banded) or Global (full grid) attention matrix."""
    kx = _kx(ax)
    sw, sh = side_y * kx, side_y
    ax.add_patch(Rectangle((x, y), sw, sh, fc="#FFFFFF", ec="#454C54", lw=0.55, zorder=z))
    n = 6
    cw, ch = sw / n, sh / n
    for r in range(n):
        for c in range(n):
            if mode == "local":
                d = abs(r - c)
                if d == 0:
                    fc, al = "#4E89B4", 0.90
                elif d == 1:
                    fc, al = "#9CC2DE", 0.72
                else:
                    fc, al = "#F6F8FA", 1.0
            else:
                v = 0.25 + 0.60 * ((np.sin(r * 1.4 + c * 0.9) + 1.0) / 2.0)
                if r == c:
                    v = min(0.95, v + 0.25)
                fc, al = "#4E89B4", float(v)
            ax.add_patch(Rectangle(
                (x + c * cw, y + sh - (r + 1) * ch), cw, ch,
                fc=fc, alpha=al, ec="#FFFFFF", lw=0.28, zorder=z + 0.2,
            ))
    ax.add_patch(Rectangle((x, y), sw, sh, fc="none", ec="#454C54", lw=0.55, zorder=z + 0.4))


def _draw_mini_prob_glyph(ax: plt.Axes, x: float, y: float, w: float, h: float, z: float = 5) -> None:
    """Crisp ChromaMethyl L-axis CpG methylation probability glyph (0 to 1)."""
    # L-axes
    ax.plot([x, x, x + w], [y + h, y, y], color=STROKE, lw=0.72, zorder=z + 0.4)
    ax.text(x - 0.08, y + h * 0.96, "1", ha="right", va="top", fontsize=4.3, color=MUTED, zorder=z + 0.5)
    ax.text(x - 0.08, y + 0.02, "0", ha="right", va="bottom", fontsize=4.3, color=MUTED, zorder=z + 0.5)
    vals = [0.84, 0.78, 0.16, 0.12, 0.20, 0.82, 0.88]
    cols = ["#5C8EB8", "#5C8EB8", "#D96A5E", "#D96A5E", "#D96A5E", "#5C8EB8", "#5C8EB8"]
    bw = (w * 0.82) / len(vals)
    step = (w * 0.90) / len(vals)
    for i, (v, c) in enumerate(zip(vals, cols)):
        bx = x + w * 0.06 + i * step
        bh = v * h * 0.88
        ax.add_patch(Rectangle((bx, y), bw * 0.70, bh, fc=c, ec="none", zorder=z + 0.2))


def _draw_tapered_frame(ax: plt.Axes, x: float, y: float, w: float, h: float, fc: str = "#FFFFFF", z: float = 3) -> None:
    """ChromaMethyl signature tapered encoder-decoder housing frame."""
    dip = h * 0.16
    pts = [
        (x, y),
        (x + w * 0.36, y + dip),
        (x + w * 0.64, y + dip),
        (x + w, y),
        (x + w, y + h),
        (x + w * 0.64, y + h - dip),
        (x + w * 0.36, y + h - dip),
        (x, y + h),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec="#6A727C", lw=0.62, ls="--", zorder=z))


def _draw_readout_icon(ax: plt.Axes, x: float, y: float, side_y: float, kind: str, z: float = 5) -> None:
    """Tiny crisp 1:1 scientific schematic icon for Panel c readouts (zero AI donuts/checkerboards)."""
    kx = _kx(ax)
    sw, sh = side_y * kx, side_y
    ax.add_patch(FancyBboxPatch(
        (x, y), sw, sh, boxstyle="round,pad=0.0,rounding_size=0.05",
        fc="#FFFFFF", ec="#7A838E", lw=0.52, zorder=z,
    ))
    if kind == "grammar":
        # Tiny sequence-motif attribution baseline + upward/downward peaks
        ym = y + sh * 0.50
        ax.plot([x + sw * 0.08, x + sw * 0.92], [ym, ym], color="#8E96A0", lw=0.45, zorder=z + 0.2)
        hs = [0.14, -0.10, -0.34, -0.38, -0.26, 0.20, -0.12]
        cs = ["#2E8B57", "#2A5CA8", "#E39B22", "#E39B22", "#2E8B57", "#CF3A3A", "#2A5CA8"]
        for i, (hv, c) in enumerate(zip(hs, cs)):
            bx = x + sw * (0.14 + i * 0.11)
            ax.plot([bx, bx], [ym, ym + hv * sh], color=c, lw=1.45, solid_capstyle="butt", zorder=z + 0.4)
    elif kind == "manifold":
        # Tiny 2-cluster UMAP separation dots (cobalt blue vs crimson)
        rng = np.random.default_rng(7)
        cx1 = x + sw * (0.28 + 0.08 * rng.standard_normal(7))
        cy1 = y + sh * (0.34 + 0.10 * rng.standard_normal(7))
        cx2 = x + sw * (0.72 + 0.08 * rng.standard_normal(7))
        cy2 = y + sh * (0.68 + 0.10 * rng.standard_normal(7))
        ax.scatter(cx1, cy1, s=4.0, color="#4A72B0", edgecolors="none", zorder=z + 0.4)
        ax.scatter(cx2, cy2, s=4.0, color="#CF4D56", edgecolors="none", zorder=z + 0.4)
    else:
        # Tiny base-res promoter methylation stem track with highlighted hypomethylation dip
        ax.add_patch(Rectangle((x + sw * 0.34, y + sh * 0.12), sw * 0.30, sh * 0.76,
                               fc="#D4E3F0", alpha=0.65, ec="none", zorder=z + 0.1))
        ax.plot([x + sw * 0.10, x + sw * 0.90], [y + sh * 0.15, y + sh * 0.15], color=STROKE, lw=0.50, zorder=z + 0.2)
        vals = [0.66, 0.62, 0.16, 0.12, 0.18, 0.60, 0.68]
        for i, v in enumerate(vals):
            bx = x + sw * (0.16 + i * 0.112)
            ax.plot([bx, bx], [y + sh * 0.15, y + sh * (0.15 + v)], color="#3F74A6", lw=1.15, zorder=z + 0.4)


def main() -> None:
    apply_pub_style()
    fig = plt.figure(figsize=(DOUBLE_COL_W, 5.95), facecolor=PAL["white"])
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 16.0)
    ax.set_ylim(0.0, 10.4)
    ax.axis("off")

    # =========================================================================
    # TIER 1 (PANEL a): CHROMAMETHYL ARCHITECTURE — ChromaMethyl Fig. 1 Exact Grammar
    # =========================================================================
    ax.text(0.20, 10.18, "a", fontsize=10.5, fontweight="bold", color=INK, va="top", ha="left")
    ax.text(8.00, 10.16, "ChromaMethyl Architecture", fontsize=8.8, fontweight="bold",
            color=INK, va="top", ha="center")

    # Top-right clean operator legend (exact ChromaMethyl Fig. 1 style)
    _op_circle(ax, 12.12, 10.04, sym="x", r_y=0.115)
    ax.text(12.34, 10.04, "CpG Mask / Gate", fontsize=5.1, color=INK, va="center", ha="left")
    _op_circle(ax, 14.32, 10.04, sym="+", r_y=0.115)
    ax.text(14.54, 10.04, "Skip / Addition", fontsize=5.1, color=INK, va="center", ha="left")

    # --- Row 1A: Macro Pipeline (y = 7.70 .. 9.65) ---
    # 1. Borderless real PyMOL 3D Nucleosome render floating on pure white
    render_path = Path(r"e:\antigravity\melody\figures_pub\pdb_renders\nucleosome_1kx5.png")
    assert render_path.exists(), f"Missing nucleosome render: {render_path}"
    ax_nuc = fig.add_axes([0.008, 0.772, 0.140, 0.162])
    add_pdb_render(ax_nuc, render_path, title="", subtitle="", pdb_badge="",
                   pad_frac=0.02, target_aspect=None, bg_color="#FFFFFF", border_color="none")
    for sp in ax_nuc.spines.values():
        sp.set_visible(False)
    ax_nuc.set_facecolor("none")
    ax.text(1.28, 7.92, "Chromatin & DNA Prior", fontsize=5.2, fontweight="bold", color=INK, ha="center", va="top")
    ax.text(1.28, 7.68, "Nucleosome (1KX5, 1.94 Å)", fontsize=4.5, color=MUTED, ha="center", va="top")

    # 2. Input feature zone (borderless grey)
    _zone(ax, 2.52, 7.72, 2.26, 1.94, ZONE_GREY, r=0.12)
    ax.text(3.65, 9.52, "10-kb Window Inputs", fontsize=5.1, fontweight="bold", color=INK, ha="center", va="center")
    _dashed_capsule(ax, 2.68, 8.86, 1.94, 0.42, ["#A8D1B8", "#A3C2E3", "#F3D393", "#E8A6A1"], horizontal=True)
    ax.text(3.65, 8.70, "DNA Sequence (4 ch, 1 bp)", fontsize=4.4, color=MUTED, ha="center", va="center")
    _dashed_capsule(ax, 2.68, 8.08, 1.94, 0.42, [MOD_GOLD, MOD_PEACH, MOD_SAGE, MOD_MAUVE], horizontal=True)
    ax.text(3.65, 7.91, "Chromatin Marks (100 bp)", fontsize=4.4, color=MUTED, ha="center", va="center")

    # Orthogonal lines from Nucleosome to Input Zone
    _arr(ax, [(2.28, 9.07), (2.66, 9.07)], lw=0.68)
    _arr(ax, [(2.28, 8.29), (2.66, 8.29)], lw=0.68)

    # 3. Macro Module Chain (x = 5.18 .. 13.70, centered at y_mid = 8.68)
    y_mid = 8.66
    bh = 1.54
    by = y_mid - bh / 2.0

    # Input -> Conv Stem
    _arr(ax, [(4.78, 9.07), (4.98, 9.07), (4.98, y_mid), (5.22, y_mid)], lw=0.72)
    _arr(ax, [(4.78, 8.29), (4.98, 8.29), (4.98, y_mid)], head=False, lw=0.72)

    # Module 1: 1-bp Conv Stem
    _mod(ax, 5.24, by, 0.82, bh, MOD_BLUE, label="Conv\nStem\n(1 bp)", fs=5.0, rot=0.0)
    _arr(ax, [(6.06, y_mid), (6.40, y_mid)])

    # Module 2: Multi-Scale ErefConv (slightly stacked border effect)
    _mod(ax, 6.48, by - 0.06, 1.24, bh, "#F4D47A", lw=0.50, z=3.6)
    _mod(ax, 6.42, by, 1.24, bh, MOD_GOLD, label="Multi-Scale\nErefConv\n1→4→20 bp", fs=5.0, z=4.0)
    _arr(ax, [(7.72, y_mid), (8.06, y_mid)])

    # Module 3: 100-bp Pool
    _mod(ax, 8.08, by + 0.14, 0.80, bh - 0.28, MOD_MAUVE, label="100-bp\nPool\n(100 tok)", fs=4.7)
    _arr(ax, [(8.88, y_mid), (9.22, y_mid)])

    # Module 4: 2x Region Transformer (ChromaMethyl overlapped peach cards)
    _mod(ax, 9.38, by - 0.10, 1.38, bh, "#F2C8A8", lw=0.52, z=3.4)
    _mod(ax, 9.31, by - 0.05, 1.38, bh, "#F5D0B3", lw=0.56, z=3.7)
    _mod(ax, 9.24, by, 1.38, bh, MOD_PEACH, label="2× Region\nTransformer\n(4 heads)", fs=5.0, z=4.0)
    _arr(ax, [(10.76, y_mid), (11.12, y_mid)])

    # Module 5: BaseArmV2 U-Net Decoder
    _mod(ax, 11.14, by, 1.24, bh, MOD_SAGE, label="BaseArmV2\nU-Net\nDecoder", fs=5.0)
    _arr(ax, [(12.38, y_mid), (12.70, y_mid)])

    # Module 6: Dual-Scale Prediction Heads
    _mod(ax, 12.72, by + 0.10, 0.96, bh - 0.20, MOD_BLUE, label="Dual-Scale\nHeads\n(1 / 100 bp)", fs=4.8)

    # Clean orthogonal top-rail multi-scale U-Net skip connection (h0, h1, h2 -> BaseArmV2)
    y_skip = 9.74
    _arr(ax, [(5.65, by + bh), (5.65, y_skip), (11.76, y_skip), (11.76, by + bh + 0.02)],
         col="#4E5864", lw=0.62, ls="--")
    ax.plot([7.04, 7.04], [by + bh, y_skip], color="#4E5864", lw=0.62, ls="--", zorder=5.8)
    ax.text(8.70, y_skip + 0.06, "Multi-scale U-Net skips (h0 · h1 · h2)", fontsize=4.5,
            color=MUTED, ha="center", va="bottom")

    # Output mini CpG probability glyph (far right)
    _arr(ax, [(13.68, y_mid), (14.10, y_mid)])
    _draw_mini_prob_glyph(ax, 14.34, 8.10, 1.32, 1.12)
    ax.text(14.98, 7.90, r"Base-res $\hat{\beta}$", fontsize=5.1, fontweight="bold", color=INK, ha="center", va="top")
    ax.text(14.98, 7.68, "39 tracks / tumour", fontsize=4.4, color=MUTED, ha="center", va="top")

    # --- Subtle dashed zoom-in guide trapezoids connecting Row 1A -> Row 1B ---
    for (tx0, tx1, bx0, bx1, fc_z) in [
        (6.42, 7.66, 0.25, 5.18, ZONE_CREAM),
        (9.24, 10.62, 5.42, 10.50, ZONE_PEACH),
        (11.14, 13.68, 10.74, 15.75, ZONE_SAGE),
    ]:
        ax.add_patch(Polygon(
            [(tx0, by - 0.08), (tx1, by - 0.08), (bx1, 7.36), (bx0, 7.36)],
            closed=True, fc=fc_z, alpha=0.55, ec="#C2C8D0", lw=0.45, ls=":", zorder=0.5,
        ))

    # --- Row 1B: Three Borderless Pale-Tinted Zoom-In Cards (y = 5.10 .. 7.36) ---
    zy0, zh = 5.10, 2.26

    # ZOOM 1 (Left — Buttercream): Multi-Scale Chromatin-Sequence Fusion
    _zone(ax, 0.25, zy0, 4.93, zh, ZONE_CREAM, r=0.14)
    ax.text(2.715, zy0 - 0.14, "Multi-Scale Chromatin–Sequence Fusion", fontsize=5.9,
            fontweight="bold", color=INK, ha="center", va="top")

    # Left stacked input capsules inside Zoom 1
    _dashed_capsule(ax, 0.44, 6.46, 0.96, 0.38, ["#A8D1B8", "#A3C2E3", "#F3D393", "#E8A6A1"])
    ax.text(0.92, 6.95, "DNA (4 ch)", fontsize=4.4, color=INK, ha="center", va="center")
    _dashed_capsule(ax, 0.44, 5.56, 0.96, 0.38, [MOD_GOLD, MOD_PEACH, MOD_SAGE, MOD_MAUVE])
    ax.text(0.92, 5.40, "Chromatin\n(4 / 1 ch)", fontsize=4.3, color=MUTED, ha="center", va="top")

    _op_circle(ax, 1.72, 6.20, sym="+", r_y=0.12)
    _arr(ax, [(1.40, 6.65), (1.72, 6.65), (1.72, 6.34)], lw=0.62)
    _arr(ax, [(1.40, 5.75), (1.72, 5.75), (1.72, 6.06)], lw=0.62)

    # 3 stacked multi-scale Conv kernel capsules (exact ChromaMethyl Multi-scale CNN motif!)
    scales_z1 = [
        (6.72, (0.42, 0.58), "1 bp", "h0"),
        (6.02, (0.30, 0.70), "4 bp", "h1"),
        (5.32, (0.14, 0.86), "20 bp", "h2"),
    ]
    for cy_s, hf, slbl, hlbl in scales_z1:
        _arr(ax, [(1.86, 6.20), (2.06, 6.20), (2.06, cy_s + 0.18), (2.22, cy_s + 0.18)], lw=0.60)
        _dashed_capsule(ax, 2.24, cy_s, 1.80, 0.36, [MOD_BLUE, MOD_BLUE, MOD_BLUE, MOD_BLUE, MOD_BLUE],
                        highlight_frac=hf, highlight_col=MOD_MAUVE)
        ax.text(3.14, cy_s + 0.18, slbl, fontsize=4.5, fontweight="bold", color="#4B2846",
                ha="center", va="center", zorder=6)
        _arr(ax, [(4.04, cy_s + 0.18), (4.36, cy_s + 0.18)], lw=0.60)
        _mod(ax, 4.38, cy_s + 0.02, 0.62, 0.32, MOD_GOLD, label=hlbl, fs=4.9, r=0.05)

    # ZOOM 2 (Center — Pale Peach): 2x Region Transformer (100 Tokens)
    _zone(ax, 5.42, zy0, 5.08, zh, ZONE_PEACH, r=0.14)
    ax.text(7.96, zy0 - 0.14, "2-Layer 4-Head Region Transformer (100-bp Tokens)", fontsize=5.6,
            fontweight="bold", color=INK, ha="center", va="top")

    # Left vertical attention stack (exact ChromaMethyl Local/Global Attention block)
    _mod(ax, 5.58, 6.80, 1.96, 0.36, "#FFFFFF", label="100 Tokens (10 kb)", fs=4.6, fw="normal", ls="--", lw=0.58)
    _arr(ax, [(6.56, 6.80), (6.56, 6.60)], lw=0.62)
    _mod(ax, 5.58, 6.22, 1.96, 0.36, MOD_CREAM, label="4-Head Self-Attn (L1)", fs=4.6)
    _arr(ax, [(6.56, 6.22), (6.56, 6.02)], lw=0.62)
    _mod(ax, 5.58, 5.64, 1.96, 0.36, MOD_BLUE, label="4-Head Self-Attn (L2)", fs=4.6)
    _arr(ax, [(6.56, 5.64), (6.56, 5.44)], lw=0.62)
    _mod(ax, 5.58, 5.16, 1.96, 0.26, MOD_PEACH, label="DistanceBias + FFN (×2)", fs=4.35, fw="bold")

    # Right 2 exact 1:1 square attention thumbnails with clean 2-line captions
    _arr(ax, [(7.54, 6.40), (7.86, 6.40)], lw=0.58, ls="--")
    _draw_attn_square(ax, 7.90, 6.22, side_y=0.70, mode="local")
    ax.text(9.04, 6.72, "Local window", fontsize=4.6, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(9.04, 6.44, "~1 kb chromatin\nreceptive field", fontsize=4.15, color=MUTED, ha="left", va="center", linespacing=1.15)

    _arr(ax, [(7.54, 5.82), (7.86, 5.82)], lw=0.58, ls="--")
    _draw_attn_square(ax, 7.90, 5.30, side_y=0.70, mode="global")
    ax.text(9.04, 5.78, "Global cis-context", fontsize=4.6, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(9.04, 5.50, "All 100 tokens\nattend 10 kb", fontsize=4.15, color=MUTED, ha="left", va="center", linespacing=1.15)

    # ZOOM 3 (Right — Pale Sage): BaseArmV2 U-Net Skip Decoder & Dual Supervision
    _zone(ax, 10.74, zy0, 5.01, zh, ZONE_SAGE, r=0.14)
    ax.text(13.245, zy0 - 0.14, "U-Net Skip Decoder & Dual Supervision", fontsize=5.9,
            fontweight="bold", color=INK, ha="center", va="top")

    # Left half: clean vertical upsampling skip cascade (h2 -> h1 -> h0)
    _mod(ax, 10.94, 6.88, 1.54, 0.34, MOD_PEACH, label="h2  (20 bp)", fs=4.7)
    _arr(ax, [(11.71, 6.88), (11.71, 6.72)], lw=0.62)
    _op_circle(ax, 11.71, 6.59, sym="+", r_y=0.105)
    ax.text(11.14, 6.59, "h1", fontsize=4.5, fontweight="bold", color="#7A5A12", ha="right", va="center")
    _arr(ax, [(11.20, 6.59), (11.58, 6.59)], lw=0.58)
    _arr(ax, [(11.71, 6.485), (11.71, 6.32)], lw=0.62)
    _mod(ax, 10.94, 5.98, 1.54, 0.32, MOD_SAGE, label="Up ×5  (4 bp)", fs=4.7)
    _arr(ax, [(11.71, 5.98), (11.71, 5.82)], lw=0.62)
    _op_circle(ax, 11.71, 5.69, sym="+", r_y=0.105)
    ax.text(11.14, 5.69, "h0", fontsize=4.5, fontweight="bold", color="#2B5278", ha="right", va="center")
    _arr(ax, [(11.20, 5.69), (11.58, 5.69)], lw=0.58)
    _arr(ax, [(11.71, 5.585), (11.71, 5.44)], lw=0.62)
    _mod(ax, 10.94, 5.16, 1.54, 0.26, "#FFFFFF", label="Up ×4 → 1 bp", fs=4.4, fw="bold", ls="--", lw=0.52)

    # Right half: Orthogonal supervision branches (pure ChromaMethyl pills, zero ugly bar charts!)
    _arr(ax, [(12.48, 6.14), (12.82, 6.14), (12.82, 6.84), (13.18, 6.84)], lw=0.65)
    _arr(ax, [(12.82, 6.12), (13.48, 6.12)], lw=0.65)
    _arr(ax, [(12.82, 6.14), (12.82, 5.42), (13.48, 5.42)], lw=0.65)

    _op_circle(ax, 13.30, 6.84, sym="x", r_y=0.105)
    ax.text(13.30, 7.10, "CpG mask", fontsize=4.2, color=MUTED, ha="center", va="center")
    _arr(ax, [(13.42, 6.84), (13.62, 6.84)], lw=0.60)
    _mod(ax, 13.64, 6.56, 1.94, 0.56, MOD_BLUE, label="1-bp Masked BCE", sub="Base-res CpG loss", fs=4.9, sub_fs=4.2)

    _mod(ax, 13.50, 5.84, 2.08, 0.56, MOD_GOLD, label="100-bp Regional Aux", sub=r"Pooled regional $\bar{\beta}$", fs=4.9, sub_fs=4.2)
    _mod(ax, 13.50, 5.16, 2.08, 0.52, MOD_MAUVE, label="CpG Density Head", sub="Local density prior", fs=4.9, sub_fs=4.2)

    # =========================================================================
    # TIER 2 (PANELS b & c): UNIFIED TRANSFER & MECHANISTIC READOUTS (HieraFuncPhos)
    # =========================================================================
    ax.text(0.20, 4.46, "b", fontsize=10.5, fontweight="bold", color=INK, va="top", ha="left")
    ax.text(6.60, 4.45, "Unified Normal-to-Cancer Transfer & Deployment", fontsize=8.4,
            fontweight="bold", color=INK, va="top", ha="center")
    ax.text(11.46, 4.46, "c", fontsize=10.5, fontweight="bold", color=INK, va="top", ha="left")

    # Tier 2 top-right Trainable / Frozen status legend
    _status_badge(ax, 12.40, 4.35, "train", r_y=0.095)
    ax.text(12.60, 4.35, "Trainable", fontsize=5.0, color=INK, va="center", ha="left")
    _status_badge(ax, 14.08, 4.35, "frozen", r_y=0.095)
    ax.text(14.28, 4.35, "Frozen", fontsize=5.0, color=INK, va="center", ha="left")

    # --- Left Column: Matched Inputs (borderless neutral grey) ---
    _zone(ax, 0.25, 0.28, 3.30, 3.84, ZONE_GREY, r=0.14)
    ax.text(1.90, 3.92, "Matched Multi-Modal Inputs", fontsize=5.6, fontweight="bold",
            color=INK, ha="center", va="center")

    # 3 clean stacked regime input capsules
    in_specs = [
        (2.86, "(i) Normal Panel (160 ch)", "DNA 4ch + 4 marks × 39", [MOD_BLUE, MOD_GOLD, MOD_PEACH, MOD_SAGE]),
        (1.72, "(ii) Unseen Cell (8 ch)", "DNA 4ch + 4 target marks", [MOD_BLUE, MOD_GOLD, MOD_SAGE, MOD_MAUVE]),
        (0.56, "(iii) Primary Tumour (5 ch)", "DNA 4ch + bulk ATAC 1ch", [MOD_BLUE, MOD_BLUE, MOD_GOLD]),
    ]
    for iy, itit, isub, icols in in_specs:
        ax.text(1.90, iy + 0.62, itit, fontsize=4.9, fontweight="bold", color=INK, ha="center", va="center")
        _dashed_capsule(ax, 0.48, iy + 0.14, 2.84, 0.36, icols, horizontal=True)
        ax.text(1.90, iy - 0.02, isub, fontsize=4.3, color=MUTED, ha="center", va="center")

    # --- Center Upper Zone (Ice-Blue): Normal 39-track + Zero-shot 8ch->1 ---
    _zone(ax, 3.86, 2.26, 7.36, 1.86, ZONE_BLUE, r=0.14)
    ax.text(7.54, 3.94, "Normal Reference Attribution & Zero-Shot Transfer", fontsize=5.6,
            fontweight="bold", color=INK, ha="center", va="center")

    # Orthogonal arrows from Inputs (i) & (ii) into Tapered Encoder-Decoder
    _arr(ax, [(3.55, 3.18), (4.16, 3.18)], lw=0.70)
    _arr(ax, [(3.55, 2.04), (3.72, 2.04), (3.72, 2.74), (4.16, 2.74)], lw=0.70)

    # ChromaMethyl Tapered Backbone (1.54 M)
    _draw_tapered_frame(ax, 4.18, 2.46, 2.52, 1.24, fc="#FFFFFF", z=3)
    _mod(ax, 4.30, 2.58, 0.66, 1.00, MOD_GOLD, label="Conv", fs=4.7, r=0.05)
    _mod(ax, 5.06, 2.66, 0.72, 0.84, MOD_PEACH, label="2× Tx", fs=4.7, r=0.05)
    _mod(ax, 5.88, 2.58, 0.70, 1.00, MOD_SAGE, label="Dec", fs=4.7, r=0.05)
    ax.text(5.44, 2.35, "ChromaMethyl (1.54 M)", fontsize=4.6, fontweight="bold", color=INK, ha="center", va="center")

    # Branches to (i) 39-track Panel and (ii) Zero-shot 8ch->1
    _arr(ax, [(6.70, 3.26), (7.20, 3.26)], lw=0.68)
    _arr(ax, [(6.70, 2.74), (7.20, 2.74)], lw=0.68)

    _mod(ax, 7.22, 3.04, 3.74, 0.66, "#FFFFFF", label="(i) 39-Track Panel Completion",
         sub="Matched M3 vs. M0 · chr8/9 · chr10 · full tiling", fs=5.0, sub_fs=4.2, lw=0.65)
    _status_badge(ax, 10.78, 3.55, "train", r_y=0.078)

    _mod(ax, 7.22, 2.34, 3.74, 0.62, "#FFFFFF", label="(ii) Unseen Cell Transfer (8ch → 1)",
         sub=r"11 held-out tracks · BLUEPRINT quality $Q_{\mathrm{int}}$", fs=5.0, sub_fs=4.2, lw=0.65)
    _status_badge(ax, 10.78, 2.82, "frozen", r_y=0.078)

    # --- Center Lower Zone (Mint-Sage): Pan-Cancer 404-Donor OOF Atlas ---
    _zone(ax, 3.86, 0.28, 7.36, 1.80, ZONE_SAGE, r=0.14)
    ax.text(7.54, 1.90, "Pan-Cancer Primary Tumour Atlas (23 TCGA Cohorts)", fontsize=5.6,
            fontweight="bold", color=INK, ha="center", va="center")

    _arr(ax, [(3.55, 0.90), (4.16, 0.90)], lw=0.70)

    # Matched 5ch Tapered Backbone (1.19 M)
    _draw_tapered_frame(ax, 4.18, 0.48, 2.52, 1.18, fc="#FFFFFF", z=3)
    _mod(ax, 4.30, 0.60, 0.66, 0.94, MOD_GOLD, label="5ch\nConv", fs=4.5, r=0.05)
    _mod(ax, 5.06, 0.68, 0.72, 0.78, MOD_PEACH, label="2× Tx", fs=4.7, r=0.05)
    _mod(ax, 5.88, 0.60, 0.70, 0.94, MOD_SAGE, label="Dec", fs=4.7, r=0.05)
    ax.text(5.44, 0.37, "Pan-Cancer 5ch (1.19 M)", fontsize=4.6, fontweight="bold", color=INK, ha="center", va="center")

    _arr(ax, [(6.70, 1.24), (7.20, 1.24)], lw=0.68)
    _arr(ax, [(6.70, 0.72), (7.20, 0.72)], lw=0.68)

    _mod(ax, 7.22, 1.02, 3.74, 0.64, "#FFFFFF", label="(iii) Strict 5-Fold OOF (404 Donors)",
         sub="339 OOF + 65 ATAC-only · 4ch vs. 5ch · zero leakage", fs=4.95, sub_fs=4.15, lw=0.65)
    _status_badge(ax, 10.78, 1.52, "train", r_y=0.078)

    _mod(ax, 7.22, 0.36, 3.74, 0.58, "#FFFFFF", label="Cross-Context & Platform Transfer",
         sub="6 unseen LOCO · 12 AML WGBS · 3 ENCODE lines", fs=4.95, sub_fs=4.15, lw=0.65)
    _status_badge(ax, 10.78, 0.82, "frozen", r_y=0.078)

    # --- Right Column (Panel c — Buttercream): Mechanistic & Biological Readouts ---
    _zone(ax, 11.56, 0.28, 4.19, 3.84, ZONE_CREAM, r=0.14)
    ax.text(13.655, 3.92, "Mechanistic & Atlas Readouts", fontsize=5.6, fontweight="bold",
            color=INK, ha="center", va="center")

    # Orthogonal connectors from Center Zones -> Right Readout Column
    _arr(ax, [(10.96, 3.36), (11.74, 3.36)], lw=0.70)
    _arr(ax, [(10.96, 2.64), (11.34, 2.64), (11.34, 2.16), (11.74, 2.16)], lw=0.70)
    _arr(ax, [(10.96, 1.34), (11.34, 1.34), (11.34, 2.16)], head=False, lw=0.70)
    _arr(ax, [(10.96, 0.65), (11.34, 0.65), (11.34, 0.98), (11.74, 0.98)], lw=0.70)

    import sys
    is_nm = "--variant" in sys.argv and "nm" in sys.argv
    if is_nm:
        readouts = [
            (2.86, "grammar", "Regulatory Grammar & Parity",
             "72 TF motifs · 1-bp SNP IG\n16-dinuc. atlas (Figs. 2–4, Ext. 3, 9)"),
            (1.68, "manifold", "Latent Geometry & Perturbation",
             "5-stage UMAP (8 TCGA) · ATAC KO\nLayer-2 attn (Ext. 7, 8)"),
            (0.50, "atlas", "Pan-Cancer Atlas & Biology",
             "DMC · TME · 62 paired RNA-seq\nDriver loci & 250 kb cis (Figs. 5, 6)"),
        ]
    else:
        readouts = [
            (2.86, "grammar", "Regulatory Grammar & Parity",
             "72 TF motifs · SNP IG · 16-dinuc.\natlas (Figs. 2–4, 8; Supp. 3, 12)"),
            (1.68, "manifold", "Latent Geometry & Perturbation",
             "4-stage UMAP (8 TCGA) · ATAC KO\nLayer-2 attn (Figs. 6–8; Supp. 10)"),
            (0.50, "atlas", "Pan-Cancer Atlas & Biology",
             "Organ manifold · 62 paired RNA-seq\nDrivers & cis (Figs. 5, 9; Supp. 9, 11)"),
        ]
    for ry, rkind, rtit, rsub in readouts:
        _mod(ax, 11.76, ry, 3.80, 0.96, "#FFFFFF", lw=0.62, r=0.08, z=4)
        _draw_readout_icon(ax, 11.86, ry + 0.21, side_y=0.54, kind=rkind, z=5)
        ax.text(12.78, ry + 0.72, rtit, fontsize=4.75, fontweight="bold", color=INK, ha="left", va="center", zorder=6)
        ax.text(12.78, ry + 0.34, rsub, fontsize=4.05, color=MUTED, ha="left", va="center", linespacing=1.22, zorder=6)

    out_dir = Path(r"e:\antigravity\melody\figures_pub\out")
    stem = "Fig1_Framework_NM" if is_nm else "Fig1_Framework_NCArch"
    out = save_pub_fig(fig, out_dir, stem)
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
