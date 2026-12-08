"""Editorial publication figure style & vector plotting engine for ChromaMethyl
(183 mm double-column Nature Communications / ChromaMethyl visual grammar).

Visual design contract (modeled on ChromaMethyl editorial standard):
- Pure crisp white plot interiors (#FFFFFF), zero decorative background washes,
  zero boxed stat pills, zero horizontal/vertical gridline clutter.
- Hairline mid-charcoal axes (0.48 pt, #4A4E54) on open 2-spine L-frames;
  hairline light-grey 4-sided frames (0.42 pt, #C8CDD3) on bounded 2D plots
  (ROCs, density grids, small-multiple scatters, heatmaps).
- Flat, borderless bars (edgecolor="none") with strong signal-vs-background
  contrast: focal model in crisp steel-blue (#5B83B0) or sage-teal (#64A08B),
  baselines receding in clean light cool grey (#CDD3DA / #9AA4B0).
- Restrained, regular-weight descriptive noun-phrase titles; selective value
  labels in dark charcoal (never bold-colored numbers on every bar).
- Export: Vector PDF (fonttype 42) + editable SVG + 600 DPI PNG.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
from scipy.stats import gaussian_kde

MM_TO_IN = 1.0 / 25.4
DOUBLE_COL_W = 183.0 * MM_TO_IN     # 7.205 in
ONE_HALF_COL_W = 136.0 * MM_TO_IN   # 5.354 in
SINGLE_COL_W = 89.0 * MM_TO_IN      # 3.504 in
MAX_FIG_H = 170.0 * MM_TO_IN        # 6.693 in

# ChromaMethyl-aligned editorial desaturated botanical/mineral palette
PAL: Dict[str, str] = {
    "blue": "#4E75BA",          # Exact ChromaMethyl Fig. 3 hero steel-blue anchor
    "blue_dark": "#2D5291",
    "blue_light": "#E7EFF9",
    "teal": "#37B19F",          # Exact ChromaMethyl Fig. 3 crisp jade-teal accent
    "teal_dark": "#257D70",
    "teal_light": "#E6F5F2",
    "sky": "#719ED0",           # ChromaMethyl steel-blue mid-ramp
    "sky_dark": "#3E6B9E",
    "sky_light": "#EAF2FA",
    "coral": "#C95A52",         # Focal contrast / positive crimson-terracotta
    "coral_dark": "#9E3B34",
    "coral_light": "#F9EBE9",
    "amber": "#DD9839",         # Warm golden ochre (ChromaMethyl exact #DD9839)
    "amber_dark": "#A86C1C",
    "amber_light": "#FAF2E4",
    "purple": "#8459A5",        # Exact ChromaMethyl Fig. 3 dusty violet
    "purple_dark": "#5E3B7A",
    "purple_light": "#F2ECF7",
    "rose": "#C6588E",          # Exact ChromaMethyl Fig. 3 magenta-rose radar line
    "slate": "#9AA4B0",         # Receding cool neutral baseline (M0 / 4ch DNA-only)
    "slate_dark": "#5F6B78",
    "slate_light": "#EEF0F4",
    "grey": "#CDD3DA",          # ChromaMethyl exact #CDD3DA pale neutral baseline
    "grey_light": "#F5F6F8",
    "ivory": "#F7F5EF",         # ChromaMethyl Fig 1 borderless warm-ivory zone backdrop
    "ink": "#222222",           # ChromaMethyl crisp charcoal ink
    "muted": "#5A626A",         # Secondary neutral label text
    "border": "#CFD5DC",        # Hairline frame grey
    "spine": "#4A4E54",         # Hairline axis spine charcoal
    "white": "#FFFFFF",
}

# Exact ChromaMethyl Fig. 3 monochromatic light-to-deep steel-blue progression (bars)
HIERA_BLUE_SEQ: List[str] = ["#C5D9EC", "#9BBCE0", "#719ED0", "#4E75BA"]
# Exact ChromaMethyl Fig. 3 categorical radar outline colors (baselines -> hero last!)
HIERA_RADAR_BASE_COLS: List[str] = ["#37B19F", "#C6588E", "#DD9839", "#8459A5"]
HIERA_RADAR_HERO_COL: str = "#4E75BA"
HIERA_RADAR_MARKERS: List[str] = ["o", "s", "^", "D", "v"]

# Clean airy ChromaMethyl-style colormaps (zero murky near-black washes)
CMAP_BIOPHYS_DIV = LinearSegmentedColormap.from_list(
    "ChromaMethyl_div",
    ["#2E5984", "#6892BC", "#C2D5E8", "#F7F7F7", "#EBBAB2", "#D1685C", "#A83B33"],
    N=256,
)
CMAP_BIOPHYS_SEQ = LinearSegmentedColormap.from_list(
    "ChromaMethyl_seq_blue",
    ["#F8FAFC", "#D9E7F3", "#92B6D6", "#5482B2", "#2C5682"],
    N=256,
)
CMAP_BIOPHYS_TEAL = LinearSegmentedColormap.from_list(
    "ChromaMethyl_seq_teal",
    ["#F7FAF9", "#D3EAE2", "#88BFA9", "#4D8E78", "#2A5E4D"],
    N=256,
)
CMAP_BIOPHYS_WARM = LinearSegmentedColormap.from_list(
    "ChromaMethyl_warm",
    ["#FAF8F5", "#F1D4C8", "#DC8D7D", "#C25348"],
    N=256,
)

# Lineage colours (ChromaMethyl 5-hue harmonized)
LINEAGE_PAL: Dict[str, str] = {
    "Blood / Immune": "#C95A52",
    "Epithelial": "#64A08B",
    "Endothelial": "#5B83B0",
    "Mesenchymal / Muscle": "#DD9839",
    "Neural / Endocrine": "#9683B0",
}

# 6-cancer cohort palette (ChromaMethyl harmonized)
COHORT6_PAL: Dict[str, str] = {
    "BRCA": "#C95A52",
    "COAD": "#DD9839",
    "KIRP": "#64A08B",
    "LUAD": "#5B83B0",
    "PRAD": "#5C8FAB",
    "STAD": "#9683B0",
}


def apply_pub_style() -> None:
    """Apply clean ChromaMethyl / Nature Communications vector styling."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 5.9,
        "axes.titlesize": 6.4,
        "axes.titleweight": "normal",
        "axes.titlepad": 4.5,
        "axes.labelsize": 5.9,
        "axes.labelpad": 2.4,
        "axes.linewidth": 0.48,
        "axes.edgecolor": PAL["spine"],
        "axes.labelcolor": PAL["ink"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.labelsize": 5.3,
        "ytick.labelsize": 5.3,
        "xtick.major.width": 0.45,
        "ytick.major.width": 0.45,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": PAL["spine"],
        "ytick.color": PAL["spine"],
        "legend.frameon": False,
        "legend.fontsize": 5.1,
        "legend.handlelength": 1.15,
        "legend.handletextpad": 0.38,
        "legend.labelspacing": 0.30,
        "legend.borderpad": 0.15,
        "figure.dpi": 300,
        "figure.facecolor": PAL["white"],
        "axes.facecolor": PAL["white"],
        "savefig.facecolor": PAL["white"],
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "lines.linewidth": 0.95,
        "lines.markersize": 3.0,
        "patch.linewidth": 0.0,
    })


def style_box_frame(ax: plt.Axes, color: str = "#C8CDD3", lw: float = 0.45) -> None:
    """Apply ChromaMethyl hairline 4-sided light-grey frame for bounded 2D plots (ROCs, UMAPs, densities)."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(color)
        sp.set_linewidth(lw)
    ax.tick_params(color="#888F98", width=0.40, length=1.8)


def add_heatmap_cell_grid(ax: plt.Axes, nrows: int, ncols: int, lw: float = 0.45, color: str = "#FFFFFF") -> None:
    """Add crisp hairline white cell borders between heatmap cells (ChromaMethyl Fig 5D / 6E style)."""
    ax.set_xticks(np.arange(-0.5, ncols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nrows, 1), minor=True)
    ax.grid(which="minor", color=color, linestyle="-", linewidth=lw)
    ax.tick_params(which="minor", bottom=False, left=False)
    style_box_frame(ax, color="#D4D9DF", lw=0.40)


def add_panel_label(
    ax: plt.Axes,
    letter: str,
    dx: float = -0.10,
    dy: float = 1.05,
    fontsize: float = 8.2,
) -> None:
    """Place clean upright panel label outside top-left of axis."""
    ax.text(
        dx, dy, letter,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        color=PAL["ink"],
        va="bottom",
        ha="left",
    )


def place_aligned_panel_labels(
    fig: plt.Figure,
    items: Sequence[Tuple[plt.Axes, str]],
    x_pad: float = 0.038,
    y_pad: float = 0.012,
    fontsize: float = 8.0,
    row_tol: float = 0.045,
) -> None:
    """Place figure-space lowercase bold panel labels with exact row alignment."""
    fig.canvas.draw()
    bboxes = [(ax, letter, ax.get_position()) for ax, letter in items]
    tops: List[float] = []
    for _, _, bb in bboxes:
        matched = False
        for idx, t in enumerate(tops):
            if abs(bb.y1 - t) < row_tol:
                tops[idx] = max(t, bb.y1)
                matched = True
                break
        if not matched:
            tops.append(bb.y1)

    for ax, letter, bb in bboxes:
        row_y = min(tops, key=lambda t: abs(t - bb.y1))
        x_pos = max(0.004, bb.x0 - x_pad)
        y_pos = min(0.992, row_y + y_pad)
        fig.text(
            x_pos, y_pos, letter,
            fontsize=fontsize,
            fontweight="bold",
            color=PAL["ink"],
            ha="left",
            va="bottom",
        )


def draw_stat_bracket(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y: float,
    h: float,
    label: str,
    color: str = "#4A4E54",
    fontsize: float = 4.9,
) -> None:
    """Draw a delicate hairline significance bracket between x1 and x2."""
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=color, lw=0.48, clip_on=False)
    ax.text(
        0.5 * (x1 + x2), y + h + h * 0.22, label,
        ha="center", va="bottom", fontsize=fontsize, color=PAL["ink"], fontweight="normal",
    )


def draw_raincloud(
    ax: plt.Axes,
    groups: Sequence[np.ndarray],
    positions: Sequence[float],
    colors: Sequence[str],
    width: float = 0.32,
    rng_seed: int = 42,
    point_size: float = 7.0,
    show_paired_lines: bool = False,
) -> None:
    """Draw clean light-weight ChromaMethyl-style half-KDE + hairline IQR bar + fine jitter dots."""
    rng = np.random.default_rng(rng_seed)
    jitter_xs: List[np.ndarray] = []

    for vals, pos, col in zip(groups, positions, colors):
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) < 3:
            jitter_xs.append(np.full(len(arr), pos))
            continue

        # Subtle right-side half-violin KDE
        kde = gaussian_kde(arr, bw_method="scott")
        ymin, ymax = np.percentile(arr, [0.5, 99.5])
        pad = 0.08 * max(ymax - ymin, 1e-4)
        ys = np.linspace(ymin - pad, ymax + pad, 120)
        dens = kde(ys)
        dens = dens / max(dens.max(), 1e-9) * (width * 0.80)
        ax.fill_betweenx(ys, pos + 0.05, pos + 0.05 + dens, facecolor=col, alpha=0.22, edgecolor="none", zorder=2)
        ax.plot(pos + 0.05 + dens, ys, color=col, lw=0.55, alpha=0.80, zorder=3)

        # Delicate central whisker + IQR bar + crisp median tick (ChromaMethyl Fig 5F discipline)
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        iqr = q3 - q1
        w_lo = np.min(arr[arr >= q1 - 1.5 * iqr])
        w_hi = np.max(arr[arr <= q3 + 1.5 * iqr])
        bw = width * 0.20
        ax.plot([pos, pos], [w_lo, w_hi], color=PAL["spine"], lw=0.52, zorder=4)
        ax.add_patch(FancyBboxPatch(
            (pos - bw * 0.5, q1), bw, max(q3 - q1, 1e-5),
            boxstyle="round,pad=0.0,rounding_size=0.001",
            facecolor=PAL["white"], edgecolor=PAL["spine"], lw=0.52, zorder=5,
        ))
        ax.plot([pos - bw * 0.52, pos + bw * 0.52], [med, med], color=col, lw=1.15, zorder=6)

        # Fine jittered dots on left
        jx = pos - width * 0.34 + rng.uniform(-width * 0.14, width * 0.14, size=len(arr))
        jitter_xs.append(jx)
        ax.scatter(jx, arr, s=point_size, color=col, alpha=0.60, edgecolors="none", zorder=4)

    if show_paired_lines and len(groups) >= 2:
        n0 = min(len(g) for g in groups)
        for i in range(n0):
            ax.plot(
                [jitter_xs[0][i], jitter_xs[1][i]],
                [groups[0][i], groups[1][i]],
                color=PAL["border"], lw=0.30, alpha=0.50, zorder=1,
            )


def draw_venn3(
    ax: plt.Axes,
    counts: Tuple[int, int, int, int, int, int, int],
    labels: Tuple[str, str, str],
    colors: Tuple[str, str, str],
    title: str = "",
) -> None:
    """Draw a clean vector 3-set Venn diagram (A, B, C, AB, AC, BC, ABC)."""
    n_a, n_b, n_c, n_ab, n_ac, n_bc, n_abc = counts
    ax.axis("off")
    ax.set_aspect("equal")
    ax.set_xlim(-1.58, 1.58)
    ax.set_ylim(-1.38, 1.48)

    r = 0.78
    centers = [(-0.42, 0.24), (0.42, 0.24), (0.0, -0.42)]
    for (cx, cy), col in zip(centers, colors):
        ax.add_patch(Circle((cx, cy), r, facecolor=col, alpha=0.22, edgecolor="none", zorder=2))
        ax.add_patch(Circle((cx, cy), r, facecolor="none", edgecolor=col, lw=0.85, zorder=3))

    txt_kw = dict(ha="center", va="center", color=PAL["ink"], zorder=5)
    ax.text(-0.74, 0.44, str(n_a), fontsize=5.8, fontweight="bold", **txt_kw)
    ax.text(0.74, 0.44, str(n_b), fontsize=5.8, fontweight="bold", **txt_kw)
    ax.text(0.0, -0.82, str(n_c), fontsize=5.8, fontweight="bold", **txt_kw)
    ax.text(0.0, 0.44, str(n_ab), fontsize=5.4, **txt_kw)
    ax.text(-0.36, -0.22, str(n_ac), fontsize=5.4, **txt_kw)
    ax.text(0.36, -0.22, str(n_bc), fontsize=5.4, **txt_kw)
    ax.text(0.0, 0.04, str(n_abc), fontsize=6.4, fontweight="bold", color=PAL["coral"], ha="center", va="center", zorder=6)

    ax.text(-0.98, 1.12, labels[0], ha="center", va="bottom", fontsize=5.3, color=colors[0])
    ax.text(0.98, 1.12, labels[1], ha="center", va="bottom", fontsize=5.3, color=colors[1])
    ax.text(0.0, -1.28, labels[2], ha="center", va="top", fontsize=5.3, color=colors[2])

    if title:
        ax.set_title(title, loc="left", pad=4)


def _vectorize_figure_for_pdf(fig: plt.Figure) -> None:
    """Convert non-photographic data heatmaps (imshow) and colorbar QuadMeshes into pure vectors.

    Preserves photographic PyMOL 3D crystal PNGs (tagged `_is_photographic_3d`) and intentional
    high-density scatter clouds (PathCollections such as 60k-pt UMAPs) while ensuring every
    data matrix cell, gradient bar, and colorbar exports as individually editable vector paths
    in Adobe Illustrator / Inkscape / Acrobat.
    """
    from matplotlib.collections import QuadMesh

    for ax in list(fig.axes):
        for coll in ax.collections:
            if isinstance(coll, QuadMesh):
                coll.set_rasterized(False)
                ec = coll.get_edgecolor()
                if ec is None or len(ec) == 0:
                    coll.set_edgecolor("face")
                    coll.set_linewidth(0.08)
        for im in list(ax.images):
            if getattr(im, "_is_photographic_3d", False):
                continue
            arr = np.ma.array(im.get_array())
            if arr.ndim < 2 or arr.shape[0] > 120 or arr.shape[1] > 120:
                continue
            nr, nc = arr.shape[0], arr.shape[1]
            x0, x1, y_bot, y_top = im.get_extent()
            x_edges = np.linspace(x0, x1, nc + 1)
            if im.origin == "upper":
                y_edges = np.linspace(y_top, y_bot, nr + 1)
            else:
                y_edges = np.linspace(y_bot, y_top, nr + 1)
            xlim, ylim = ax.get_xlim(), ax.get_ylim()
            kw = dict(
                shading="flat",
                edgecolors="face",
                linewidth=0.06,
                alpha=im.get_alpha(),
                zorder=im.get_zorder(),
                rasterized=False,
            )
            if arr.ndim == 2:
                kw["cmap"] = im.cmap
                kw["norm"] = im.norm
            ax.pcolormesh(x_edges, y_edges, arr, **kw)
            im.remove()
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)


def save_pub_fig(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 600) -> Dict[str, Path]:
    """Export editable vector PDF, editable SVG, and 600 DPI PNG with strict anti-clipping margins."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _vectorize_figure_for_pdf(fig)
    paths = {
        "pdf": out_dir / f"{stem}.pdf",
        "svg": out_dir / f"{stem}.svg",
        "png": out_dir / f"{stem}.png",
    }
    kw = dict(bbox_inches="tight", pad_inches=0.15)
    fig.savefig(paths["pdf"], format="pdf", **kw)
    fig.savefig(paths["svg"], format="svg", **kw)
    fig.savefig(paths["png"], format="png", dpi=dpi, **kw)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# Vector Bezier Sankey / Alluvial Diagram Engine (Zero-Crossing Ordered)
# ---------------------------------------------------------------------------
@dataclass
class SankeyNode:
    id: str
    label: str
    col: int
    color: str
    sublabel: str = ""
    label_side: str = "auto"


@dataclass
class SankeyFlow:
    src: str
    dst: str
    value: float
    color: Optional[str] = None
    alpha: float = 0.36


def draw_sankey(
    ax: plt.Axes,
    nodes: Sequence[SankeyNode],
    flows: Sequence[SankeyFlow],
    col_x: Sequence[float],
    col_titles: Optional[Sequence[str]] = None,
    node_width: float = 0.022,
    pad_frac: float = 0.036,
    y_min: float = 0.06,
    y_max: float = 0.87,
    label_fontsize: float = 5.4,
    sublabel_fontsize: float = 4.9,
    title_fontsize: float = 5.9,
    min_node_h: float = 0.012,
    min_right_gap: float = 0.068,
) -> Dict[str, Tuple[float, float, float]]:
    """Draw a clean ChromaMethyl-style multi-column Alluvial / Sankey diagram."""
    ax.axis("off")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.0, 1.0)

    node_map = {n.id: n for n in nodes}
    in_sum: Dict[str, float] = {n.id: 0.0 for n in nodes}
    out_sum: Dict[str, float] = {n.id: 0.0 for n in nodes}
    for f in flows:
        out_sum[f.src] += f.value
        in_sum[f.dst] += f.value
    node_val = {nid: max(in_sum[nid], out_sum[nid]) for nid in node_map}

    n_cols = len(col_x)
    cols: List[List[SankeyNode]] = [[] for _ in range(n_cols)]
    for n in nodes:
        cols[n.col].append(n)

    avail_h = y_max - y_min
    scales = []
    for c_nodes in cols:
        if not c_nodes:
            continue
        tot_v = sum(node_val[n.id] for n in c_nodes)
        gap_total = pad_frac * avail_h * max(len(c_nodes) - 1, 0)
        scales.append((avail_h - gap_total) / max(tot_v, 1e-9))
    scale = min(scales)

    boxes: Dict[str, Tuple[float, float, float]] = {}
    for ci, c_nodes in enumerate(cols):
        gap = pad_frac * avail_h
        heights = [max(node_val[n.id] * scale, min_node_h) for n in c_nodes]
        tot_h = sum(heights) + gap * max(len(c_nodes) - 1, 0)
        if tot_h > avail_h and len(c_nodes) > 1:
            gap = max(0.008, (avail_h - sum(heights)) / (len(c_nodes) - 1))
            tot_h = sum(heights) + gap * (len(c_nodes) - 1)
        cur_top = y_max - (avail_h - tot_h) * 0.5
        xl = col_x[ci] - node_width * 0.5
        for n, h in zip(c_nodes, heights):
            y0 = cur_top - h
            boxes[n.id] = (xl, y0, cur_top)
            cur_top = y0 - gap

    if col_titles:
        for ci, title in enumerate(col_titles):
            ax.text(
                col_x[ci], y_max + 0.038, title,
                ha="center", va="bottom",
                fontsize=title_fontsize, fontweight="normal", color=PAL["muted"],
                linespacing=1.15,
            )

    out_cursor = {nid: boxes[nid][2] for nid in node_map}
    in_cursor = {nid: boxes[nid][2] for nid in node_map}
    eff_out_scale = {nid: (boxes[nid][2] - boxes[nid][1]) / max(out_sum[nid], 1e-9) for nid in node_map}
    eff_in_scale = {nid: (boxes[nid][2] - boxes[nid][1]) / max(in_sum[nid], 1e-9) for nid in node_map}

    ordered_flows = sorted(flows, key=lambda f: (-boxes[f.src][2], -boxes[f.dst][2]))

    for f in ordered_flows:
        hs = f.value * eff_out_scale[f.src]
        hd = f.value * eff_in_scale[f.dst]
        xl_s, _, _ = boxes[f.src]
        xl_d, _, _ = boxes[f.dst]
        x0 = xl_s + node_width
        x1 = xl_d
        xm = 0.5 * (x0 + x1)

        sy1 = out_cursor[f.src]
        sy0 = sy1 - hs
        out_cursor[f.src] = sy0

        dy1 = in_cursor[f.dst]
        dy0 = dy1 - hd
        in_cursor[f.dst] = dy0

        verts = [
            (x0, sy1),
            (xm, sy1), (xm, dy1), (x1, dy1),
            (x1, dy0),
            (xm, dy0), (xm, sy0), (x0, sy0),
            (x0, sy1),
        ]
        codes = [
            MplPath.MOVETO,
            MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
            MplPath.LINETO,
            MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
            MplPath.CLOSEPOLY,
        ]
        fc = f.color if f.color else node_map[f.src].color
        ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=fc, edgecolor="none", alpha=f.alpha, zorder=2))

    centers: Dict[str, Tuple[float, float, float]] = {}
    right_labels: List[Tuple[SankeyNode, float, float, str]] = []
    for n in nodes:
        xl, y0, y1 = boxes[n.id]
        h = y1 - y0
        xc = xl + node_width * 0.5
        centers[n.id] = (xc, y0, y1)
        ax.add_patch(FancyBboxPatch(
            (xl, y0), node_width, h,
            boxstyle="round,pad=0.0,rounding_size=0.002",
            facecolor=n.color, edgecolor="none", zorder=4,
        ))

        side = n.label_side if n.label_side != "auto" else "right"
        ym = 0.5 * (y0 + y1)
        text_full = n.label if not n.sublabel else f"{n.label}\n{n.sublabel}"
        if side == "right":
            right_labels.append((n, xl + node_width, ym, text_full))
        elif side == "left":
            ax.text(
                xl - 0.012, ym, text_full,
                ha="right", va="center",
                fontsize=label_fontsize, color=PAL["ink"],
                linespacing=1.14, zorder=5,
            )
        elif side == "inside":
            ax.text(
                xc, ym, text_full,
                ha="center", va="center",
                fontsize=sublabel_fontsize, fontweight="bold",
                color=PAL["white"], linespacing=1.12, zorder=5,
            )

    if right_labels:
        right_labels.sort(key=lambda item: item[2], reverse=True)
        ys_adj = [item[2] for item in right_labels]
        for i in range(1, len(ys_adj)):
            if ys_adj[i - 1] - ys_adj[i] < min_right_gap:
                ys_adj[i] = ys_adj[i - 1] - min_right_gap
        if ys_adj[-1] < 0.03:
            shift = 0.03 - ys_adj[-1]
            ys_adj = [y + shift for y in ys_adj]
            for i in range(len(ys_adj) - 2, -1, -1):
                if ys_adj[i] - ys_adj[i + 1] < min_right_gap:
                    ys_adj[i] = ys_adj[i + 1] + min_right_gap
        for (n, xr, y_orig, text_full), y_new in zip(right_labels, ys_adj):
            if abs(y_new - y_orig) > 0.006:
                ax.plot([xr + 0.004, xr + 0.018], [y_orig, y_new], color=PAL["muted"], lw=0.40, alpha=0.70, zorder=4)
                tx = xr + 0.022
            else:
                tx = xr + 0.012
            ax.text(
                tx, y_new, text_full,
                ha="left", va="center",
                fontsize=label_fontsize, color=PAL["ink"],
                linespacing=1.14, zorder=5,
            )

    return centers


# ---------------------------------------------------------------------------
# ChromaMethyl Fig. 3 Exact Visual Grammar: Macro Steel-Blue Bars + 8-Axis Radars
# + Real PyMOL 3D Molecular Render Compositing
# ---------------------------------------------------------------------------
def get_ChromaMethyl_radar_palette(n_arms: int) -> Tuple[List[str], List[str]]:
    """Return (colors, markers) matching ChromaMethyl Fig. 3: baselines in jade/rose/ochre/violet, hero last in #4E75BA."""
    n_base = max(n_arms - 1, 0)
    cols = HIERA_RADAR_BASE_COLS[:n_base] + [HIERA_RADAR_HERO_COL]
    mkrs = HIERA_RADAR_MARKERS[:n_base] + ["D"]
    return cols, mkrs


def draw_ChromaMethyl_macro_bars(
    ax: plt.Axes,
    arms: Sequence[str],
    macro_dict: Dict[str, Dict[str, float]],
    metrics: Sequence[str] = ("AUROC", "AUPRC", "BACC", "Spearman", "1-MAE"),
    short_arm_labels: Optional[Sequence[str]] = None,
    title: str = "Macro performance",
    ylabel: str = "Macro-average score",
    ylim: Tuple[float, float] = (0.0, 1.08),
) -> None:
    """Draw exact ChromaMethyl Fig. 3 left-column grouped bar chart:
    - Monochromatic light-to-deep steel-blue progression (hero rightmost in #4E75BA)
    - Borderless bars, 4-decimal numeric value label ONLY above the rightmost hero bar
    - Compact single-row frameless legend at top.
    """
    n_arms = len(arms)
    n_met = len(metrics)
    blue_ramp = HIERA_BLUE_SEQ[-n_arms:] if n_arms <= len(HIERA_BLUE_SEQ) else HIERA_BLUE_SEQ
    lbls = list(short_arm_labels) if short_arm_labels else list(arms)

    xs = np.arange(n_met, dtype=float)
    group_w = 0.76
    bw = group_w / max(n_arms, 1)

    for k, (arm, albl, col) in enumerate(zip(arms, lbls, blue_ramp)):
        vals = [float(macro_dict[arm][m]) for m in metrics]
        offsets = xs - group_w / 2 + (k + 0.5) * bw
        ax.bar(offsets, vals, width=bw * 0.90, color=col, edgecolor="none", label=albl, zorder=3)
        if k == n_arms - 1:
            for ox, v in zip(offsets, vals):
                ax.text(
                    ox, v + 0.016, f"{v:.4f}",
                    ha="center", va="bottom", fontsize=3.7, color=PAL["ink"], fontweight="bold",
                )

    ax.set_xticks(xs)
    ax.set_xticklabels(metrics, fontsize=4.6)
    ax.set_ylim(ylim[0], ylim[1])
    if ylim[0] >= 0.45:
        ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    elif ylim[0] >= 0.30:
        ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    else:
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="y", labelsize=4.4)
    ax.set_ylabel(ylabel, fontsize=4.8, labelpad=2.0)
    ax.set_title(title, fontsize=5.8, pad=11, loc="center")
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.00),
        ncol=n_arms, fontsize=3.75, frameon=False,
        handlelength=0.95, handletextpad=0.25, columnspacing=0.45,
    )


def draw_ChromaMethyl_radar(
    ax: plt.Axes,
    arms: Sequence[str],
    arm_metrics: Dict[str, Dict[str, float]],
    metrics8: Sequence[str] = ("AUROC", "AUPRC", "ACC", "BACC", "F1", "1-MAE", "Pearson", "Spearman"),
    title: str = "",
    title_pad: float = 9.0,
    spoke_fontsize: float = 4.0,
    ring_fontsize: float = 3.5,
    rmin: float = 0.0,
    rmax: float = 1.0,
    rticks: Optional[Sequence[float]] = None,
) -> None:
    """Draw circular 8-axis polar radar plot with configurable radial zoom (e.g., 0.50–1.00)."""
    n_sp = len(metrics8)
    angles = np.linspace(0.0, 2.0 * np.pi, n_sp, endpoint=False)
    ang_closed = np.concatenate([angles, [angles[0]]])
    cols, mkrs = get_ChromaMethyl_radar_palette(len(arms))

    ax.set_theta_offset(np.pi / 2.0)
    ax.set_theta_direction(-1)
    ax.set_facecolor(PAL["white"])

    # Clean concentric rings & spokes scaled to [rmin, rmax]
    ax.set_ylim(rmin, rmax)
    if rticks is None:
        if abs(rmin - 0.50) < 1e-6 and abs(rmax - 1.00) < 1e-6:
            rticks = [0.60, 0.70, 0.80, 0.90, 1.00]
        elif rmin > 0.0:
            rticks = list(np.round(np.linspace(rmin + (rmax - rmin) * 0.25, rmax, 4), 2))
        else:
            rticks = [0.25, 0.50, 0.75, 1.00]
    ax.set_yticks(rticks)
    ax.set_yticklabels(
        [f"{t:.1f}" if abs(t - 1.0) < 1e-6 else f".{int(round(t * 100)):02d}" for t in rticks],
        fontsize=ring_fontsize, color="#6C747E",
    )
    ax.set_rlabel_position(337.5)
    if rmin > 0.0:
        ax.text(
            np.deg2rad(337.5), rmin + (rmax - rmin) * 0.03,
            f".{int(round(rmin * 100)):02d}",
            fontsize=ring_fontsize * 0.92, color="#8C949E", ha="center", va="center", zorder=6,
        )
    ax.set_xticks(angles)
    ax.set_xticklabels([])
    ax.grid(color="#CDD4DC", linewidth=0.38, linestyle="-")
    ax.spines["polar"].set_color("#4A4E54")
    ax.spines["polar"].set_linewidth(0.55)

    # Explicit angle-aware spoke labels scaled proportionally outside rmax
    r_span = rmax - rmin
    r_lbl_map = [
        (rmax + 0.075 * r_span, "center", "bottom"),  # 0 deg (top)
        (rmax + 0.095 * r_span, "left",   "bottom"),  # 45 deg
        (rmax + 0.085 * r_span, "left",   "center"),  # 90 deg (right)
        (rmax + 0.095 * r_span, "left",   "top"),     # 135 deg
        (rmax + 0.075 * r_span, "center", "top"),     # 180 deg (bottom)
        (rmax + 0.095 * r_span, "right",  "top"),     # 225 deg
        (rmax + 0.085 * r_span, "right",  "center"),  # 270 deg (left)
        (rmax + 0.095 * r_span, "right",  "bottom"),  # 315 deg
    ]
    for idx_sp, (ang, mlbl) in enumerate(zip(angles, metrics8)):
        r_pos, ha_s, va_s = r_lbl_map[idx_sp % len(r_lbl_map)]
        ax.text(
            ang, r_pos, mlbl,
            fontsize=spoke_fontsize, color=PAL["ink"],
            ha=ha_s, va=va_s, clip_on=False,
        )

    for k, (arm, col, mkr) in enumerate(zip(arms, cols, mkrs)):
        vals = np.array([float(arm_metrics[arm][m]) for m in metrics8], dtype=float)
        vals_closed = np.concatenate([vals, [vals[0]]])
        is_hero = (k == len(arms) - 1)
        ax.plot(
            ang_closed, vals_closed,
            color=col, lw=1.15 if is_hero else 0.72,
            marker=mkr, markersize=1.85 if is_hero else 1.35,
            markeredgewidth=0.0, zorder=5 if is_hero else 3 + k * 0.1,
        )
        if is_hero:
            ax.fill(ang_closed, vals_closed, facecolor=col, alpha=0.14, edgecolor="none", zorder=4)

    if title:
        ax.set_title(title, fontsize=5.2, pad=title_pad, color=PAL["ink"])


def add_pdb_render(
    ax: plt.Axes,
    png_path: Path | str,
    title: str = "",
    subtitle: str = "",
    pdb_badge: str = "",
    pad_frac: float = 0.05,
    target_aspect: Optional[float] = 1.48,
    bg_color: str = "#FFFFFF",
    border_color: str = "#E2E6EC",
) -> None:
    """Composite a transparent 300 DPI PyMOL ray-traced PNG cleanly into an axis:
    - Auto-crops transparent margins
    - When target_aspect is set (default 1.48 for uniform multi-panel rows), pads onto a
      uniform transparent canvas with dedicated top headroom so adjacent 3D cards align
      pixel-identically and the top-right PDB badge never touches the molecule.
    """
    img = plt.imread(str(png_path))
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        ys_nz, xs_nz = np.where(alpha > 0.03)
        if len(ys_nz) > 0 and len(xs_nz) > 0:
            h_i, w_i = img.shape[:2]
            y0, y1 = int(ys_nz.min()), int(ys_nz.max()) + 1
            x0, x1 = int(xs_nz.min()), int(xs_nz.max()) + 1
            img = img[y0:y1, x0:x1]

            ch, cw = img.shape[:2]
            # Reserve extra top headroom when pdb_badge is displayed so badge never touches helices
            top_pad = int(round(ch * (0.16 if pdb_badge else pad_frac)))
            bot_pad = int(round(ch * (pad_frac + 0.02)))
            side_pad = int(round(cw * (pad_frac + 0.04)))
            nh = ch + top_pad + bot_pad
            nw = cw + 2 * side_pad
            if target_aspect is not None and target_aspect > 0:
                if nw / nh < target_aspect:
                    nw = int(round(nh * target_aspect))
                else:
                    nh = int(round(nw / target_aspect))
            canvas = np.zeros((nh, nw, 4), dtype=img.dtype)
            oy = top_pad + max(0, (nh - top_pad - bot_pad - ch) // 2)
            ox = max(0, (nw - cw) // 2)
            canvas[oy : oy + ch, ox : ox + cw] = img
            img = canvas

    ax.set_facecolor(bg_color)
    im_3d = ax.imshow(img, interpolation="lanczos")
    im_3d._is_photographic_3d = True
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(bool(border_color))
        if border_color:
            sp.set_color(border_color)
            sp.set_linewidth(0.42)
    if title:
        ax.set_title(title, loc="left", fontsize=5.3, pad=3.8, color=PAL["ink"])
    if pdb_badge:
        ax.text(
            0.97, 0.965, pdb_badge, transform=ax.transAxes,
            ha="right", va="top", fontsize=4.05, color=PAL["blue_dark"],
            fontweight="bold",
            bbox=dict(fc=bg_color, ec="none", alpha=0.88, pad=0.6),
        )
    if subtitle:
        ax.set_xlabel(subtitle, fontsize=4.2, color=PAL["muted"], labelpad=2.8)
