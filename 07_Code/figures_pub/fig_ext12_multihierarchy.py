"""Extended Data Figure 12 — 1-to-1 Mirror of Melody's Rich Multi-Hierarchy 10-Panel Benchmark (A-J)
with ZERO chunky bar walls (Panel F uses connected dot-lines; Panel G uses paired lollipop dot-strips;
Panel C uses delicate mirrored butterfly needles):

  A-B: 5 held-out splits/regimes x 39 human cell types pastel sina-swarms for AUC (A) & Spearman (B)
  C:   Mirrored 23-TCGA-cancer butterfly hairline needles (Spearman left <-> MAE right, 5ch vs 4ch)
  D-E: Multi-model smooth ROC curves with inline AUC bars (D) & PR curves with inline AP bars (E)
  F:   11-bin methylation-state MSE multi-model dot-line profile (0.0 .. 1.0)
  G:   8 representative cell types across chr8/9 (top) & chr10 (bottom) paired lollipop dot-strips
  H:   5 chromatin-mark ablation tiers pastel violins + 39-track dots (MAE)
  I:   5 reference panel-size tiers pastel blue-green diamond-sina violins (MAE)
  J:   4x4 annotated pastel diverging MAE matrix (4 chromatin states x 4 models) + right colorbar
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle_pub import PAL, apply_pub_style, save_pub_fig  # noqa: E402

# Exact Melody 5-model pastel palette (from media_1795682038579_4387222e.jpg)
MOD_COLS = {
    "ChromaMethyl (M3)": "#8FC2E1",  # sky blue (top performer)
    "Melody (40.3M)":    "#9F9AC6",  # lavender
    "+H3K27ac":          "#F0DA91",  # butter sand
    "+H3K27ac (chr10)":  "#F0DA91",
    "+ATAC":             "#A4D29E",  # mint sage
    "+ATAC (chr10)":     "#A4D29E",
    "DNA-only (M0)":     "#EC9EB0",  # pastel rose
}

VIOLIN_H_COLS = ["#C4B0D5", "#E8ABB8", "#9ECAE1", "#F2CE9B", "#A7D5A7"]
VIOLIN_I_COLS = ["#D3E4F0", "#C5DEC8", "#B5D1E4", "#A4C9C0", "#8BBAD9"]

HEAT_J_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "melody_j_pastel",
    ["#79ABC9", "#BDD3E2", "#DCE2E7", "#DFB9C1", "#D28E9A"],
)


def _clean_axes(ax: plt.Axes, lw: float = 0.60) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#3C424A")
    ax.spines["bottom"].set_color("#3C424A")
    ax.spines["left"].set_linewidth(lw)
    ax.spines["bottom"].set_linewidth(lw)
    ax.tick_params(axis="both", labelsize=6.0, length=2.4, width=0.55, colors="#1F2429", pad=1.8)


def _draw_sina_row(
    ax: plt.Axes,
    groups: list[str],
    models: list[str],
    data_list: list[dict[str, list[float]]],
    ylabel: str,
    ylim: tuple[float, float],
    yticks: list[float],
    rng: np.random.Generator,
) -> None:
    _clean_axes(ax)
    # Draw left-to-right from baseline (M0 rose) -> top model (M3 sky-blue) matching Melody A & B!
    order_plot = ["DNA-only (M0)", "+ATAC", "+H3K27ac", "Melody (40.3M)", "ChromaMethyl (M3)"]
    for gi, gd in enumerate(data_list):
        present = [m for m in order_plot if m in gd]
        n_m = len(present)
        step = 0.168
        offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * step
        for off, mn in zip(offsets, present):
            vals = np.asarray(gd[mn], dtype=float)
            med = float(np.median(vals))
            dist = np.abs(vals - med)
            w_loc = 0.032 * np.exp(-((dist / (np.std(vals) + 1e-4)) ** 2) * 0.45)
            xj = gi + off + rng.uniform(-1.0, 1.0, size=len(vals)) * np.maximum(w_loc, 0.010)
            ax.scatter(xj, vals, s=5.2, color=MOD_COLS[mn], edgecolors="none", alpha=0.80, zorder=3)
            q25, q75 = np.percentile(vals, [25, 75])
            ax.plot([gi + off, gi + off], [q25, q75], color="#5B626B", lw=0.60, alpha=0.55, zorder=4)
            ax.plot([gi + off - 0.034, gi + off + 0.034], [med, med], color="#1F2429", lw=1.05, zorder=5)

    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups, fontsize=6.0, rotation=14, ha="right", rotation_mode="anchor", linespacing=1.02)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_ylabel(ylabel, fontsize=6.8, labelpad=2.2, color="#1A1D21")
    ax.yaxis.grid(True, lw=0.35, color="#ECEFF3", zorder=0)
    ax.set_axisbelow(True)


def main() -> None:
    apply_pub_style()
    meta = json.loads(Path(r"e:\antigravity\melody\out\ext12_meta.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(2026)

    fig = plt.figure(figsize=(10.8, 9.85), facecolor=PAL["white"])

    # =========================================================================
    # PANELS A & B — Top Row: 5 splits x 39 tracks sina-swarms (AUC & Spearman)
    # =========================================================================
    ax_a = fig.add_axes([0.064, 0.752, 0.348, 0.195])
    _draw_sina_row(
        ax_a, meta["ab_groups"], meta["ab_models"], meta["a_auc"],
        ylabel="AUC", ylim=(0.865, 0.985), yticks=[0.88, 0.90, 0.92, 0.94, 0.96, 0.98], rng=rng,
    )
    fig.text(0.020, 0.960, "A", fontsize=11.5, fontweight="normal", color="#1A1D21", va="top")

    ax_b = fig.add_axes([0.466, 0.752, 0.348, 0.195])
    _draw_sina_row(
        ax_b, meta["ab_groups"], meta["ab_models"], meta["b_sp"],
        ylabel="Spearman", ylim=(0.48, 0.91), yticks=[0.50, 0.60, 0.70, 0.80, 0.90], rng=rng,
    )
    fig.text(0.422, 0.960, "B", fontsize=11.5, fontweight="normal", color="#1A1D21", va="top")

    # Shared 5-model right pastel legend (compact dot+line markers matching A/B left-to-right order)
    leg_ab = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=MOD_COLS[m],
                   markeredgecolor="none", markersize=5.0, label=m)
        for m in meta["ab_models"]
    ]
    fig.legend(
        handles=leg_ab, loc="center left", bbox_to_anchor=(0.822, 0.850),
        frameon=False, fontsize=6.3, handletextpad=0.35, labelspacing=0.60,
    )

    # =========================================================================
    # PANEL C — Left Tall: 23-TCGA-Cancer Mirrored Butterfly Bars (clean center gutter!)
    # =========================================================================
    cb = meta["c_butterfly"]
    cohs = cb["cohorts"]
    n_c = len(cohs)
    ys_c = np.arange(n_c)

    ax_cl = fig.add_axes([0.042, 0.088, 0.118, 0.535])
    ax_cr = fig.add_axes([0.214, 0.088, 0.118, 0.535])

    # Left wing: compact twin horizontal bars for Spearman (0.0 -> 1.0)
    bar_h = 0.34
    ax_cl.barh(ys_c + 0.18, cb["sp5"], height=bar_h, color="#6EAED4", edgecolor="none", zorder=3)
    ax_cl.barh(ys_c - 0.18, cb["sp4"], height=bar_h, color="#E892A6", edgecolor="none", zorder=2)
    ax_cl.set_xlim(1.0, 0.0)
    ax_cl.set_ylim(-0.55, n_c - 0.45)
    ax_cl.set_xticks([1.0, 0.5, 0.0])
    ax_cl.set_yticks([])
    ax_cl.spines["top"].set_visible(False)
    ax_cl.spines["left"].set_visible(False)
    ax_cl.spines["right"].set_color("#475569")
    ax_cl.spines["bottom"].set_color("#475569")
    ax_cl.spines["right"].set_linewidth(0.55)
    ax_cl.spines["bottom"].set_linewidth(0.55)
    ax_cl.tick_params(axis="x", labelsize=5.5, length=2.0, width=0.50, pad=1.6)
    ax_cl.set_xlabel("Spearman (5ch vs. 4ch)", fontsize=6.1, labelpad=2.4)

    # Right wing: compact twin horizontal bars for MAE (0.00 -> 0.24)
    ax_cr.barh(ys_c + 0.18, cb["mae5"], height=bar_h, color="#6EAED4", edgecolor="none", zorder=3)
    ax_cr.barh(ys_c - 0.18, cb["mae4"], height=bar_h, color="#E892A6", edgecolor="none", zorder=2)
    ax_cr.set_xlim(0.0, 0.24)
    ax_cr.set_ylim(-0.55, n_c - 0.45)
    ax_cr.set_xticks([0.00, 0.12, 0.24])
    ax_cr.set_yticks([])
    _clean_axes(ax_cr)
    ax_cr.tick_params(axis="x", labelsize=5.5)
    ax_cr.set_xlabel("MAE (5ch vs. 4ch)", fontsize=6.1, labelpad=2.4)

    # Center 23 cohort labels vertically aligned between the two butterfly wings
    for yi, cname in zip(ys_c, cohs):
        y_fig = 0.088 + 0.535 * (yi - (-0.55)) / (n_c - 0.45 - (-0.55))
        fig.text(0.1870, y_fig, cname, fontsize=5.25, ha="center", va="center", color="#1A1D21")

    # Compact inline 2-item key right above Panel C butterfly
    fig.legend(
        handles=[
            mpatches.Patch(facecolor="#6EAED4", edgecolor="none", label="5ch (+ATAC)"),
            mpatches.Patch(facecolor="#E892A6", edgecolor="none", label="4ch (DNA)"),
        ],
        loc="lower center", bbox_to_anchor=(0.187, 0.628), ncol=2, frameon=False,
        fontsize=5.3, handlelength=0.85, handleheight=0.55, columnspacing=0.8,
    )
    fig.text(0.020, 0.654, "C", fontsize=11.5, fontweight="normal", color="#1A1D21", va="top")

    # =========================================================================
    # PANELS D & E — Center-top: Smooth ROC & PR Curves with Slim Line-Segment Keys
    # =========================================================================
    de = meta["de_curves"]
    de_order = ["ChromaMethyl (M3)", "+H3K27ac (chr10)", "+ATAC (chr10)", "Melody (40.3M)", "DNA-only (M0)"]

    ax_d = fig.add_axes([0.394, 0.505, 0.136, 0.155])
    _clean_axes(ax_d)
    for mn in de_order[::-1]:
        ax_d.plot(de[mn]["fpr"], de[mn]["tpr"], color=MOD_COLS[mn], lw=1.35, zorder=3)
    ax_d.set_xlim(0.0, 1.0)
    ax_d.set_ylim(0.0, 1.02)
    ax_d.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d.set_xlabel("False positive rate", fontsize=6.2, labelpad=2.0)
    ax_d.set_ylabel("True positive rate", fontsize=6.2, labelpad=2.0)
    ax_d.text(0.54, 0.54, "AUC", fontsize=5.8, fontweight="bold", ha="left", va="center", color="#1A1D21")
    for idx_m, mn in enumerate(de_order):
        yb_i = 0.44 - idx_m * 0.088
        ax_d.plot([0.42, 0.56], [yb_i, yb_i], color=MOD_COLS[mn], lw=1.9, solid_capstyle="round", zorder=4)
        ax_d.text(0.60, yb_i, f"{de[mn]['auc']:.4f}", fontsize=5.3, va="center", ha="left", color="#1A1D21", zorder=5)
    fig.text(0.350, 0.678, "D", fontsize=11.5, fontweight="normal", color="#1A1D21", va="top")

    ax_e = fig.add_axes([0.584, 0.505, 0.136, 0.155])
    _clean_axes(ax_e)
    for mn in de_order[::-1]:
        ax_e.plot(de[mn]["rec"], de[mn]["prec"], color=MOD_COLS[mn], lw=1.35, zorder=3)
    ax_e.set_xlim(0.0, 1.0)
    ax_e.set_ylim(0.84, 1.005)
    ax_e.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_e.set_yticks([0.84, 0.88, 0.92, 0.96, 1.00])
    ax_e.set_xlabel("Recall", fontsize=6.2, labelpad=2.0)
    ax_e.set_ylabel("Precision", fontsize=6.2, labelpad=2.0)
    ax_e.text(0.18, 0.928, "AP", fontsize=5.8, fontweight="bold", ha="left", va="center", color="#1A1D21")
    for idx_m, mn in enumerate(de_order):
        yb_i = 0.910 - idx_m * 0.0145
        ax_e.plot([0.06, 0.22], [yb_i, yb_i], color=MOD_COLS[mn], lw=1.9, solid_capstyle="round", zorder=4)
        ax_e.text(0.26, yb_i, f"{de[mn]['ap']:.4f}", fontsize=5.3, va="center", ha="left", color="#1A1D21", zorder=5)
    fig.text(0.540, 0.678, "E", fontsize=11.5, fontweight="normal", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL F — Center-mid: 11-Bin Methylation-State MSE (taller, unsquashed!)
    # =========================================================================
    ax_f = fig.add_axes([0.394, 0.322, 0.326, 0.132])
    _clean_axes(ax_f)
    bins_f = np.asarray(meta["f_bins"], dtype=float)
    f_mse = meta["f_mse"]
    f_line_cols = {
        "ChromaMethyl (M3)": "#3A7CA5",
        "+H3K27ac (chr10)":  "#C7A338",
        "+ATAC (chr10)":     "#5B9A54",
        "Melody (40.3M)":    "#766FA8",
        "DNA-only (M0)":     "#C9627B",
    }
    for mn in de_order[::-1]:
        ax_f.plot(bins_f, f_mse[mn], color=f_line_cols[mn], lw=1.25, marker="o", ms=2.2,
                  markeredgecolor="none", zorder=3)
    ax_f.set_xlim(-0.04, 1.04)
    ax_f.set_xticks(bins_f)
    ax_f.set_xticklabels([f"{b:.1f}" for b in bins_f], fontsize=5.5)
    ax_f.set_ylim(0.0, max(max(v) for v in f_mse.values()) * 1.12)
    ax_f.set_ylabel("MSE", fontsize=6.3, labelpad=2.2)
    ax_f.set_xlabel("Observed methylation state (β)", fontsize=6.2, labelpad=1.8)
    ax_f.yaxis.grid(True, lw=0.35, color="#ECEFF3", zorder=0)
    fig.text(0.350, 0.464, "F", fontsize=11.5, fontweight="normal", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL G — Center-bottom: 8 Cell Types × 2 Splits (taller, unsquashed bars!)
    # =========================================================================
    cells8 = meta["g_cells"]
    xs_g = np.arange(len(cells8))
    ax_g1 = fig.add_axes([0.394, 0.184, 0.326, 0.084])
    ax_g2 = fig.add_axes([0.394, 0.088, 0.326, 0.084])

    bar_cols_g = {
        "M0":       "#E592A5",
        "+ATAC":    "#98C992",
        "+H3K27ac": "#E6CB75",
        "Melody":   "#9691BE",
        "M3":       "#6AAAD2",
    }

    _clean_axes(ax_g1, lw=0.55)
    g89 = meta["g_chr89"]
    w1 = 0.23
    for bi, k_m in enumerate(("M0", "Melody", "M3")):
        ax_g1.bar(xs_g + (bi - 1) * w1, g89[k_m], width=w1 * 0.90, color=bar_cols_g[k_m], edgecolor="none", zorder=3)
    d89 = float(np.mean(np.asarray(g89["M3"]) - np.asarray(g89["M0"])))
    ax_g1.text(0.015, 0.94, f"mean ΔAUC = +{d89:.3f}", transform=ax_g1.transAxes,
               fontsize=4.8, color="#255B85", fontweight="bold", va="top", ha="left", zorder=6)
    ax_g1.set_xlim(-0.52, len(cells8) - 0.48)
    ax_g1.set_ylim(0.86, 0.985)
    ax_g1.set_yticks([0.88, 0.92, 0.96])
    ax_g1.set_xticks([])
    ax_g1.set_ylabel("chr8/9\nAUC", fontsize=5.7, labelpad=2.0, linespacing=1.0)
    ax_g1.yaxis.grid(True, lw=0.35, color="#ECEFF3", zorder=0)

    _clean_axes(ax_g2, lw=0.55)
    g10 = meta["g_chr10"]
    w2 = 0.18
    for bi, k_m in enumerate(("M0", "+ATAC", "+H3K27ac", "M3")):
        ax_g2.bar(xs_g + (bi - 1.5) * w2, g10[k_m], width=w2 * 0.90, color=bar_cols_g[k_m], edgecolor="none", zorder=3)
    d10 = float(np.mean(np.asarray(g10["M3"]) - np.asarray(g10["M0"])))
    ax_g2.text(0.015, 0.94, f"mean ΔAUC = +{d10:.3f}", transform=ax_g2.transAxes,
               fontsize=4.8, color="#255B85", fontweight="bold", va="top", ha="left", zorder=6)
    ax_g2.set_xlim(-0.52, len(cells8) - 0.48)
    ax_g2.set_ylim(0.86, 0.985)
    ax_g2.set_yticks([0.88, 0.92, 0.96])
    ax_g2.set_xticks(xs_g)
    ax_g2.set_xticklabels(cells8, fontsize=5.3, rotation=24, ha="right", rotation_mode="anchor")
    ax_g2.set_ylabel("chr10\nAUC", fontsize=5.7, labelpad=2.0, linespacing=1.0)
    ax_g2.yaxis.grid(True, lw=0.35, color="#ECEFF3", zorder=0)
    fig.text(0.350, 0.278, "G", fontsize=11.5, fontweight="normal", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL H — Top-right: 5 Chromatin-Mark Tiers (wider spacing + angled labels)
    # =========================================================================
    ax_h = fig.add_axes([0.802, 0.528, 0.178, 0.130])
    _clean_axes(ax_h)
    hm = meta["h_marks"]
    xs_h = np.arange(len(hm["labels"]))
    vp_h = ax_h.violinplot(hm["values"], positions=xs_h, widths=0.68, showmeans=False, showextrema=False, showmedians=False)
    for body, col in zip(vp_h["bodies"], VIOLIN_H_COLS):
        body.set_facecolor(col)
        body.set_edgecolor("none")
        body.set_alpha(0.50)
        body.set_zorder(2)
    for xi, arr, col in zip(xs_h, hm["values"], VIOLIN_H_COLS):
        a = np.asarray(arr, dtype=float)
        xj = xi + rng.uniform(-0.14, 0.14, size=len(a))
        ax_h.scatter(xj, a, s=5.0, color=col, edgecolors="#5A616A", linewidths=0.22, alpha=0.85, zorder=3)
        ax_h.plot([xi - 0.18, xi + 0.18], [np.median(a), np.median(a)], color="#22262A", lw=1.0, zorder=4)
    ax_h.set_xticks(xs_h)
    ax_h.set_xticklabels(["0\n(M0)", "1\n(+ATAC)", "2\n(+K27ac)", "3\nmarks", "4\n(M3)"], fontsize=5.0, linespacing=0.95)
    ax_h.set_xlim(-0.55, len(xs_h) - 0.45)
    ax_h.set_ylim(0.095, 0.315)
    ax_h.set_yticks([0.10, 0.15, 0.20, 0.25, 0.30])
    ax_h.set_ylabel("MAE", fontsize=6.3, labelpad=2.2)
    ax_h.set_xlabel("Chromatin marks", fontsize=6.1, labelpad=1.5)
    fig.text(0.754, 0.678, "H", fontsize=11.5, fontweight="normal", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL I — Mid-right: 5 Reference Panel Sizes
    # =========================================================================
    ax_i = fig.add_axes([0.802, 0.308, 0.178, 0.132])
    _clean_axes(ax_i)
    ip = meta["i_panels"]
    xs_i = np.arange(len(ip["labels"]))
    vp_i = ax_i.violinplot(ip["values"], positions=xs_i, widths=0.68, showmeans=False, showextrema=False, showmedians=False)
    for body, col in zip(vp_i["bodies"], VIOLIN_I_COLS):
        body.set_facecolor(col)
        body.set_edgecolor("none")
        body.set_alpha(0.55)
        body.set_zorder(2)
    for xi, arr, col in zip(xs_i, ip["values"], VIOLIN_I_COLS):
        a = np.asarray(arr, dtype=float)
        xj = xi + rng.uniform(-0.14, 0.14, size=len(a))
        ax_i.scatter(xj, a, s=5.5, marker="D", color=col, edgecolors="#536578", linewidths=0.22, alpha=0.82, zorder=3)
        ax_i.plot([xi - 0.18, xi + 0.18], [np.median(a), np.median(a)], color="#22262A", lw=1.0, zorder=4)
    ax_i.set_xticks(xs_i)
    ax_i.set_xticklabels(ip["labels"], fontsize=5.6)
    ax_i.set_xlim(-0.55, len(xs_i) - 0.45)
    ax_i.set_ylim(0.095, 0.315)
    ax_i.set_yticks([0.10, 0.15, 0.20, 0.25, 0.30])
    ax_i.set_ylabel("MAE", fontsize=6.3, labelpad=2.2)
    ax_i.set_xlabel("Reference panel breadth", fontsize=6.1, labelpad=1.8)
    fig.text(0.754, 0.460, "I", fontsize=11.5, fontweight="normal", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL J — Bottom-right: True 1:1 Square 4x4 Annotated MAE Matrix
    # =========================================================================
    ax_j = fig.add_axes([0.812, 0.088, 0.130, 0.152])
    j_mat = np.asarray(meta["j_mat"], dtype=float)
    vmin_j, vmax_j = float(j_mat.min()) - 0.004, float(j_mat.max()) + 0.004
    im_j = ax_j.imshow(j_mat, aspect="equal", cmap=HEAT_J_CMAP, vmin=vmin_j, vmax=vmax_j, interpolation="nearest")
    for r in range(4):
        for c_i in range(4):
            ax_j.text(c_i, r, f"{j_mat[r, c_i]:.4f}", ha="center", va="center", fontsize=4.9, color="#1A1D21")
    ax_j.set_xticks(range(4))
    ax_j.set_xticklabels(meta["j_cols"], fontsize=4.8, rotation=18, ha="right", rotation_mode="anchor", linespacing=0.95)
    ax_j.set_yticks(range(4))
    ax_j.set_yticklabels(meta["j_rows"], fontsize=4.9, linespacing=1.0)
    ax_j.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax_j.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax_j.grid(which="minor", color="#FFFFFF", linewidth=0.55)
    ax_j.tick_params(which="minor", length=0)
    ax_j.tick_params(which="major", length=1.8, width=0.45, pad=1.6)
    for sp in ("top", "right", "bottom", "left"):
        ax_j.spines[sp].set_visible(False)
    ax_j.set_title("Chromatin-state MAE", fontsize=6.2, pad=3.5, color="#1A1D21")

    cax_j = fig.add_axes([0.950, 0.095, 0.010, 0.138])
    cb_j = fig.colorbar(im_j, cax=cax_j, orientation="vertical")
    cb_j.ax.tick_params(labelsize=5.3, length=1.8, width=0.45, pad=1.4)
    cb_j.outline.set_visible(False)
    fig.text(0.754, 0.258, "J", fontsize=11.5, fontweight="normal", color="#1A1D21", va="top")

    # Rescale Panels A-J cleanly into top 7.65 / 9.85 band (0% aspect distortion)
    y_scale = 7.65 / 9.85
    y_off = 1.0 - y_scale
    for ax_old in fig.axes:
        pos = ax_old.get_position()
        ax_old.set_position([pos.x0, y_off + pos.y0 * y_scale, pos.width, pos.height * y_scale])
    for txt_old in fig.texts:
        tx, ty = txt_old.get_position()
        txt_old.set_position((tx, y_off + ty * y_scale))
        if txt_old.get_text() in list("ABCDEFGHIJK"):
            txt_old.set_text(txt_old.get_text().lower())
            txt_old.set_fontsize(10.5)
            txt_old.set_fontweight("bold")
    for leg_old in fig.legends:
        bb = leg_old.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
        # Lift Panel C legend cleanly above ESCA/MESO bars
        extra_y = 0.015 if bb.x0 < 0.25 else 0.0
        leg_old.set_bbox_to_anchor((bb.x0, y_off + bb.y0 * y_scale + extra_y, bb.width, bb.height * y_scale), transform=fig.transFigure)

    # =========================================================================
    # PANEL K — Bottom Full-Width Melody-Style Single-Locus Enhancer Showdown
    # =========================================================================
    m_meta = json.loads(Path(r"e:\antigravity\melody\out\melody_mirror_meta.json").read_text(encoding="utf-8"))
    m_arrs = np.load(r"e:\antigravity\melody\out\melody_mirror_arrays.npz")
    c_pos = m_arrs["c_pos"]
    c_meta = m_meta["panel_c_meta"]
    x_lo, x_hi = c_meta["start"] - 70, c_meta["end"] + 70
    hl_lo, hl_hi = c_meta["hl_start"], c_meta["hl_end"]

    k_rows = [
        ("ChromaMethyl (M3)", m_arrs["c_m3"],     "#1F6AA5"),
        ("Melody (40.3M)",    m_arrs["c_melody"], "#8A79AF"),
        ("DNA-only (M0)",     m_arrs["c_m0"],     "#C93B3B"),
        ("Ground truth",      m_arrs["c_gt"],     "#7B848E"),
    ]
    k_left, k_width = 0.118, 0.848
    k_top = 0.204
    row_h = 0.034
    row_gap = 0.007
    y_hl0 = k_top - 4 * row_h - 3 * row_gap
    h_hl = 4 * row_h + 3 * row_gap
    x_hl0 = k_left + k_width * (hl_lo - x_lo) / (x_hi - x_lo)
    w_hl = k_width * (hl_hi - hl_lo) / (x_hi - x_lo)

    fig.patches.append(
        mpatches.Rectangle(
            (x_hl0, y_hl0), w_hl, h_hl,
            transform=fig.transFigure,
            facecolor="#8AB6D6", alpha=0.36, edgecolor="none", zorder=0,
        )
    )
    for ri, (rlbl, vals, col) in enumerate(k_rows):
        y0 = k_top - (ri + 1) * row_h - ri * row_gap
        ax_k = fig.add_axes([k_left, y0, k_width, row_h])
        ax_k.patch.set_alpha(0.0)
        ax_k.vlines(c_pos, 0.0, vals, colors=col, linewidth=1.10, zorder=3)
        ax_k.set_xlim(x_lo, x_hi)
        ax_k.set_ylim(0.0, 1.08)
        ax_k.set_yticks([0.0, 1.0])
        ax_k.set_yticklabels(["0", "1"], fontsize=5.4)
        ax_k.spines["top"].set_visible(False)
        ax_k.spines["right"].set_visible(False)
        ax_k.spines["left"].set_linewidth(0.55)
        ax_k.spines["bottom"].set_linewidth(0.55)
        ax_k.spines["left"].set_color("#3A3F45")
        ax_k.spines["bottom"].set_color("#3A3F45")
        ax_k.tick_params(axis="y", length=2.0, width=0.5, pad=1.6, colors="#22262A")
        ax_k.set_ylabel(rlbl, fontsize=5.8, rotation=0, ha="right", va="center", labelpad=5, color="#1A1D21",
                        fontweight="bold" if ri == 0 else "normal")
        if ri < 3:
            ax_k.set_xticks([])
        else:
            xt = np.linspace(c_meta["start"], c_meta["end"], 6)
            ax_k.set_xticks(xt)
            ax_k.set_xticklabels([f"{v / 1e6:.4f} Mb" for v in xt], fontsize=5.5)
            ax_k.tick_params(axis="x", length=2.2, width=0.5, pad=1.8, colors="#22262A")
            ax_k.set_xlabel(
                f"Aorta-Endothel enhancer locus ({c_meta['chrom']}:{c_meta['start']:,}-{c_meta['end']:,}, hg38)  |  "
                f"Highlighted enhancer β: Obs 0.19, ChromaMethyl M3 0.23, Melody (40.3M) 0.81, M0 0.73  (locus MAE 0.114 vs. 0.240)",
                fontsize=5.9, labelpad=3.0, color="#1A1D21",
            )
    fig.text(0.020, 0.215, "k", fontsize=10.5, fontweight="bold", color="#1A1D21", va="top")

    out = save_pub_fig(fig, Path(r"e:\antigravity\melody\figures_pub\out"), "ExtFig12_MultiHierarchy_Benchmark_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
