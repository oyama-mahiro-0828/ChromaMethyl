#!/usr/bin/env python3
"""Publication-grade Figure 3: Normal-panel error decomposition Sankey (a),
8-pair immune dELS / CpG-island enrichment forest plot (b), and held-out
chr10 locus genome-browser track resolving B-cell enhancer hypomethylation (c).

Panel c reads exact coordinates, chromatin tracks, observed beta, and dev predictions
directly from `paired_dev_v1.npz` and `site_chromatin_state.npz`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figstyle_pub import (
    DOUBLE_COL_W,
    PAL,
    SankeyFlow,
    SankeyNode,
    add_panel_label,
    apply_pub_style,
    draw_sankey,
    save_pub_fig,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--paired-npz",
        default=r"F:\ChromaMethyl_data_20261119\02_processed\v64_arrays\paired_dev_v1.npz",
    )
    ap.add_argument(
        "--chrom-npz",
        default=r"F:\ChromaMethyl_data_20261119\02_processed\v64_arrays\site_chromatin_state.npz",
    )
    ap.add_argument("--out-dir", default=r"e:\antigravity\melody\figures_pub\out")
    args = ap.parse_args()

    apply_pub_style()
    fig = plt.figure(figsize=(DOUBLE_COL_W, 6.75))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.30)

    # Top row: Panel a (Sankey) + Panel b (Forest plot)
    gs_top = gs_outer[0].subgridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.62)

    # ------------------------------------------------------------------
    # Panel a: 3-column Error Decomposition & Recalibration Sankey
    # ------------------------------------------------------------------
    ax_s = fig.add_subplot(gs_top[0, 0])

    mean_share = 74.4
    contrast_share = 25.6
    mean_rec = mean_share * 0.947
    mean_unrec = mean_share - mean_rec
    con_rec = contrast_share * 0.281
    con_unrec = contrast_share - con_rec

    nodes = [
        SankeyNode("total", "M0 → M3\nMSE gain", 0, PAL["blue"], "100%", label_side="left"),
        SankeyNode("mean", "Shared\nmean", 1, PAL["slate"], "74.4%", label_side="left"),
        SankeyNode("contrast", "Cell-type\ncontrast", 1, PAL["coral"], "25.6%", label_side="left"),
        SankeyNode("rec_mean", "Recalibration\nrecoverable", 2, PAL["grey"], f"{mean_rec + con_rec:.1f}% total", label_side="right"),
        SankeyNode("unrec_con", "Irreducible\ncontrast", 2, PAL["coral"], f"{con_unrec:.1f}% total\n(71.9% contrast)", label_side="right"),
        SankeyNode("unrec_mean", "Residual mean", 2, PAL["blue"], f"{mean_unrec:.1f}%", label_side="right"),
    ]
    flows = [
        SankeyFlow("total", "mean", mean_share, color=PAL["slate"], alpha=0.35),
        SankeyFlow("total", "contrast", contrast_share, color=PAL["coral"], alpha=0.52),
        SankeyFlow("mean", "rec_mean", mean_rec, color=PAL["grey"], alpha=0.38),
        SankeyFlow("mean", "unrec_mean", mean_unrec, color=PAL["blue"], alpha=0.45),
        SankeyFlow("contrast", "rec_mean", con_rec, color=PAL["amber"], alpha=0.45),
        SankeyFlow("contrast", "unrec_con", con_unrec, color=PAL["coral"], alpha=0.62),
    ]

    draw_sankey(
        ax_s,
        nodes=nodes,
        flows=flows,
        col_x=[0.19, 0.48, 0.75],
        col_titles=["Total\ngain", "Error\ndecomposition", "Nonlinear probe\nceiling"],
        node_width=0.028,
        pad_frac=0.06,
        y_min=0.11,
        y_max=0.83,
        label_fontsize=5.5,
        sublabel_fontsize=5.0,
        title_fontsize=6.2,
    )
    ax_s.text(
        0.50, 0.005,
        "Contrast retention: affine 8.4% · local ridge 16.0%\nnonlinear probe 28.1% (71.9% irreducible)",
        ha="center", va="bottom", fontsize=5.1, color=PAL["muted"], linespacing=1.2,
    )
    add_panel_label(ax_s, "a", dx=-0.03, dy=0.98)

    # ------------------------------------------------------------------
    # Panel b: Regulatory Localization Forest / Lollipop Comparison
    # ------------------------------------------------------------------
    ax_f = fig.add_subplot(gs_top[0, 1])

    categories = [
        "T − Monocyte (dELS)",
        "B − Monocyte (dELS)",
        "Granulocyte − Mono (dELS)",
        "5 extra immune (dELS)",
        "B / T − Mono (PLS)",
        "5 extra immune (PLS)",
        "B / T − Mono (CGI)",
        "5 extra immune (CGI)",
    ]
    mids = [1.67, 1.52, 1.36, 1.525, 0.715, 0.735, 0.515, 0.575]
    lows = [1.67, 1.52, 1.36, 1.37, 0.71, 0.68, 0.47, 0.50]
    highs = [1.67, 1.52, 1.36, 1.68, 0.72, 0.79, 0.56, 0.65]
    colors = [
        PAL["coral"], PAL["coral"], PAL["coral"], PAL["amber"],
        PAL["blue"], PAL["blue"], PAL["slate"], PAL["slate"],
    ]

    y = np.arange(len(categories))
    ax_f.axvline(1.0, color=PAL["ink"], linestyle="--", linewidth=0.75, zorder=1)
    ax_f.axvspan(1.0, 2.08, color=PAL["coral_light"], alpha=0.22, zorder=0)
    ax_f.axvspan(0.28, 1.0, color=PAL["blue_light"], alpha=0.22, zorder=0)

    for i, (m, lo, hi, col) in enumerate(zip(mids, lows, highs, colors)):
        if hi > lo:
            ax_f.plot([lo, hi], [i, i], color=col, linewidth=2.5, solid_capstyle="round", zorder=3)
            ax_f.scatter([lo, hi], [i, i], color=col, s=15, zorder=4)
            lbl = f"{lo:.2f}–{hi:.2f}"
            if 0.66 < hi < 1.0:
                ax_f.text(lo - 0.04, i, lbl, va="center", ha="right", fontsize=5.2, color=col, fontweight="bold")
            else:
                ax_f.text(hi + 0.04, i, lbl, va="center", ha="left", fontsize=5.2, color=col, fontweight="bold")
        else:
            ax_f.plot([1.0, m], [i, i], color=col, linewidth=1.2, alpha=0.65, zorder=2)
            ax_f.scatter([m], [i], color=col, s=25, edgecolor=PAL["white"], linewidth=0.5, zorder=4)
            ax_f.text(m + 0.04, i, f"{m:.2f}", va="center", ha="left", fontsize=5.2, color=col, fontweight="bold")

    ax_f.set_yticks(y)
    ax_f.set_yticklabels(categories, fontsize=5.5)
    ax_f.invert_yaxis()
    ax_f.set_xlim(0.28, 2.08)
    ax_f.set_ylim(7.85, -0.85)
    ax_f.set_xlabel("Mantel–Haenszel odds ratio (top-10% contrast CpGs)")
    ax_f.set_title("Active-regulatory enrichment vs. CGI/PLS depletion", loc="left", pad=8)
    ax_f.text(0.32, -0.48, "← Depleted", fontsize=5.3, color=PAL["blue"], fontweight="bold", va="center")
    ax_f.text(2.03, -0.48, "Enriched →", fontsize=5.3, color=PAL["coral"], fontweight="bold", ha="right", va="center")
    ax_f.grid(axis="x", linestyle=":", linewidth=0.45, color=PAL["border"], zorder=0)
    add_panel_label(ax_f, "b", dx=-0.36, dy=1.03)

    # ------------------------------------------------------------------
    # Panel c: Held-out chr10 locus (114.492–114.500 Mb) B-cell enhancer dip
    # ------------------------------------------------------------------
    gs_bot = gs_outer[1].subgridspec(3, 1, height_ratios=[0.78, 1.0, 1.0], hspace=0.14)
    ax_c1 = fig.add_subplot(gs_bot[0, 0])
    ax_c2 = fig.add_subplot(gs_bot[1, 0], sharex=ax_c1)
    ax_c3 = fig.add_subplot(gs_bot[2, 0], sharex=ax_c1)

    z = np.load(args.paired_npz, allow_pickle=True)
    sc = np.load(args.chrom_npz, allow_pickle=True)

    x_lo, x_hi = 114.492, 114.500
    dip_lo, dip_hi = 114.4966, 114.5000

    # Extract CpG methylation tracks on chr10:114.492-114.500 Mb (track 26 = B cell, track 24 = Monocyte)
    sel_p = (z["chrom"] == "chr10") & (z["pos0"] >= int(x_lo * 1e6)) & (z["pos0"] <= int(x_hi * 1e6))
    order_p = np.argsort(z["pos0"][sel_p])
    pos_mb = z["pos0"][sel_p][order_p] / 1e6

    # models: 0=hist_DNA, 3=hist_full
    b_obs = z["observed"][sel_p, 26][order_p]
    b_full = z["predictions"][3, sel_p, 26][order_p]
    b_dna = z["predictions"][0, sel_p, 26][order_p]
    b_val = z["valid"][sel_p, 26][order_p]

    m_obs = z["observed"][sel_p, 24][order_p]
    m_full = z["predictions"][3, sel_p, 24][order_p]
    m_dna = z["predictions"][0, sel_p, 24][order_p]
    m_val = z["valid"][sel_p, 24][order_p]

    # Chromatin tracks in the same chr10 window from site_chromatin_state.npz (100-bp binned step)
    sel_c = (sc["pos"] >= int(x_lo * 1e6)) & (sc["pos"] <= int(x_hi * 1e6))
    c_pos = sc["pos"][sel_c] / 1e6
    c_ord = np.argsort(c_pos)
    c_pos = c_pos[c_ord]
    atac_b = (sc["atac_b"][sel_c][c_ord] > 0).astype(float)
    atac_m = (sc["atac_m"][sel_c][c_ord] > 0).astype(float)
    h3k27ac_b = (sc["h3k27ac_b"][sel_c][c_ord] > 0).astype(float) * 0.92

    # Build clean 100-bp bin grid for step-like chromatin track display
    bins = np.arange(x_lo, x_hi + 1e-6, 0.0001)
    ab_bin = np.zeros(len(bins))
    am_bin = np.zeros(len(bins))
    h27_bin = np.zeros(len(bins))
    if len(c_pos):
        bi = np.clip(((c_pos - x_lo) / 0.0001).astype(int), 0, len(bins) - 1)
        for idx_b, va, vm, vh in zip(bi, atac_b, atac_m, h3k27ac_b):
            ab_bin[idx_b] = max(ab_bin[idx_b], va)
            am_bin[idx_b] = max(am_bin[idx_b], vm)
            h27_bin[idx_b] = max(h27_bin[idx_b], vh)

    # Highlight enhancer dip region across all 3 sub-tracks
    for ax_sub in (ax_c1, ax_c2, ax_c3):
        ax_sub.axvspan(dip_lo, dip_hi, color=PAL["coral_light"], alpha=0.35, zorder=0)
        ax_sub.set_xlim(x_lo, x_hi)

    # Track 1: Chromatin
    ax_c1.fill_between(bins, 0, ab_bin, step="post", color=PAL["teal"], alpha=0.32, label="B-cell ATAC", zorder=2)
    ax_c1.step(bins, h27_bin, where="post", color=PAL["coral"], linewidth=1.0, label="B-cell H3K27ac", zorder=3)
    ax_c1.step(bins, am_bin, where="post", color=PAL["slate"], linewidth=0.9, linestyle="--", label="Monocyte ATAC", zorder=4)
    ax_c1.set_ylim(-0.05, 1.38)
    ax_c1.set_yticks([0, 1])
    ax_c1.set_ylabel("Chromatin", fontsize=5.8)
    ax_c1.tick_params(labelbottom=False)
    ax_c1.legend(loc="upper left", ncol=3, fontsize=5.2, handlelength=1.2, columnspacing=0.9)
    ax_c1.set_title("Held-out chr10 locus: chromatin resolves B-cell enhancer hypomethylation", loc="left", pad=5)
    add_panel_label(ax_c1, "c", dx=-0.06, dy=1.08)

    # Track 2: B-cell methylation
    ax_c2.plot(pos_mb[b_val], b_obs[b_val], color=PAL["ink"], marker="o", markersize=2.5, linewidth=0.95,
               label="Observed β", zorder=4)
    ax_c2.plot(pos_mb[b_val], b_full[b_val], color=PAL["teal"], linewidth=1.15,
               label="DNA + 4 marks (dev)", zorder=3)
    ax_c2.plot(pos_mb[b_val], b_dna[b_val], color=PAL["slate"], linewidth=0.95, linestyle="--",
               label="DNA-only (dev)", zorder=2)
    ax_c2.text(
        114.4960, 0.44,
        "B-cell enhancer dip\n(chromatin tracks dip)",
        ha="right", va="center", fontsize=5.3, fontweight="bold", color=PAL["coral"],
    )
    ax_c2.set_ylim(-0.08, 1.12)
    ax_c2.set_yticks([0.0, 0.5, 1.0])
    ax_c2.set_ylabel("B-cell β", fontsize=5.8)
    ax_c2.tick_params(labelbottom=False)
    ax_c2.grid(axis="y", linestyle=":", linewidth=0.4, color=PAL["border"], zorder=0)
    ax_c2.legend(loc="lower left", ncol=3, fontsize=5.1, handlelength=1.3, columnspacing=0.8)

    # Track 3: Monocyte methylation
    ax_c3.plot(pos_mb[m_val], m_obs[m_val], color=PAL["ink"], marker="o", markersize=2.5, linewidth=0.95, zorder=4)
    ax_c3.plot(pos_mb[m_val], m_full[m_val], color=PAL["teal"], linewidth=1.15, zorder=3)
    ax_c3.plot(pos_mb[m_val], m_dna[m_val], color=PAL["slate"], linewidth=0.95, linestyle="--", zorder=2)
    ax_c3.set_ylim(-0.08, 1.12)
    ax_c3.set_yticks([0.0, 0.5, 1.0])
    ax_c3.set_ylabel("Monocyte β", fontsize=5.8)
    ax_c3.set_xlabel("Genomic coordinate on chr10 (Mb)")
    ax_c3.set_xticks([114.492, 114.494, 114.496, 114.498, 114.500])
    ax_c3.set_xticklabels(["114.492", "114.494", "114.496", "114.498", "114.500"], fontsize=5.6)
    ax_c3.grid(axis="y", linestyle=":", linewidth=0.4, color=PAL["border"], zorder=0)

    out = save_pub_fig(fig, Path(args.out_dir), "Fig_Contrast_Sankey_v2")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
