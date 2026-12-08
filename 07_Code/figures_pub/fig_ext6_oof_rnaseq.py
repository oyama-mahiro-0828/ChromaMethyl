#!/usr/bin/env python3
"""Nature Communications Extended Data Figure 6: Strict 5-Fold OOF Downstream Utility
and Orthogonal Paired TCGA RNA-seq Validation in 62/65 Predicted-Only Donors.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figstyle_pub import (
    DOUBLE_COL_W,
    PAL,
    apply_pub_style,
    place_aligned_panel_labels,
    save_pub_fig,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=r"e:\antigravity\melody\figures_pub\out")
    args = ap.parse_args()

    apply_pub_style()
    fig = plt.figure(figsize=(DOUBLE_COL_W, 4.75))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 1.0], width_ratios=[1.0, 1.0], hspace=0.36, wspace=0.34)

    # ------------------------------------------------------------------
    # Panel a: Strict 5-Fold OOF Downstream Biological Utility (n = 339)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, :])
    tasks = [
        ("DMC top-1% sign consistency (18 cancers)", 0.933, PAL["teal"], "DMC"),
        ("Pan-cancer KMeans NMI (k = 23, 50k HVGs)", 0.830, PAL["blue"], "Clustering"),
        ("Pan-cancer KMeans ARI (k = 23, 50k HVGs)", 0.652, PAL["blue"], "Clustering"),
        ("Coarse TME: Epithelial / tumour (21 types)", 0.648, PAL["amber"], "TME"),
        ("Coarse TME: Stromal (8 types)", 0.559, PAL["amber"], "TME"),
        ("Cohort DMC median Pearson Δβ (18 cancers)", 0.529, PAL["teal"], "DMC"),
        ("Coarse TME: Total immune (5 types)", 0.496, PAL["amber"], "TME"),
    ]
    ya = np.arange(len(tasks))
    vals_a = [t[1] for t in tasks]
    cols_a = [t[2] for t in tasks]
    ax_a.barh(ya, vals_a, height=0.58, color=cols_a, edgecolor=PAL["ink"], lw=0.42, alpha=0.86, zorder=3)
    for i, (lbl, v, col, _) in enumerate(tasks):
        txt = f"{v*100:.1f}%" if i == 0 else f"{v:.3f}"
        ax_a.text(v + 0.015, i, txt, va="center", ha="left", fontsize=5.2, fontweight="bold", color="#000000")
    from matplotlib.patches import Patch
    handles_a = [
        Patch(fc=PAL["teal"], alpha=0.88, label="Cohort DMC"),
        Patch(fc=PAL["blue"], alpha=0.88, label="Pan-cancer clustering"),
        Patch(fc=PAL["amber"], alpha=0.88, label="Coarse TME deconvolution"),
    ]
    ax_a.legend(handles=handles_a, loc="lower right", frameon=True, facecolor="white",
                edgecolor=PAL["border"], framealpha=0.95, fontsize=5.0, handlelength=1.0, borderpad=0.35)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([t[0] for t in tasks], fontsize=5.3)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.0, 1.07)
    ax_a.set_xlabel("Strict 5-fold OOF score (n = 339 measured donors)")
    ax_a.set_title("Downstream biological fidelity under strict zero-leakage 5-fold OOF", loc="left", pad=4)
    ax_a.grid(axis="x", ls=":", lw=0.4, color=PAL["border"], zorder=0)
    ax_a.set_axisbelow(True)

    # ------------------------------------------------------------------
    # Panel b: Orthogonal Promoter Methylation vs RNA-seq Correlation (62/65 Predicted-Only)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1, 0])
    cancers = ["BRCA\n(n = 31)", "COAD\n(n = 15)", "SKCM\n(n = 9)", "UCEC\n(n = 7)"]
    med_r = [-0.209, -0.214, -0.217, -0.250]
    xb = np.arange(len(cancers))
    ax_b.bar(xb, med_r, width=0.50, color=PAL["blue"], edgecolor=PAL["ink"], lw=0.42, alpha=0.86, zorder=3)
    ax_b.axhline(0.0, color=PAL["ink"], lw=0.65)
    for i, r in enumerate(med_r):
        ax_b.text(i, r - 0.011, f"{r:.3f}\n(P = 0.005*)", ha="center", va="top",
                  fontsize=4.8, fontweight="bold", color="#000000", linespacing=1.12)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cancers, fontsize=5.3)
    ax_b.set_xlim(-0.55, 3.55)
    ax_b.set_ylim(-0.34, 0.02)
    ax_b.set_ylabel("Median promoter β vs. RNA-seq r")
    ax_b.set_title("Orthogonal RNA-seq consistency (62/65 ATAC-only)", loc="left", pad=4)
    ax_b.grid(axis="y", ls=":", lw=0.4, color=PAL["border"], zorder=0)
    ax_b.set_axisbelow(True)

    # ------------------------------------------------------------------
    # Panel c: Fraction of Genes Showing Concordant Promoter Repression (r < 0)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 1])
    neg_pct = [79.9, 74.9, 67.4, 68.3]
    genes_n = ["16,767 g", "16,384 g", "16,382 g", "16,509 g"]
    xc = np.arange(len(cancers))
    ax_c.bar(xc, neg_pct, width=0.50, color=PAL["teal"], edgecolor=PAL["ink"], lw=0.42, alpha=0.86, zorder=3)
    ax_c.axhline(50.0, color=PAL["ink"], ls="--", lw=0.7, zorder=2)
    ax_c.text(3.33, 50.0, "50%\nnull", ha="left", va="center", fontsize=4.7, color="#000000", linespacing=1.05)
    for i, (pct, gn) in enumerate(zip(neg_pct, genes_n)):
        ax_c.text(i, pct + 1.8, f"{pct:.1f}%\n({gn})", ha="center", va="bottom",
                  fontsize=4.8, fontweight="bold", color="#000000", linespacing=1.12)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cancers, fontsize=5.3)
    ax_c.set_xlim(-0.55, 3.92)
    ax_c.set_ylim(0, 99)
    ax_c.set_ylabel("Genes with negative correlation (%)")
    ax_c.set_title("Concordant promoter repression (4/4 cancers)", loc="left", pad=4)
    ax_c.grid(axis="y", ls=":", lw=0.4, color=PAL["border"], zorder=0)
    ax_c.set_axisbelow(True)

    place_aligned_panel_labels(fig, [(ax_a, "a"), (ax_b, "b"), (ax_c, "c")], x_pad=0.044, y_pad=0.010)
    out = save_pub_fig(fig, Path(args.out_dir), "ExtFig6_OOF_RNAseq_Validation_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
