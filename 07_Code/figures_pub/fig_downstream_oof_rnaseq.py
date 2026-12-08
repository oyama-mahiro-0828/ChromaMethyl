#!/usr/bin/env python3
"""Publication-grade Figure: Strict 5-Fold OOF Downstream Utility (Table 6) &
Predicted-Only Orthogonal RNA-seq Modality Consistency (62/65 donors).

Panel a: Cohort-level DMC recovery (18 cancers, OOF 339) — Reliable for direction.
Panel b: 39-cell-type deconvolution (OOF 339, overall vs immune) — Moderate / regime-limited.
Panel c: Patient-level survival stratification (Measured vs OOF Predicted HR) — Exploratory.
Panel d: Orthogonal RNA-seq validation on 62/65 ATAC-only predicted donors (4 cancers, p = 0.005).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figstyle_pub import (
    DOUBLE_COL_W,
    PAL,
    add_panel_label,
    apply_pub_style,
    save_pub_fig,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=r"e:\antigravity\melody\figures_pub\out")
    args = ap.parse_args()

    apply_pub_style()
    fig = plt.figure(figsize=(DOUBLE_COL_W, 4.75))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], width_ratios=[1.05, 1.05], hspace=0.44, wspace=0.38)

    # ------------------------------------------------------------------
    # Panel a: Task-Stratified Strict 5-Fold OOF Downstream Utility (n = 339)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    metrics_a = [
        "DMC top-1% sign (18 cohorts)",
        "Pan-cancer KMeans NMI (k=23)",
        "Pan-cancer KMeans ARI (k=23)",
        "Coarse TME: Epithelial/tumour",
        "Coarse TME: Stromal (8 types)",
        "DMC median Pearson Δβ",
        "Coarse TME: Total immune (5)",
        "Fine deconv: 39 cell types",
    ]
    vals_a = [0.933, 0.830, 0.652, 0.648, 0.559, 0.529, 0.496, 0.392]
    cols_a = [
        PAL["teal"], PAL["teal"], PAL["teal"],
        PAL["blue"], PAL["blue"], PAL["teal"], PAL["blue"],
        PAL["amber"],
    ]
    tags_a = ["93.3%", "0.830", "0.652", "r = 0.648", "r = 0.559", "r = 0.529", "r = 0.496", "r = 0.392"]

    ya = np.arange(len(metrics_a))
    ax_a.barh(ya, vals_a, color=cols_a, height=0.64, zorder=3)
    for i, (v, t, c) in enumerate(zip(vals_a, tags_a, cols_a)):
        ax_a.text(v + 0.018, i, t, va="center", ha="left", fontsize=4.8, fontweight="bold", color=c)

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(metrics_a, fontsize=4.9)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.0, 1.16)
    ax_a.set_xlabel("Strict 5-fold OOF score (n = 339 measured donors)")
    ax_a.set_title("Task-stratified OOF downstream utility", loc="left", pad=6)
    ax_a.grid(axis="x", linestyle=":", linewidth=0.45, color=PAL["border"], zorder=0)
    ax_a.set_axisbelow(True)
    add_panel_label(ax_a, "a", dx=-0.42, dy=1.05)

    # ------------------------------------------------------------------
    # Panel b: Survival Stratification Forest Plot (200 donors, 77 events)
    # Measured 450K -> Strict OOF -> Random-score null (500 perms)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    arms_b = [
        "Measured 450K\n(reference truth)",
        "Strict OOF 5ch\n(exploratory)",
        "Random-score null\n(500 perms)",
    ]
    hrs = [0.590, 0.798, 1.016]
    lo_ci = [0.360, 0.558, 0.754]
    hi_ci = [0.964, 1.142, 1.336]
    pvals = [
        "0.590 (0.36–0.96)\nP = 0.035",
        "0.798 (0.56–1.14)\nP = 0.218 (n.s.)",
        "1.016 (0.75–1.34)\nnull P = 0.116",
    ]
    cols_b = [PAL["teal"], PAL["amber"], PAL["grey"]]
    yb = np.arange(len(arms_b))

    ax_b.axvline(1.0, color=PAL["ink"], linestyle="--", linewidth=0.8, zorder=1)
    ax_b.axvspan(0.25, 1.0, color=PAL["teal_light"], alpha=0.18, zorder=0)
    for i, (hr, lo, hi, pt, c) in enumerate(zip(hrs, lo_ci, hi_ci, pvals, cols_b)):
        ax_b.errorbar(
            hr, i, xerr=[[hr - lo], [hi - hr]],
            fmt="D" if i < 2 else "o", color=c, markersize=4.2,
            elinewidth=1.3, capsize=2.2, zorder=4,
        )
        ax_b.text(max(hi + 0.04, 1.04), i, pt, va="center", ha="left", fontsize=4.6, fontweight="bold", color=c)

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(arms_b, fontsize=5.1)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.28, 1.98)
    ax_b.set_ylim(2.55, -0.55)
    ax_b.set_xlabel("Hazard ratio per SD (95% CI; n = 200, 77 events)")
    ax_b.set_title("Survival boundary audit: directional, n.s.", loc="left", pad=6)
    ax_b.grid(axis="x", linestyle=":", linewidth=0.45, color=PAL["border"], zorder=0)
    add_panel_label(ax_b, "b", dx=-0.34, dy=1.05)

    # ------------------------------------------------------------------
    # Panel c: Predicted-Only RNA-seq Orthogonal Validation (Median r)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    cancers = ["BRCA\n(n = 31)", "COAD\n(n = 15)", "SKCM\n(n = 9)", "UCEC\n(n = 7)"]
    med_r = [-0.209, -0.214, -0.217, -0.250]
    neg_frac = [79.9, 74.9, 67.4, 68.3]
    xc = np.arange(len(cancers))

    ax_c.axhline(0.0, color=PAL["ink"], linewidth=0.7, zorder=1)
    ax_c.bar(xc, med_r, width=0.52, color=PAL["blue"], zorder=3)
    for i, r in enumerate(med_r):
        ax_c.text(i, r - 0.012, f"{r:.3f}\n(p=0.005*)", ha="center", va="top",
                  fontsize=4.9, fontweight="bold", color=PAL["blue"])

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cancers, fontsize=5.6)
    ax_c.set_ylim(-0.33, 0.03)
    ax_c.set_ylabel("Median promoter β vs. RNA-seq r")
    ax_c.set_title("Predicted-only RNA-seq consistency (62/65 donors)", loc="left", pad=6)
    ax_c.grid(axis="y", linestyle=":", linewidth=0.45, color=PAL["border"], zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.text(
        0.02, 0.04,
        "* 200 patient-label permutations (lowest attainable p = 1/201);\n  CHOL (n = 3) lacked paired RNA-seq.",
        transform=ax_c.transAxes, ha="left", va="bottom", fontsize=4.7, color=PAL["muted"],
    )
    add_panel_label(ax_c, "c", dx=-0.20, dy=1.05)

    # ------------------------------------------------------------------
    # Panel d: Fraction of Genes with Negative Promoter-Expression r
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    genes_n = ["16,767", "16,384", "16,382", "16,509"]
    ax_d.axhline(50.0, color=PAL["muted"], linestyle="--", linewidth=0.75, zorder=1)
    ax_d.text(3.32, 50.0, "50%\nnull", ha="left", va="center", fontsize=4.8, color=PAL["muted"], zorder=10)

    ax_d.bar(xc, neg_frac, width=0.52, color=PAL["teal"], zorder=3)
    for i, (nf, gn) in enumerate(zip(neg_frac, genes_n)):
        ax_d.text(i, nf + 1.5, f"{nf:.1f}%\n({gn} g)", ha="center", va="bottom",
                  fontsize=4.9, fontweight="bold", color=PAL["teal"])

    ax_d.set_xticks(xc)
    ax_d.set_xticklabels(cancers, fontsize=5.6)
    ax_d.set_xlim(-0.55, 3.85)
    ax_d.set_ylim(0, 96)
    ax_d.set_ylabel("Genes with negative correlation (%)")
    ax_d.set_title("Concordant promoter repression across genes", loc="left", pad=6)
    ax_d.grid(axis="y", linestyle=":", linewidth=0.45, color=PAL["border"], zorder=0)
    ax_d.set_axisbelow(True)
    add_panel_label(ax_d, "d", dx=-0.20, dy=1.05)

    out = save_pub_fig(fig, Path(args.out_dir), "Fig6_Downstream_OOF_RNAseq_v2")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
