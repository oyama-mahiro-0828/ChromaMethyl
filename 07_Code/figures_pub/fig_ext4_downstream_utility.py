#!/usr/bin/env python3
"""Supplementary Figure 8 (Nature Methods Style):
Row 1: Equal-input local baselines (dumbbell), Fold-0 capacity ablation, Pan-cancer vs. subtype clustering.
Row 2: 18-cohort DMC concordance (lollipop), Top-1% DMC directional sign agreement,
       and 39-cell-type deconvolution performance across 339 OOF donors.
"""

from __future__ import annotations

import argparse
import json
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
    ap.add_argument("--dmc-json", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\downstream_dmc.json")
    ap.add_argument("--deconv-json", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\downstream_deconvolution.json")
    ap.add_argument("--out-dir", default=r"e:\antigravity\melody\figures_pub\out")
    args = ap.parse_args()

    apply_pub_style()
    dmc = json.loads(Path(args.dmc_json).read_text(encoding="utf-8"))
    deconv = json.loads(Path(args.deconv_json).read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(DOUBLE_COL_W, 4.80))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.12, 1.02, 1.12], hspace=0.46, wspace=0.68)

    # ── Panel a: Equal-input local baselines (paired dumbbell: Ref-site Sp vs 39-type deconv r) ──
    ax_a = fig.add_subplot(gs[0, 0])
    models = ["ChromaMethyl + cal.", "Per-CpG Ridge (ID)", "ChromaMethyl OOF", "Global HistGBM", "Global Ridge"]
    ref_sp = [0.586, 0.592, 0.440, 0.450, 0.371]
    dec_r = [0.443, 0.425, 0.392, 0.358, 0.351]
    ya = np.arange(len(models))
    for i, (sp_v, dc_v) in enumerate(zip(ref_sp, dec_r)):
        ax_a.plot([dc_v, sp_v], [i, i], color="#CBD5E1", lw=1.3, zorder=2)
        ax_a.scatter([sp_v], [i], s=28, color=PAL["blue"], edgecolor=PAL["white"], lw=0.6, zorder=4,
                     label="Ref-site Sp" if i == 0 else None)
        ax_a.scatter([dc_v], [i], s=26, marker="D", color=PAL["teal"], edgecolor=PAL["white"], lw=0.6, zorder=4,
                     label="39-type deconv r" if i == 0 else None)
        ax_a.text(sp_v + 0.012, i, f"{sp_v:.3f}", va="center", ha="left", fontsize=4.1, color=PAL["blue_dark"])
        ax_a.text(dc_v - 0.012, i, f"{dc_v:.3f}", va="center", ha="right", fontsize=4.1, color=PAL["teal_dark"])
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(models, fontsize=4.6)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.26, 0.67)
    ax_a.xaxis.grid(True, lw=0.40, color="#EEF2F6", zorder=0)
    ax_a.set_xlabel("Strict 5-fold OOF score (5,000 ref CpGs)")
    ax_a.set_title("Equal-input local baselines", loc="left", pad=5)
    ax_a.legend(loc="lower right", fontsize=4.1, frameon=False, handletextpad=0.3)

    # ── Panel b: Fold-0 Capacity Ablation ──
    ax_b = fig.add_subplot(gs[0, 1])
    metrics_b = ["Global\nmacro Sp", "Coarse\nimmune r", "Fine 39-type\ndeconv r"]
    d128_v, d256_v = [0.8405, 0.540, 0.420], [0.8434, 0.543, 0.414]
    xb, wb = np.arange(3), 0.32
    ax_b.bar(xb - wb / 2, d128_v, width=wb, color=PAL["grey"], edgecolor="none", label="d128 (1.19M)", zorder=3)
    ax_b.bar(xb + wb / 2, d256_v, width=wb, color=PAL["blue"], edgecolor="none", label="d256 (4.5M)", zorder=3)
    for i, (v1, v2) in enumerate(zip(d128_v, d256_v)):
        ax_b.text(i - wb * 0.22, v1 + 0.015, f"{v1:.3f}", ha="right", va="bottom", fontsize=3.9, color=PAL["muted"])
        ax_b.text(i + wb * 0.22, v2 + 0.015, f"{v2:.3f}", ha="left", va="bottom", fontsize=3.9, color=PAL["blue_dark"])
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(metrics_b, fontsize=4.6)
    ax_b.set_xlim(-0.68, 2.68)
    ax_b.set_ylim(0.0, 1.00)
    ax_b.yaxis.grid(True, lw=0.40, color="#EEF2F6", zorder=0)
    ax_b.set_ylabel("Fold-0 held-out correlation")
    ax_b.set_title("Capacity ablation (fold 0)", loc="left", pad=5)
    ax_b.legend(loc="upper right", fontsize=4.2, frameon=False)

    # ── Panel c: Centroid Smoothing vs Subtypes ──
    ax_c = fig.add_subplot(gs[0, 2])
    clust_lbls = ["Pan-cancer NMI (k=23)", "Pan-cancer ARI (k=23)", "Within-LGG ARI", "Within-GBM ARI", "Within-COAD ARI"]
    oof_c = [0.830, 0.652, 0.307, 0.000, -0.008]
    ref_c = [0.651, 0.347, np.nan, np.nan, np.nan]
    yc, hc = np.arange(5), 0.34
    for i, (ov, rv) in enumerate(zip(oof_c, ref_c)):
        col = PAL["blue"] if i < 2 else PAL["coral"]
        if np.isfinite(rv):
            ax_c.barh(i - hc / 2, ov, height=hc, color=col, edgecolor="none", zorder=3, label="Strict 5-fold OOF" if i == 0 else None)
            ax_c.barh(i + hc / 2, rv, height=hc, color=PAL["grey"], edgecolor="none", zorder=3, label="Measured 450K" if i == 0 else None)
            ax_c.text(ov + 0.018, i - hc / 2, f"{ov:.3f}", va="center", ha="left", fontsize=4.3, color=PAL["blue_dark"])
            ax_c.text(rv + 0.018, i + hc / 2, f"{rv:.3f}", va="center", ha="left", fontsize=4.3, color=PAL["muted"])
        else:
            ax_c.barh(i, ov, height=hc * 1.05, color=col, edgecolor="none", zorder=3, label="Within-cancer OOF" if i == 2 else None)
            ax_c.text(max(ov, 0.0) + 0.018, i, f"{ov:.3f}", va="center", ha="left", fontsize=4.3, color=PAL["ink"])
    ax_c.axvline(0.0, color=PAL["spine"], lw=0.50, zorder=2)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(clust_lbls, fontsize=4.6)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-0.08, 1.00)
    ax_c.xaxis.grid(True, lw=0.40, color="#EEF2F6", zorder=0)
    ax_c.set_xlabel("Unsupervised clustering (ARI / NMI)")
    ax_c.set_title("Centroid smoothing vs. subtypes", loc="left", pad=5)
    ax_c.legend(loc="lower right", fontsize=4.1, frameon=False)

    # ── Panel d: 18-cohort DMC concordance (lollipop) ──
    ax_d = fig.add_subplot(gs[1, 0])
    cohorts = sorted(dmc["cohorts"], key=lambda x: x["spearman_d"], reverse=True)
    yd = np.arange(len(cohorts))
    sp_d = [c["spearman_d"] for c in cohorts]
    pe_d = [c["pearson_d"] for c in cohorts]
    ax_d.hlines(yd, 0.0, sp_d, color="#93C5FD", lw=1.0, zorder=2)
    ax_d.scatter(sp_d, yd, s=16, color=PAL["blue"], zorder=4, label="Spearman Δβ")
    ax_d.scatter(pe_d, yd, s=12, marker="D", color=PAL["teal"], zorder=4, label="Pearson Δβ")
    ax_d.axvline(dmc["median_spearman_d"], color=PAL["blue_dark"], ls="--", lw=0.75, zorder=1)
    ax_d.text(dmc["median_spearman_d"] - 0.016, 0.3, f"med={dmc['median_spearman_d']:.3f}",
              ha="right", va="center", fontsize=4.0, color=PAL["blue_dark"])
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([c["cohort"] for c in cohorts], fontsize=4.1)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0.20, 0.78)
    ax_d.xaxis.grid(True, lw=0.40, color="#EEF2F6", zorder=0)
    ax_d.set_xlabel("Tumour-vs-normal Δβ correlation")
    ax_d.set_title("18-cohort DMC concordance", loc="left", pad=5)
    ax_d.legend(loc="lower right", fontsize=4.0, frameon=False, handletextpad=0.25)

    # ── Panel e: Top-1% DMC sign agreement vs all-CpG sign agreement ──
    ax_e = fig.add_subplot(gs[1, 1])
    s_all = [c["sign_all"] for c in cohorts]
    s_top1 = [c["sign_top1pct"] for c in cohorts]
    ns_c = [c["n"] for c in cohorts]
    ax_e.plot([0.55, 1.02], [0.55, 1.02], "--", color=PAL["border"], lw=0.7, zorder=1)
    sc_e = ax_e.scatter(s_all, s_top1, s=[14 + 1.5 * n for n in ns_c], c=[c["top1pct_overlap"] for c in cohorts],
                        cmap="YlGnBu", vmin=0.05, vmax=0.30, edgecolors=PAL["spine"], lw=0.45, zorder=3)
    for c in cohorts:
        if c["cohort"] in ("GBM", "LUAD", "BRCA"):
            if c["cohort"] == "BRCA":
                ax_e.annotate("BRCA", (c["sign_all"], c["sign_top1pct"]),
                              xytext=(c["sign_all"] + 0.024, c["sign_top1pct"] - 0.028),
                              fontsize=3.9, ha="left", va="top", color=PAL["ink"],
                              arrowprops=dict(arrowstyle="-", lw=0.45, color=PAL["muted"]))
            else:
                dx, dy = (-0.012, 0.008) if c["cohort"] == "GBM" else (0.010, -0.008)
                ax_e.text(c["sign_all"] + dx, c["sign_top1pct"] + dy, c["cohort"], fontsize=3.9,
                          ha="right" if dx < 0 else "left", va="center", color=PAL["ink"])
    cb = plt.colorbar(sc_e, ax=ax_e, fraction=0.038, pad=0.02)
    cb.ax.tick_params(labelsize=3.8)
    cb.set_label("Top-1% overlap", fontsize=4.0, labelpad=2)
    ax_e.set_xlim(0.56, 0.80)
    ax_e.set_ylim(0.70, 1.02)
    ax_e.grid(True, lw=0.40, color="#EEF2F6", zorder=0)
    ax_e.set_xlabel("All-CpG Δβ sign agreement")
    ax_e.set_ylabel("Top-1% DMC sign agreement")
    ax_e.set_title("Directional DMC accuracy (18 cohorts)", loc="left", pad=5)

    # ── Panel f: 39-cell-type deconvolution performance across 339 donors ──
    ax_f = fig.add_subplot(gs[1, 2])
    rows_dc = sorted([r for r in deconv["rows"] if r.get("pearson") is not None], key=lambda r: r["pearson"], reverse=True)
    # Show top 6 + bottom 6 cell types as diverging lollipop to stay crisp
    show_dc = rows_dc[:6] + rows_dc[-6:]
    yf = np.arange(len(show_dc))
    vals_f = [r["pearson"] for r in show_dc]
    cols_f = [PAL["blue"] if i < 6 else PAL["coral"] for i in range(len(show_dc))]
    lbls_f = [r["cell_type"].split("_", 1)[1].split("-Z")[0].replace("-", " ")[:18] for r in show_dc]
    ax_f.hlines(yf, 0.0, vals_f, color="#CBD5E1", lw=1.0, zorder=2)
    ax_f.scatter(vals_f, yf, s=20, c=cols_f, zorder=4)
    ax_f.axhline(5.5, color=PAL["border"], ls=":", lw=0.7, zorder=1)
    ax_f.axvline(deconv["median_pearson"], color=PAL["blue_dark"], ls="--", lw=0.75, zorder=1)
    ax_f.text(deconv["median_pearson"] + 0.02, 10.6, f"med r={deconv['median_pearson']:.3f}",
              fontsize=4.0, color=PAL["blue_dark"])
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels(lbls_f, fontsize=4.2)
    ax_f.invert_yaxis()
    ax_f.set_xlim(-0.05, 1.02)
    ax_f.xaxis.grid(True, lw=0.40, color="#EEF2F6", zorder=0)
    ax_f.set_xlabel("Deconvolution Pearson r (339 donors)")
    ax_f.set_title("39-type deconvolution extremes", loc="left", pad=5)

    place_aligned_panel_labels(
        fig,
        [(ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d"), (ax_e, "e"), (ax_f, "f")],
        x_pad=0.044,
        y_pad=0.016,
    )
    out = save_pub_fig(fig, Path(args.out_dir), "ExtFig4_Downstream_Utility_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
