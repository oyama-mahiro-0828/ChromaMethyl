#!/usr/bin/env python3
"""Extended Data Figure 2 (ChromaMethyl Editorial Style): External Normal Cohort Transfer,
Error Regimes, 2D Reliability Table, and 39×39 Clustered Correlation Matrix.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import squareform

from figstyle_pub import (
    CMAP_BIOPHYS_SEQ,
    CMAP_BIOPHYS_WARM,
    DOUBLE_COL_W,
    LINEAGE_PAL,
    PAL,
    add_heatmap_cell_grid,
    apply_pub_style,
    place_aligned_panel_labels,
    save_pub_fig,
    style_box_frame,
)


def _lineage_of(track: str) -> str:
    t = track.lower()
    if any(k in t for k in ("blood-", "monocyte", "granulocyte", "macrophage", "megakaryo", "erythro", "nk")):
        return "Blood / Immune"
    if any(k in t for k in ("endothel", "aorta-endothel")):
        return "Endothelial"
    if any(k in t for k in ("fibroblast", "muscle", "cardiomyocyte", "adipocyte", "osteoblast", "smooth")):
        return "Mesenchymal / Muscle"
    if any(k in t for k in ("neuron", "oligo", "astro", "brain", "pancreas", "beta", "alpha", "islet", "thyroid", "adrenal")):
        return "Neural / Endocrine"
    return "Epithelial"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--err-json", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\error_stratification.json")
    ap.add_argument("--chr89-npz", default=r"F:\ChromaMethyl_data_20261119\02_processed\v64_arrays\chr89_pred_39.npz")
    ap.add_argument("--out-dir", default=r"e:\antigravity\melody\figures_pub\out")
    args = ap.parse_args()

    apply_pub_style()
    es = json.loads(Path(args.err_json).read_text(encoding="utf-8"))
    s89, s10 = es["stratification"]["chr89"], es["stratification"]["chr10"]

    c39 = np.load(args.chr89_npz, allow_pickle=True)
    tracks39 = [str(t) for t in c39["tracks"]]
    m3_mat = np.nan_to_num(c39["pred_m3"][::20, :].astype(np.float64), nan=0.5)
    corr = np.corrcoef(m3_mat.T)
    dist = np.clip(1.0 - corr, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method="average")
    order = leaves_list(Z)
    corr_ord = corr[np.ix_(order, order)]
    lin_ord = [_lineage_of(tracks39[i]) for i in order]

    fig = plt.figure(figsize=(DOUBLE_COL_W, 5.40))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.96, 1.18], width_ratios=[1.12, 1.04], hspace=0.30, wspace=0.32)

    # Panel a: Borderless Horizontal Paired Bars (Single-profile & Paired-contrast)
    gs_a = gs[0, 0].subgridspec(2, 1, height_ratios=[0.88, 1.15], hspace=0.54)
    ax_a1, ax_a2 = fig.add_subplot(gs_a[0, 0]), fig.add_subplot(gs_a[1, 0])

    sp_coh = ["GSE110554 B cells", "GSE110554 Mono.", "BLUEPRINT AML/CLL"]
    m0_1, m3_1 = [0.770, 0.762, 0.463], [0.836, 0.820, 0.579]
    y1, h1 = np.arange(3), 0.34
    ax_a1.barh(y1 - h1 / 2, m0_1, height=h1, color=PAL["grey"], edgecolor="none", label="M0 / zero-ch", zorder=3)
    ax_a1.barh(y1 + h1 / 2, m3_1, height=h1, color=PAL["blue"], edgecolor="none", label="M3 chromatin", zorder=3)
    for i, (v0, v3) in enumerate(zip(m0_1, m3_1)):
        ax_a1.text(v3 + 0.016, i + h1 / 2, f"+{v3 - v0:.3f}", va="center", ha="left", fontsize=4.7, color=PAL["blue_dark"])
    ax_a1.set_yticks(y1); ax_a1.set_yticklabels(sp_coh, fontsize=5.0); ax_a1.invert_yaxis()
    ax_a1.set_xlim(0.0, 1.02); ax_a1.set_ylim(2.55, -0.55)
    ax_a1.set_xlabel("Single-profile Spearman", fontsize=5.2)
    ax_a1.set_title("External normal cohort transfer (7/7)", loc="left", pad=12)
    ax_a1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=4.4, frameon=False, columnspacing=0.8)

    ct_coh = ["GSE166844 B−M gene", "Zenodo Panc. α/β", "GSE166844 B−M probe", "GSE166844 G−M (28/28)"]
    m0_2, m3_2 = [0.317, 0.249, 0.187, 0.0216], [0.455, 0.346, 0.242, 0.0749]
    y2, h2 = np.arange(4), 0.34
    ax_a2.barh(y2 - h2 / 2, m0_2, height=h2, color=PAL["grey"], edgecolor="none", zorder=3)
    ax_a2.barh(y2 + h2 / 2, m3_2, height=h2, color=PAL["blue"], edgecolor="none", zorder=3)
    for i, (v0, v3) in enumerate(zip(m0_2, m3_2)):
        ax_a2.text(v3 + 0.014, i + h2 / 2, f"+{v3 - v0:.3f}", va="center", ha="left", fontsize=4.7, color=PAL["blue_dark"])
    ax_a2.set_yticks(y2); ax_a2.set_yticklabels(ct_coh, fontsize=5.0); ax_a2.invert_yaxis()
    ax_a2.set_xlim(0.0, 0.58); ax_a2.set_ylim(3.55, -0.55)
    ax_a2.set_xlabel("Paired-contrast Spearman", fontsize=5.2)

    # Panel b: Error Regimes (Pure white interior — removed green shaded zone!)
    ax_b = fig.add_subplot(gs[0, 1])
    mq_list, cq_list = s89["mean_methylation_quintile"], s89["cpg_density_quintile"]
    x_q = np.arange(len(mq_list))
    mq_mae = [d["M3"]["MAE"] for d in mq_list]
    cq_mae = [d["M3"]["MAE"] for d in cq_list]
    mq_m0 = [d["M0"]["MAE"] for d in mq_list]
    ax_b.axhline(0.135, color=PAL["border"], ls="--", lw=0.60, zorder=1)
    ax_b.plot(x_q, mq_m0, marker="^", color=PAL["slate"], lw=0.85, ls=":", markersize=3.2, label="M0 meth. quintile", zorder=2)
    ax_b.plot(x_q, mq_mae, marker="o", color=PAL["blue"], lw=1.15, ls="-", markersize=3.5, label="M3 meth. quintile (Q1→Q5)", zorder=4)
    ax_b.plot(x_q, cq_mae, marker="s", color=PAL["teal"], lw=1.05, ls="--", markersize=3.3,
              markerfacecolor=PAL["white"], markeredgewidth=0.75, label="M3 CpG density (sparse→dense)", zorder=4)
    ax_b.text(1.70, 0.118, "MAE = 0.135 (abs. β threshold)", ha="center", va="top", fontsize=4.3, color=PAL["muted"])
    ax_b.annotate("Intermediate β:\nranking / banded", xy=(2.05, mq_mae[2]), xytext=(3.48, 0.194),
                  ha="center", va="center", fontsize=4.7, color=PAL["ink"],
                  arrowprops=dict(arrowstyle="->", lw=0.55, color=PAL["muted"], mutation_scale=6.0), zorder=5)
    ax_b.set_xticks(x_q); ax_b.set_xticklabels([d["level"] for d in mq_list], fontsize=5.3)
    ax_b.set_xlim(-0.3, 4.35); ax_b.set_ylim(0.068, 0.285)
    ax_b.set_xlabel("Stratification quintile (chr8/9)")
    ax_b.set_ylabel("Mean absolute error (MAE)")
    ax_b.set_title("Error regimes by methylation and CpG density", loc="left", pad=5)
    ax_b.legend(loc="upper right", fontsize=4.7, frameon=False)

    # Panel c: 2D Stratified Reliability Heatmap (Airy steel-blue + white cell dividers)
    ax_c = fig.add_subplot(gs[1, 0])
    rows_meta = []
    for d in s89["chromatin_class"]:
        rows_meta.append((f"Chrom: {d['level'].replace('_', ' ')}", "chromatin_class", d["level"]))
    for d in s89["tss_distance_bin"][1:4]:
        rows_meta.append((f"TSS: {d['level']}", "tss_distance_bin", d["level"]))
    for d in [s89["mean_methylation_quintile"][0], s89["mean_methylation_quintile"][2], s89["mean_methylation_quintile"][4]]:
        rows_meta.append((f"Meth: {d['level']}", "mean_methylation_quintile", d["level"]))

    def _lookup(strat, grp, lvl):
        for item in strat[grp]:
            if item["level"] == lvl:
                return item["M3"]["Spearman"], item["M3"]["MAE"]
        return np.nan, np.nan

    hmat = np.zeros((len(rows_meta), 4))
    for i, (_, grp, lvl) in enumerate(rows_meta):
        sp89, mae89 = _lookup(s89, grp, lvl)
        sp10, mae10 = _lookup(s10, grp, lvl)
        hmat[i] = [sp89, sp10, mae89, mae10]

    hnorm = np.zeros_like(hmat)
    for j in (0, 1):
        hnorm[:, j] = np.clip((hmat[:, j] - 0.55) / 0.35, 0, 1)
    for j in (2, 3):
        hnorm[:, j] = np.clip((hmat[:, j] - 0.08) / 0.14, 0, 1)

    n_rc = len(rows_meta)
    ax_c.imshow(hnorm[:, :2], cmap=CMAP_BIOPHYS_SEQ, vmin=-0.10, vmax=1.18, aspect="auto",
                extent=[-0.5, 1.5, n_rc - 0.5, -0.5])
    ax_c.imshow(hnorm[:, 2:], cmap=CMAP_BIOPHYS_WARM, vmin=-0.10, vmax=1.18, aspect="auto",
                extent=[1.5, 3.5, n_rc - 0.5, -0.5])
    ax_c.axvline(1.5, color=PAL["white"], lw=1.2, zorder=4)
    for i in range(n_rc):
        for j in range(4):
            v = hmat[i, j]
            txt = "—" if np.isnan(v) else (f"{v:.3f}" if j >= 2 else f"{v:.2f}")
            ax_c.text(j, i, txt, ha="center", va="center", fontsize=4.8,
                      color=PAL["white"] if hnorm[i, j] > 0.68 else PAL["ink"])
        regime = "Abs. β" if hmat[i, 2] <= 0.135 else "Rank"
        ax_c.text(3.62, i, regime, ha="left", va="center", fontsize=4.7,
                  color=PAL["blue_dark"] if regime == "Abs. β" else PAL["coral_dark"])
    add_heatmap_cell_grid(ax_c, n_rc, 4, lw=0.45)
    ax_c.axhline(len(s89["chromatin_class"]) - 0.5, color=PAL["white"], lw=1.2)
    ax_c.axhline(len(s89["chromatin_class"]) + 2.5, color=PAL["white"], lw=1.2)
    ax_c.set_xticks([0, 1, 2, 3]); ax_c.set_xticklabels(["chr8/9\nSp", "chr10\nSp", "chr8/9\nMAE", "chr10\nMAE"], fontsize=5.0)
    ax_c.set_yticks(np.arange(n_rc)); ax_c.set_yticklabels([r[0] for r in rows_meta], fontsize=4.9)
    ax_c.set_xlim(-0.5, 4.42); ax_c.set_ylim(n_rc - 0.5, -0.5)
    ax_c.spines["right"].set_visible(False)
    ax_c.set_xlabel("Blue = higher Sp (↑) | Coral = higher MAE (↓)", fontsize=4.6, color=PAL["muted"])
    ax_c.set_title("Stratified reliability and readout regime", loc="left", pad=5)

    # Panel d: 39×39 Clustered Correlation Matrix + Hierarchical Dendrogram
    gs_d = gs[1, 1].subgridspec(1, 3, width_ratios=[0.20, 0.06, 1.0], wspace=0.04)
    ax_dend, ax_bar, ax_d = fig.add_subplot(gs_d[0, 0]), fig.add_subplot(gs_d[0, 1]), fig.add_subplot(gs_d[0, 2])
    dendrogram(Z, ax=ax_dend, orientation="left", no_labels=True, color_threshold=0, above_threshold_color=PAL["spine"])
    ax_dend.invert_yaxis()
    ax_dend.set_xticks([]); ax_dend.set_yticks([])
    for sp in ax_dend.spines.values():
        sp.set_visible(False)
    for ln in ax_dend.collections:
        ln.set_linewidth(0.55)
    lin_rgb = np.array([plt.matplotlib.colors.to_rgb(LINEAGE_PAL[l]) for l in lin_ord])[:, None, :]
    ax_bar.imshow(lin_rgb, aspect="auto")
    ax_bar.set_xticks([]); ax_bar.set_yticks([])
    for sp in ax_bar.spines.values():
        sp.set_visible(False)

    im = ax_d.imshow(corr_ord, cmap=CMAP_BIOPHYS_SEQ, vmin=0.55, vmax=1.0, aspect="auto")
    ax_d.set_xticks([0, 9, 19, 29, 38]); ax_d.set_xticklabels(["1", "10", "20", "30", "39"], fontsize=4.9)
    ax_d.set_yticks([])
    style_box_frame(ax_d, color="#D4D9DF", lw=0.40)
    ax_d.set_xlabel("39 cell-type tracks (hierarchically clustered)")
    ax_d.set_title("39-track methylome correlation matrix", loc="left", pad=5)
    cbar = fig.colorbar(im, ax=ax_d, fraction=0.05, pad=0.04, aspect=20)
    cbar.set_label("Pearson r", fontsize=5.0)
    cbar.ax.tick_params(labelsize=4.7, length=1.5, width=0.4)
    cbar.outline.set_linewidth(0.4)

    handles = [plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=col, markersize=4.2, label=k.split(" /")[0])
               for k, col in LINEAGE_PAL.items()]
    ax_d.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=3, fontsize=4.7,
                handletextpad=0.35, columnspacing=1.0, labelspacing=0.34, frameon=False)

    place_aligned_panel_labels(fig, [(ax_a1, "a"), (ax_b, "b"), (ax_c, "c"), (ax_dend, "d")], x_pad=0.045, y_pad=0.012)
    out = save_pub_fig(fig, Path(args.out_dir), "ExtFig2_External_Reliability_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
