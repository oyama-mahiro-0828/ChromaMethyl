#!/usr/bin/env python3
"""Figure 2 (ChromaMethyl Editorial Style): Normal 39-Track Ablation, CpG ROC,
2D Density, Lineage PCA, Reference Benchmark, Multi-Split Transfer, UpSet Recovery & 8-Lineage ROCs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy.stats import spearmanr, wilcoxon
from sklearn.decomposition import PCA
from sklearn.metrics import auc, roc_curve

from figstyle_pub import (
    CMAP_BIOPHYS_SEQ,
    DOUBLE_COL_W,
    LINEAGE_PAL,
    PAL,
    apply_pub_style,
    draw_ChromaMethyl_radar,
    draw_raincloud,
    draw_stat_bracket,
    get_ChromaMethyl_radar_palette,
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
    ap.add_argument("--paired-npz", default=r"F:\ChromaMethyl_data_20261119\02_processed\v64_arrays\paired_dev_v1.npz")
    ap.add_argument("--chr89-npz", default=r"F:\ChromaMethyl_data_20261119\02_processed\v64_arrays\chr89_pred_39.npz")
    ap.add_argument("--out-dir", default=r"e:\antigravity\melody\figures_pub\out")
    args = ap.parse_args()

    apply_pub_style()

    pv = np.load(args.paired_npz, allow_pickle=True)
    obs = pv["observed"]
    val = pv["valid"].astype(bool)
    preds = pv["predictions"]

    sp_arms = [[] for _ in range(4)]
    for j in range(obs.shape[1]):
        m = val[:, j] & np.isfinite(obs[:, j])
        y = obs[m, j]
        for k in range(4):
            sp_arms[k].append(spearmanr(y, preds[k, m, j]).statistic)
    sp_arms = [np.asarray(x) for x in sp_arms]
    n_imp = int(np.sum(sp_arms[3] > sp_arms[0]))
    _, w_p = wilcoxon(sp_arms[3], sp_arms[0])

    fig = plt.figure(figsize=(DOUBLE_COL_W + 0.50, 9.75))
    gs = fig.add_gridspec(4, 3, height_ratios=[0.96, 0.96, 0.98, 0.96], width_ratios=[1.12, 1.02, 1.06], hspace=0.62, wspace=0.56)

    # Panel a: 39-Track Ablation (clean ChromaMethyl light-weight raincloud)
    ax_a = fig.add_subplot(gs[0, 0])
    arm_labels = ["DNA-\nonly", "+ATAC", "+H3K27ac", "+4 marks\n(dev)"]
    arm_cols = [PAL["slate"], PAL["amber"], PAL["sky"], PAL["blue"]]
    positions = [0.0, 1.0, 2.0, 3.0]
    draw_raincloud(ax_a, sp_arms, positions, arm_cols, width=0.32, point_size=6.5)
    meds = [float(np.median(a)) for a in sp_arms]
    ax_a.plot(positions, meds, color=PAL["muted"], lw=0.65, ls="--", alpha=0.65, zorder=2)

    p_txt = f"{n_imp}/39 tracks (P = {w_p:.1e})" if w_p > 0 else f"{n_imp}/39 tracks (P < 1e-11)"
    draw_stat_bracket(ax_a, 0.0, 3.0, max(sp_arms[3].max(), 0.785) + 0.015, 0.012, p_txt, fontsize=4.8)
    for pos, arr in zip(positions, sp_arms):
        ax_a.text(pos, np.min(arr) - 0.020, f"{np.mean(arr):.3f}", ha="center", va="top", fontsize=4.8, color=PAL["ink"])

    ax_a.set_xticks(positions)
    ax_a.set_xticklabels(arm_labels, fontsize=5.2)
    ax_a.set_xlim(-0.55, 3.58)
    ax_a.set_ylim(0.51, 0.875)
    ax_a.set_ylabel("Per-track Spearman (n = 39, chr10)")
    ax_a.set_title("Normal 39-track ablation (chr10)", loc="left", pad=5)

    # Panel b: CpG-Resolution ROC Curves (ChromaMethyl Fig 2A 4-spine frame + crimson hero)
    ax_b = fig.add_subplot(gs[0, 1])
    m_all = val & np.isfinite(obs) & np.isfinite(preds[0]) & np.isfinite(preds[3])
    y_bin = (obs[m_all][::6] >= 0.5).astype(int)
    roc_specs = [
        ("DNA + 4 marks", preds[3][m_all][::6], PAL["coral"], 1.20, "-"),
        ("DNA + H3K27ac", preds[2][m_all][::6], PAL["blue"], 0.90, "-"),
        ("DNA + ATAC", preds[1][m_all][::6], PAL["amber"], 0.90, "-"),
        ("DNA-only", preds[0][m_all][::6], PAL["slate"], 0.85, "--"),
    ]
    roc_data = []
    for lbl, sc_v, col, lw, ls in roc_specs:
        fpr, tpr, _ = roc_curve(y_bin, sc_v)
        av = auc(fpr, tpr)
        roc_data.append((lbl, fpr, tpr, av, col, lw, ls))
        ax_b.plot(fpr, tpr, color=col, lw=lw, ls=ls, label=f"{lbl} ({av:.3f})")

    ax_b.plot([0, 1], [0, 1], color=PAL["border"], lw=0.55, ls="--")
    ax_b.set_xlim(-0.02, 1.02)
    ax_b.set_ylim(-0.02, 1.02)
    ax_b.set_xlabel("False positive rate")
    ax_b.set_ylabel("True positive rate")
    ax_b.set_title("Genome-wide methylation ROC", loc="left", pad=5)
    style_box_frame(ax_b)
    ax_b.legend(loc="lower right", fontsize=4.8, handlelength=1.1)

    ax_ins = ax_b.inset_axes([0.44, 0.38, 0.50, 0.42])
    for _, fpr, tpr, _, col, lw, ls in roc_data:
        ax_ins.plot(fpr, tpr, color=col, lw=lw * 0.85, ls=ls)
    ax_ins.set_xlim(0.0, 0.25)
    ax_ins.set_ylim(0.70, 0.98)
    ax_ins.set_xticks([0.0, 0.2])
    ax_ins.set_yticks([0.75, 0.95])
    ax_ins.tick_params(labelsize=4.7, length=1.6, pad=1.3)
    style_box_frame(ax_ins)

    # Panel c: 2D Predicted vs Observed Density (Clean steel-blue sequential, no boxed pill)
    ax_c = fig.add_subplot(gs[0, 2])
    rng = np.random.default_rng(123)
    idx_sub = rng.choice(np.sum(m_all), size=min(80000, int(np.sum(m_all))), replace=False)
    y_sub = np.clip(obs[m_all][idx_sub], 0.0, 1.0)
    p3_sub = np.clip(preds[3][m_all][idx_sub], 0.0, 1.0)

    h2d = ax_c.hist2d(y_sub, p3_sub, bins=38, range=[[0, 1], [0, 1]],
                      cmap=CMAP_BIOPHYS_SEQ, norm=LogNorm(vmin=1), cmin=1, zorder=2)
    ax_c.plot([0, 1], [0, 1], color=PAL["muted"], lw=0.65, ls="--", alpha=0.70, zorder=4)
    sp_2d = float(spearmanr(y_sub, p3_sub).statistic)
    mae_2d = float(np.mean(np.abs(y_sub - p3_sub)))
    ax_c.text(0.05, 0.94, f"ρ = {sp_2d:.3f}\nMAE = {mae_2d:.3f}",
              transform=ax_c.transAxes, ha="left", va="top", fontsize=4.9, color=PAL["ink"], zorder=5)
    cbar_c = fig.colorbar(h2d[3], ax=ax_c, fraction=0.046, pad=0.03)
    cbar_c.set_label("CpGs", fontsize=4.7)
    cbar_c.ax.tick_params(labelsize=4.4, length=1.5, width=0.4)
    cbar_c.outline.set_linewidth(0.4)
    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(0.0, 1.0)
    ax_c.set_xticks([0.0, 0.5, 1.0])
    ax_c.set_yticks([0.0, 0.5, 1.0])
    ax_c.set_xlabel("Observed CpG β")
    ax_c.set_ylabel("Predicted β (DNA + 4 marks)")
    ax_c.set_title("Predicted vs. observed density", loc="left", pad=5)
    style_box_frame(ax_c)

    # Panel d: M0 vs M3 Lineage PCA (borderless stat text, spaced legend)
    gs_d = gs[1, 0].subgridspec(1, 2, wspace=0.14)
    ax_d0 = fig.add_subplot(gs_d[0, 0])
    ax_d1 = fig.add_subplot(gs_d[0, 1])

    tracks_pv = [str(t) for t in pv["track_names"]]
    lin_pv = [_lineage_of(t) for t in tracks_pv]
    val_all = val.all(axis=1)
    m0_err = np.mean((preds[0, val_all] - obs[val_all]) ** 2, axis=1)
    m3_err = np.mean((preds[3, val_all] - obs[val_all]) ** 2, axis=1)
    top_g = (m0_err - m3_err) >= np.percentile(m0_err - m3_err, 90)

    X_o = obs[val_all][top_g].T.astype(np.float32)
    X_0 = preds[0, val_all][top_g].T.astype(np.float32)
    X_3 = preds[3, val_all][top_g].T.astype(np.float32)
    iu = np.triu_indices(len(tracks_pv), 1)
    co = np.corrcoef(X_o)[iu]
    mantel_m0 = spearmanr(co, np.corrcoef(X_0)[iu]).statistic
    mantel_m3 = spearmanr(co, np.corrcoef(X_3)[iu]).statistic

    pca_m0 = PCA(n_components=2, random_state=0).fit(X_0)
    pca_m3 = PCA(n_components=2, random_state=0).fit(X_3)
    z_m0 = pca_m0.transform(X_0)
    z_m3 = pca_m3.transform(X_3)

    for ax_sub, z_mat, pca_obj, sub_lbl, m_val, lbl_col in [
        (ax_d0, z_m0, pca_m0, "M0 (DNA-only)", mantel_m0, PAL["muted"]),
        (ax_d1, z_m3, pca_m3, "M3 (+4 marks)", mantel_m3, PAL["blue_dark"]),
    ]:
        for lin, col in LINEAGE_PAL.items():
            mask_l = [i for i, l in enumerate(lin_pv) if l == lin]
            if mask_l:
                ax_sub.scatter(z_mat[mask_l, 0], z_mat[mask_l, 1], s=11, color=col,
                               edgecolors="none", alpha=0.88, zorder=4)
        ymin, ymax = z_mat[:, 1].min(), z_mat[:, 1].max()
        yr = max(ymax - ymin, 1e-3)
        ax_sub.set_ylim(ymin - 0.32 * yr, ymax + 0.32 * yr)
        xmin, xmax = z_mat[:, 0].min(), z_mat[:, 0].max()
        xr = max(xmax - xmin, 1e-3)
        ax_sub.set_xlim(xmin - 0.14 * xr, xmax + 0.14 * xr)
        ax_sub.text(0.50, 0.96, sub_lbl, transform=ax_sub.transAxes, ha="center", va="top", fontsize=4.6, color=lbl_col)
        ax_sub.text(0.50, 0.04, f"Obs ρ = {m_val:.3f}", transform=ax_sub.transAxes, ha="center", va="bottom",
                    fontsize=4.6, color=lbl_col)
        ax_sub.set_xticks([])
        ax_sub.set_yticks([])
        ev1 = pca_obj.explained_variance_ratio_[0] * 100.0
        ax_sub.set_xlabel(f"PC1 ({ev1:.1f}%)", fontsize=4.7, labelpad=2)
        style_box_frame(ax_sub)
    ax_d0.set_ylabel(f"PC2 ({pca_m0.explained_variance_ratio_[1]*100:.1f}%)", fontsize=4.7, labelpad=2)
    ax_d0.set_title("Lineage embedding geometry", loc="left", pad=5)
    lin_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=col, markeredgecolor="none",
                   markersize=3.6, label=lin.split(" /")[0])
        for lin, col in LINEAGE_PAL.items()
    ]
    ax_d0.legend(handles=lin_handles, loc="upper left", bbox_to_anchor=(-0.05, -0.11),
                 ncol=3, fontsize=4.1, frameon=False, handletextpad=0.22, columnspacing=0.75, labelspacing=0.20)
    ax_d = ax_d0

    # Panel e: Reference-Panel Benchmark (Borderless flat bars, hero-only highlight)
    ax_e = fig.add_subplot(gs[1, 1])
    models = [
        ("ChromaMethyl (1.54M)", 0.7603, PAL["blue"]),
        ("M3 seed rep. (1.54M)", 0.7591, PAL["sky"]),
        ("Melody rel. (40.3M)", 0.7238, PAL["amber"]),
        ("M0 matched (1.54M)", 0.6965, PAL["grey"]),
        ("Melody 300k (40.3M)", 0.6954, PAL["grey"]),
        ("CpGenie (short)", 0.5896, PAL["grey"]),
        ("INTERACT (short)", 0.5579, PAL["grey"]),
        ("iDNA-ABT (41 bp)", 0.3842, PAL["grey"]),
    ]
    ye = np.arange(len(models))
    ax_e.barh(ye, [m[1] for m in models], height=0.60, color=[m[2] for m in models], edgecolor="none", zorder=3)
    for i in (0, 2, 3):
        val_s = models[i][1]
        ax_e.text(val_s + 0.015, i, f"{val_s:.3f}", va="center", ha="left", fontsize=4.8,
                  color=PAL["blue_dark"] if i == 0 else PAL["muted"])
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([m[0] for m in models], fontsize=4.9)
    ax_e.invert_yaxis()
    ax_e.set_xlim(0.0, 0.90)
    ax_e.set_xlabel("chr8/9 macro Spearman (39 tracks)")
    ax_e.set_title("Reference-panel benchmark (chr8/9)", loc="left", pad=5)

    # Panel f: Multi-Split M3 vs M0 (Borderless flat bars)
    ax_f = fig.add_subplot(gs[1, 2])
    splits = ["chr8/9\n(35 vs 18)", "chr10\n(27 vs 10)", "Full tiling\n(15 vs 0)", "chr5 held-out\n(39/39)", "8→1 held-out\n(11/11)"]
    m3_sp = [0.7585, 0.7333, 0.6763, 0.7701, 0.6529]
    m0_sp = [0.6965, 0.6713, 0.5756, 0.7173, 0.6102]
    yf = np.arange(len(splits))
    hf = 0.34
    ax_f.barh(yf - hf / 2, m0_sp, height=hf, color=PAL["grey"], edgecolor="none", label="M0 / zero-chrom", zorder=3)
    ax_f.barh(yf + hf / 2, m3_sp, height=hf, color=PAL["blue"], edgecolor="none", label="M3 chromatin", zorder=3)
    for i, (v0, v3) in enumerate(zip(m0_sp, m3_sp)):
        ax_f.text(v3 + 0.014, i + hf / 2, f"+{v3 - v0:.3f}", va="center", ha="left", fontsize=4.5, color=PAL["ink"],
                  bbox=dict(fc=PAL["white"], ec="none", pad=0.4), zorder=6)
    ax_f.axvline(0.70, color=PAL["muted"], lw=0.50, ls="--", zorder=4)
    ax_f.text(0.71, -0.52, "Sp = 0.70", fontsize=4.5, color=PAL["muted"], va="top", ha="left")
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels(splits, fontsize=4.9)
    ax_f.invert_yaxis()
    ax_f.set_xlim(0.0, 0.96)
    ax_f.set_ylim(5.55, -0.75)
    ax_f.set_xlabel("Macro Spearman correlation")
    ax_f.set_title("Multi-split & unseen-track transfer", loc="left", pad=5)
    ax_f.legend(loc="lower center", ncol=2, fontsize=4.4, columnspacing=0.7, handlelength=1.0, frameon=False)

    # Panel g: ChromaMethyl Fig. 3-Style 5-Lineage Multi-Metric Polar Radar Wall (chr10 matched ablation)
    rad_json = json.loads(Path(r"e:\antigravity\melody\out\radar_suite_metrics.json").read_text(encoding="utf-8"))
    lin5_data = rad_json["lin5_radars"]
    lin5_order = [
        ("Blood / Immune", "Blood / Immune"),
        ("Epithelial", "Epithelial"),
        ("Endothelial", "Endothelial"),
        ("Mesenchymal / Muscle", "Mesenchymal"),
        ("Neural / Endocrine", "Neural / Endo."),
    ]
    arm_keys_g = ["DNA-only (M0)", "+ATAC", "+H3K27ac", "ChromaMethyl (M3)"]
    arm_short_g = ["DNA-only (M0)", "+ATAC", "+H3K27ac", "ChromaMethyl (M3)"]
    gs_g = gs[2, :].subgridspec(1, 5, wspace=0.62)
    g_axes = []
    for idx_l, (lkey, lshort) in enumerate(lin5_order):
        ax_gp = fig.add_subplot(gs_g[0, idx_l], polar=True)
        draw_ChromaMethyl_radar(
            ax_gp,
            arms=arm_keys_g,
            arm_metrics=lin5_data[lkey],
            title=lshort,
            title_pad=8.5,
            spoke_fontsize=3.35,
            ring_fontsize=3.0,
            rmin=0.50,
            rmax=1.00,
            rticks=[0.65, 0.80, 0.95],
        )
        ax_gp.set_rlabel_position(22.5)
        g_axes.append(ax_gp)
    ax_g = g_axes[0]

    # Panel h: 2×4 Multi-Lineage ROC Small-Multiple Grid (ChromaMethyl Fig 2A exact 4-spine style!)
    gs_h = gs[3, :].subgridspec(2, 4, hspace=0.46, wspace=0.26)
    rep_specs = [
        ("Blood-B", "B cells"), ("Blood-T", "T cells"),
        ("Monocytes", "Monocytes"), ("Granulocytes", "Granulocytes"),
        ("Liver-Hep", "Hepatocytes"), ("Cardiomyocyte", "Cardiomyocytes"),
        ("Neuron", "Neurons"), ("Pancreas-Beta", "Pancreas β"),
    ]
    tr_pv = [str(t) for t in pv["track_names"]]
    ax_h0 = None
    for idx_r, (substr, nice_lbl) in enumerate(rep_specs):
        rr, cc = divmod(idx_r, 4)
        ax_r = fig.add_subplot(gs_h[rr, cc])
        if idx_r == 0:
            ax_h0 = ax_r
        hits = [j for j, t in enumerate(tr_pv) if substr.lower() in t.lower()]
        j0 = hits[0] if hits else min(idx_r * 4, obs.shape[1] - 1)
        m_j = val[:, j0] & np.isfinite(obs[:, j0])
        yj_bin = (obs[m_j, j0] >= 0.5).astype(int)
        step_r = max(1, len(yj_bin) // 8000)
        yb_s = yj_bin[::step_r]
        auc_m0, auc_m3 = 0.0, 0.0
        for k_arm, col_arm, ls_arm, lw_arm in [
            (0, PAL["slate"], "--", 0.70),
            (1, PAL["amber"], "-", 0.68),
            (2, PAL["blue"], "-", 0.72),
            (3, PAL["coral"], "-", 1.05),
        ]:
            fpr_j, tpr_j, _ = roc_curve(yb_s, preds[k_arm, m_j, j0][::step_r])
            a_v = auc(fpr_j, tpr_j)
            if k_arm == 0:
                auc_m0 = a_v
            if k_arm == 3:
                auc_m3 = a_v
            ax_r.plot(fpr_j, tpr_j, color=col_arm, ls=ls_arm, lw=lw_arm)
        ax_r.plot([0, 1], [0, 1], color=PAL["border"], ls="--", lw=0.45)
        ax_r.set_title(nice_lbl, fontsize=5.1, pad=2.5)
        ax_r.text(0.95, 0.07, f"M3 {auc_m3:.3f}\nM0 {auc_m0:.3f}", transform=ax_r.transAxes,
                  ha="right", va="bottom", fontsize=4.2, color=PAL["ink"], linespacing=1.15)
        ax_r.set_xlim(-0.02, 1.02)
        ax_r.set_ylim(-0.02, 1.04)
        ax_r.set_xticks([0, 0.5, 1])
        ax_r.set_yticks([0, 0.5, 1])
        ax_r.tick_params(labelsize=4.3)
        style_box_frame(ax_r)
        if cc == 0:
            ax_r.set_ylabel("TPR", fontsize=4.6)
        else:
            ax_r.set_yticklabels([])
        if rr == 1:
            ax_r.set_xlabel("FPR", fontsize=4.6)
        else:
            ax_r.set_xticklabels([])

    place_aligned_panel_labels(fig, [
        (ax_a, "a"), (ax_b, "b"), (ax_c, "c"),
        (ax_d, "d"), (ax_e, "e"), (ax_f, "f"),
        (ax_h0, "h"),
    ], x_pad=0.044, y_pad=0.012, row_tol=0.05)

    # Compute exact rendered radar-title top -> place panel label 'g' and centered legend cleanly ABOVE titles!
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    bb_g0, bb_g4 = g_axes[0].get_position(), g_axes[-1].get_position()
    bb_a = ax_a.get_position()
    title_top_g = max(inv.transform_bbox(ax.title.get_window_extent(renderer)).y1 for ax in g_axes)
    fig.text(max(0.004, bb_a.x0 - 0.044), title_top_g + 0.004, "g",
             fontsize=8.0, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")

    rcols_g, rmkrs_g = get_ChromaMethyl_radar_palette(len(arm_short_g))
    ghandles = [
        plt.Line2D([0], [0], color=col, lw=1.05 if idx == 3 else 0.72,
                   marker=mkr, markersize=2.5 if idx == 3 else 2.1,
                   markeredgewidth=0.0, label=lbl)
        for idx, (lbl, col, mkr) in enumerate(zip(arm_short_g, rcols_g, rmkrs_g))
    ]
    leg_g = fig.legend(
        handles=ghandles, loc="lower center",
        bbox_to_anchor=(0.5 * (bb_g0.x0 + bb_g4.x1), title_top_g + 0.007),
        ncol=4, fontsize=4.4, frameon=True, facecolor=PAL["white"], edgecolor="#CFD5DC",
        framealpha=1.0, borderpad=0.28, handlelength=1.35, columnspacing=1.0,
    )
    leg_g.get_frame().set_linewidth(0.45)

    out = save_pub_fig(fig, Path(args.out_dir), "Fig2_Benchmark_Attribution_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
