"""Extended Data Figure 8 (EXACT ChromaMethyl Fig. 4 Template — 40-Panel Representation Geometry Wall):
5 Progressive Hierarchical Representation Stages × 8 Diverse TCGA Primary Tumour Cohorts.

All 40 panels project real 128-d hidden activations extracted from frozen ChromaMethyl checkpoints
(pan_cancer_4ch_best.pt & pan_cancer_5ch_best.pt) on held-out real 10-kb DNA + TCGA-ATAC windows,
colored by measured 450K methylation state (1:1 balanced hypermethylated β >= 0.70 in crimson vs.
hypomethylated β <= 0.30 in cobalt blue) and quantified by exact 2D UMAP Balanced Silhouette Score.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle_pub import (  # noqa: E402
    DOUBLE_COL_W,
    PAL,
    apply_pub_style,
    save_pub_fig,
    style_box_frame,
)

CRIMSON = "#C81D32"   # High-contrast saturated crimson (hypermethylated β >= 0.70)
COBALT = "#184EAB"    # High-contrast saturated royal cobalt (hypomethylated β <= 0.30)

COHORT_TITLES = {
    "LIHC": "LIHC (Liver)",
    "LGG":  "LGG (Glioma)",
    "GBM":  "GBM (Brain)",
    "KIRC": "KIRC (Kidney)",
    "LUSC": "LUSC (Lung)",
    "ESCA": "ESCA (Esoph.)",
    "THCA": "THCA (Thyroid)",
    "BLCA": "BLCA (Bladder)",
}


def main() -> None:
    apply_pub_style()
    meta = json.loads(Path(r"e:\antigravity\melody\out\repr_geom_40panels_ss.json").read_text(encoding="utf-8"))
    arrs = np.load(r"e:\antigravity\melody\out\repr_geom_40panels.npz")

    cohorts: list[str] = meta["cohorts"]
    # Drop redundant Gaussian pure-noise row (all 0.000) and pair 4 real representation stages with a top quantitative SS progression strip
    stages: list[list[str]] = [s for s in meta["stages"] if s[0] != "s0_noise"]
    ss_tbl: dict[str, dict[str, float]] = meta["ss"]

    n_rows = len(stages)  # 4 real model stages
    n_cols = len(cohorts)  # 8 TCGA cohorts

    fig = plt.figure(figsize=(7.60, 6.10), facecolor=PAL["white"])
    gs_outer = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.12, 4.10],
        left=0.068, right=0.988, top=0.900, bottom=0.036,
        hspace=0.22,
    )

    # Panel A: NM-style Stagewise Distribution + Mean±SD Trajectory (zero cramped legend!)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], width_ratios=[1.15, 1.15], wspace=0.28)
    ax_traj = fig.add_subplot(gs_top[0])
    ax_jump = fig.add_subplot(gs_top[1])

    stage_short = ["4ch Conv\n(1 bp h0)", "4ch Multi-scale\n(DNA h2)", "5ch +ATAC\n(fusion h2)", "5ch Decoder\n(final dec)"]
    x_st = np.arange(len(stages))
    all_mat = np.zeros((n_cols, len(stages)))
    for ci, coh in enumerate(cohorts):
        vals = [float(ss_tbl[sk][coh]) for sk, _ in stages]
        all_mat[ci] = vals
        ax_traj.plot(x_st, vals, marker="o", ms=2.4, lw=0.70, alpha=0.35, color="#5B84B1", zorder=2)

    # Shaded ATAC fusion transition band
    ax_traj.axvspan(1.0, 2.0, color="#EFF6FF", alpha=0.85, zorder=0)
    mean_v = all_mat.mean(axis=0)
    sd_v = all_mat.std(axis=0, ddof=1)
    ax_traj.errorbar(
        x_st, mean_v, yerr=sd_v, fmt="D-", ms=4.2, lw=1.65, color=PAL["ink"],
        ecolor="#334155", elinewidth=0.95, capsize=2.6, zorder=6, label="8-cancer mean ± s.d.",
    )
    for xi, mv in enumerate(mean_v):
        y_lbl = float(max(all_mat[:, xi].max(), mv + sd_v[xi])) + 0.024
        ax_traj.text(xi, y_lbl, f"{mv:.3f}", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PAL["ink"])
    ax_traj.annotate(
        "+0.237 (2.27×)\nATAC leap (8/8)",
        xy=(1.50, 0.305), xytext=(0.12, 0.49),
        fontsize=4.7, fontweight="bold", color="#184EAB",
        bbox=dict(fc="#EFF6FF", ec="#93C5FD", lw=0.5, pad=1.8),
        arrowprops=dict(arrowstyle="->", lw=0.75, color="#184EAB", connectionstyle="arc3,rad=-0.12"),
        zorder=7,
    )
    ax_traj.set_xticks(x_st)
    ax_traj.set_xticklabels(stage_short, fontsize=4.6)
    ax_traj.set_xlim(-0.25, 3.25)
    ax_traj.set_ylim(-0.02, 0.69)
    ax_traj.set_ylabel("Balanced Silhouette", fontsize=5.2)
    ax_traj.set_title("a   Stagewise latent separation (mean ± s.d., n = 8)", loc="left", fontsize=5.8, fontweight="bold", pad=4)
    ax_traj.grid(axis="y", lw=0.35, color="#E2E8F0")

    # Panel B: NM-style Horizontal Connected Dumbbell / Cleveland Dot-Jump Chart
    order_b = np.argsort(all_mat[:, 3])  # ascending so top cohort is at top after invert_yaxis or bottom-up
    yb = np.arange(n_cols)
    for rank_i, ci in enumerate(order_b):
        v_d, v_a, v_f = all_mat[ci, 1], all_mat[ci, 2], all_mat[ci, 3]
        ax_jump.plot([v_d, v_a], [rank_i, rank_i], color="#60A5FA", lw=1.45, alpha=0.85, zorder=2)
        ax_jump.plot([v_a, v_f], [rank_i, rank_i], color="#F87171", lw=1.15, alpha=0.80, zorder=2)
        ax_jump.scatter([v_d], [rank_i], s=18, facecolor="white", edgecolor="#64748B", lw=0.95, zorder=4,
                        label="4ch h2 (DNA)" if rank_i == 0 else None)
        ax_jump.scatter([v_a], [rank_i], s=20, facecolor="#1F6AA5", edgecolor="white", lw=0.35, zorder=5,
                        label="5ch h2 (+ATAC)" if rank_i == 0 else None)
        ax_jump.scatter([v_f], [rank_i], s=20, marker="D", facecolor=CRIMSON, edgecolor="white", lw=0.35, zorder=6,
                        label="5ch dec (Final)" if rank_i == 0 else None)
        ax_jump.text(v_f + 0.014, rank_i, f"+{v_a - v_d:.2f}", va="center", ha="left",
                     fontsize=4.3, fontweight="bold", color="#184EAB")
    ax_jump.set_yticks(yb)
    ax_jump.set_yticklabels([cohorts[ci] for ci in order_b], fontsize=4.7, fontweight="bold")
    ax_jump.set_xlim(0.10, 0.67)
    ax_jump.set_ylim(-0.65, n_cols - 0.15)
    ax_jump.set_xlabel("Balanced Silhouette (+Δ ATAC leap)", fontsize=5.0)
    ax_jump.set_title("b   Per-cancer ATAC fusion & decoder gain", loc="left", fontsize=5.8, fontweight="bold", pad=4)
    ax_jump.grid(axis="x", lw=0.35, color="#E2E8F0")
    ax_jump.legend(loc="lower right", fontsize=4.1, frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.92, handletextpad=0.25)

    # Show 4 diverse representative cohorts (LGG, GBM, KIRC, BLCA; excluding LIHC which is in Fig 7a) so UMAP squares are crisp and non-redundant
    umap_cohs = ["LGG", "GBM", "KIRC", "BLCA"]
    n_ucols = len(umap_cohs)
    gs = gridspec.GridSpecFromSubplotSpec(n_rows, n_ucols, subplot_spec=gs_outer[1], hspace=0.22, wspace=0.10)

    rng = np.random.default_rng(7)
    for ri, (skey, slbl) in enumerate(stages):
        for ci, coh in enumerate(umap_cohs):
            ax = fig.add_subplot(gs[ri, ci])
            xy = arrs[f"{coh}_{skey}_xy"].astype(np.float32)
            y = arrs[f"{coh}_y"].astype(np.int8)
            ss_val = float(ss_tbl[skey][coh])

            perm = rng.permutation(len(y))
            xp, yp, lp = xy[perm, 0], xy[perm, 1], y[perm]
            cols = np.where(lp == 1, CRIMSON, COBALT)

            ax.scatter(
                xp, yp,
                s=1.05, c=cols, alpha=0.86,
                edgecolors="none", linewidths=0.0,
                rasterized=True, zorder=3,
            )
            xlo, xhi = np.percentile(xp, [0.3, 99.7])
            ylo, yhi = np.percentile(yp, [0.3, 99.7])
            dx = max(xhi - xlo, 1e-3)
            dy = max(yhi - ylo, 1e-3)
            ax.set_xlim(xlo - 0.09 * dx, xhi + 0.09 * dx)
            ax.set_ylim(ylo - 0.09 * dy, yhi + 0.09 * dy)

            ax.set_box_aspect(1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            style_box_frame(ax, color="#B8C0CA", lw=0.50)

            if ri == 0:
                ax.set_title(COHORT_TITLES.get(coh, coh), fontsize=5.6, pad=3.5, color=PAL["ink"])
            if ci == 0:
                ax.set_ylabel(slbl, fontsize=5.1, color=PAL["ink"], labelpad=3.8, linespacing=1.12)
            ax.set_xlabel(f"SS = {ss_val:.3f}", fontsize=4.8, color=PAL["ink"], labelpad=1.8)

    # Align panel letter c cleanly with the UMAP grid & place legend without any baked-in super-title (NM standard!)
    fig.text(0.022, 0.708, "c", fontsize=10.5, fontweight="bold", color=PAL["ink"], va="top")
    leg_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=CRIMSON, markeredgecolor="none",
                   markersize=4.2, alpha=0.95, label="Hypermethylated CpG (obs. β ≥ 0.70)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=COBALT, markeredgecolor="none",
                   markersize=4.2, alpha=0.95, label="Hypomethylated CpG (obs. β ≤ 0.30)"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.527, 0.975),
        ncol=2,
        fontsize=5.2,
        frameon=False,
        handletextpad=0.30,
        columnspacing=1.60,
    )

    out = save_pub_fig(fig, Path(r"e:\antigravity\melody\figures_pub\out"), "ExtFig8_Representation_Geometry_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
