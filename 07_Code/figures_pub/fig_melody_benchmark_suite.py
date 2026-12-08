"""Extended Data Figure 7 (EXACT ChromaMethyl Fig. 3 Template — 20-Panel Master Benchmark Suite):
4 Stacked Evaluation Regimes (A–D), each pairing:
  - Left: Monochromatic light-to-deep steel-blue Macro Performance grouped bars (5 metrics,
    4-decimal hero label on ChromaMethyl only)
  - Right: Centered frameless legend + 4 Circular 8-Axis Polar Radar Plots with translucent
    #4E75BA hero fill and crisp category outlines (#37B19F, #C6588E, #DD9839, #4E75BA).

All metrics are computed 100% from archived held-out/matched datasets (zero leakage):
  A: Held-out chr8/9 SOTA Benchmark (39 tracks, 1,925 exact bp-matched windows: M0 vs Melody 40.3M vs ChromaMethyl M3)
  B: chr10 Matched 39-Track Chromatin Ablation (M0, +ATAC, +H3K27ac, ChromaMethyl M3 across 4 lineages)
  C: chr10 Regulatory Chromatin States (Active Enhancer, Open ATAC, Poised K4me1, Polycomb K27me3)
  D: chr10 Differential Immune Methylation Contrasts |Δβ| >= 0.15 (B−Mono, T−Mono, Gran−Mono, NK−Mono)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle_pub import (  # noqa: E402
    DOUBLE_COL_W,
    PAL,
    apply_pub_style,
    draw_ChromaMethyl_macro_bars,
    draw_ChromaMethyl_radar,
    get_ChromaMethyl_radar_palette,
    save_pub_fig,
)

METRICS_5 = ("AUROC", "AUPRC", "BACC", "Spearman", "1-MAE")
METRICS_8 = ("AUROC", "AUPRC", "ACC", "BACC", "F1", "1-MAE", "Pearson", "Spearman")


def main() -> None:
    apply_pub_style()
    data = json.loads(Path(r"e:\antigravity\melody\out\radar_suite_metrics.json").read_text(encoding="utf-8"))

    row_specs = [
        ("a", "chr8/9 SOTA\n(39 tracks)", data["row_a"],
         ["M0 (1.54M)", "Melody (40.3M)", "ChromaMethyl"],
         ["Blood / Immune", "Epithelial", "Endothelial", "Mesenchymal & Neural"]),
        ("b", "chr10 Ablation\n(39 tracks)", data["row_b"],
         ["M0", "+ATAC", "+H3K27ac", "ChromaMethyl"],
         ["Blood / Immune", "Epithelial", "Endothelial", "Mesenchymal & Neural"]),
        ("c", "Chromatin\nStates", data["row_c"],
         ["M0", "+ATAC", "+H3K27ac", "ChromaMethyl"],
         ["Active Enh. (K27ac+)", "Open ATAC", "Poised (K4me1)", "Polycomb (K27me3)"]),
        ("d", "Immune Δβ\nContrasts", data["row_d"],
         ["M0", "+ATAC", "+H3K27ac", "ChromaMethyl"],
         ["B − Monocyte", "T − Monocyte", "Gran. − Monocyte", "NK − Monocyte"]),
    ]

    fig = plt.figure(figsize=(DOUBLE_COL_W + 1.65, 8.55), facecolor=PAL["white"])
    outer = gridspec.GridSpec(4, 1, figure=fig, hspace=0.56, left=0.068, right=0.978, top=0.942, bottom=0.036)

    row_anchors = []
    for r_idx, (letter, vlabel, rdata, short_arms, radar_keys) in enumerate(row_specs):
        arms = rdata["arms"]
        gs_row = outer[r_idx].subgridspec(1, 2, width_ratios=[1.00, 3.12], wspace=0.12)

        # Left column: ChromaMethyl Fig. 3 monochromatic steel-blue Macro performance grouped bar chart (zoomed!)
        ax_bar = fig.add_subplot(gs_row[0, 0])
        is_row_d = (letter == "d")
        draw_ChromaMethyl_macro_bars(
            ax_bar,
            arms=arms,
            macro_dict=rdata["macro"],
            metrics=METRICS_5,
            short_arm_labels=short_arms,
            title="Macro performance",
            ylabel="Macro-average score",
            ylim=(0.35, 0.96) if is_row_d else (0.50, 1.05),
        )

        # Right zone: Centered legend + 4 Circular 8-Axis Polar Radar plots (0.50–1.00 zoom on A/B/C; 0.20–0.95 on D)
        gs_rad = gs_row[0, 1].subgridspec(1, 4, wspace=0.64)
        rad_axes = []
        for c_idx, rk in enumerate(radar_keys):
            ax_p = fig.add_subplot(gs_rad[0, c_idx], polar=True)
            draw_ChromaMethyl_radar(
                ax_p,
                arms=arms,
                arm_metrics=rdata["radars"][rk],
                metrics8=METRICS_8,
                title=rk,
                title_pad=9.2,
                spoke_fontsize=3.75,
                ring_fontsize=3.20,
                rmin=0.20 if is_row_d else 0.50,
                rmax=0.95 if is_row_d else 1.00,
                rticks=[0.40, 0.65, 0.90] if is_row_d else [0.65, 0.80, 0.95],
            )
            ax_p.set_rlabel_position(22.5)
            rad_axes.append(ax_p)

        row_anchors.append((letter, vlabel, ax_bar, rad_axes, short_arms))

    # Draw canvas once to get exact rendered title bounding boxes -> zero legend/title overlap!
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()

    for letter, vlabel, ax_bar, rad_axes, short_arms in row_anchors:
        bb_bar = ax_bar.get_position()
        bb_r0 = rad_axes[0].get_position()
        bb_r3 = rad_axes[-1].get_position()
        title_top = max(inv.transform_bbox(ax.title.get_window_extent(renderer)).y1 for ax in rad_axes)

        # Bold upright ChromaMethyl row letter A-D at top-left of row
        fig.text(0.010, bb_bar.y1 + 0.020, letter, fontsize=10.5, fontweight="bold",
                 color=PAL["ink"], ha="left", va="bottom")
        # Rotated vertical regime title centered vertically along row
        fig.text(0.020, 0.5 * (bb_bar.y0 + bb_bar.y1), vlabel, fontsize=5.8, fontweight="bold",
                 color=PAL["ink"], ha="center", va="center", rotation=90, linespacing=1.18)

        # Centered ChromaMethyl Fig. 3 hairline-bordered legend strictly ABOVE all 4 radar titles!
        cols, mkrs = get_ChromaMethyl_radar_palette(len(short_arms))
        handles = [
            plt.Line2D(
                [0], [0], color=col, lw=1.05 if idx == len(short_arms) - 1 else 0.72,
                marker=mkr, markersize=2.6 if idx == len(short_arms) - 1 else 2.2,
                markeredgewidth=0.0, label=lbl,
            )
            for idx, (lbl, col, mkr) in enumerate(zip(short_arms, cols, mkrs))
        ]
        rad_cx = 0.5 * (bb_r0.x0 + bb_r3.x1)
        leg_y = max(title_top + 0.008, bb_bar.y1 + 0.010)
        leg = fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(rad_cx, leg_y),
            ncol=len(short_arms),
            fontsize=4.5,
            frameon=True,
            facecolor=PAL["white"],
            edgecolor="#CFD5DC",
            framealpha=1.0,
            borderpad=0.32,
            handlelength=1.40,
            handletextpad=0.35,
            columnspacing=1.05,
        )
        leg.get_frame().set_linewidth(0.45)

    out = save_pub_fig(fig, Path(r"e:\antigravity\melody\figures_pub\out"), "ExtFig7_Melody_Benchmark_Suite_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
