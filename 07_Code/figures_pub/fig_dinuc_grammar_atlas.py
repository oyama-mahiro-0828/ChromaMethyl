"""Extended Data Figure 12 (Exact ChromaMethyl Fig. 5C Mirror — 4×2 Functional Grammar Atlas):
16 DNA dinucleotides (AA..TT) × ±10 bp local sequence–chromatin synergistic grammar across
8 distinct cis-regulatory / chromatin contexts computed via exact 2-bp sliding occlusion on
frozen ChromaMethyl pan-cancer checkpoints (4ch DNA-only vs. 5ch +Tumour ATAC).

Per-panel layout (1-to-1 ChromaMethyl Fig. 5C):
  - Top strip: Positional importance (z-score) comparing 4ch DNA-only (dashed grey) vs.
    5ch +Tumour ATAC (solid steel-blue) across -10 .. +10 bp.
  - Bottom heatmap: 16 dinucleotides × 21 positions diverging pure-vector pcolormesh
    showing Mean Δ correct-class logit after 2-bp dinucleotide occlusion (center p=0 column
    shaded light grey on non-CG rows, crisp white hairline cell grid, symmetric blue–white–red
    diverging scale centered at 0.0).
  - Bottom centered horizontal vector colorbar.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle_pub import (  # noqa: E402
    DOUBLE_COL_W,
    PAL,
    apply_pub_style,
    place_aligned_panel_labels,
    save_pub_fig,
    style_box_frame,
)

# ChromaMethyl Fig. 5C muted slate-blue <-> white <-> terracotta-red diverging palette
GRAMMAR_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "ChromaMethyl_grammar_div",
    [
        (0.00, "#3B6B9B"),
        (0.22, "#7BA4C9"),
        (0.42, "#D9E7F2"),
        (0.50, "#FFFFFF"),
        (0.58, "#F5DFDC"),
        (0.78, "#D4847E"),
        (1.00, "#B44742"),
    ],
)


def main() -> None:
    apply_pub_style()
    npz_path = Path(r"e:\antigravity\melody\out\dinuc_grammar_8ctx.npz")
    d = np.load(npz_path, allow_pickle=True)

    ctx_names = [str(x) for x in d["ctx_names"]]
    ctx_counts = d["ctx_counts"].astype(int)
    dinucs = [str(x) for x in d["dinucs"]]
    offsets = d["offsets"].astype(int)  # -10 .. +10 (21)
    mean_5 = d["mean_5ch"].astype(float)  # (8, 16, 21)
    z_4 = d["z_4ch"].astype(float)        # (8, 21)
    z_5 = d["z_5ch"].astype(float)        # (8, 21)

    # Calibrate symmetric diverging range at clean ±0.20 (exact 0.05 steps, vivid contrast across all 8 panels)
    flank_cols = [i for i in range(21) if i != 10]
    flank_vals = mean_5[:, :, flank_cols]
    p98 = float(np.nanpercentile(np.abs(flank_vals), 98.5))
    vlim = 0.20
    print(f"Flank 98.5th |dL| = {p98:.4f} -> symmetric vlim = ±{vlim:.2f}")

    # Common y-range across all 8 positional importance z-score strips with generous top headroom
    z_lo = min(float(np.nanmin(z_4)), float(np.nanmin(z_5))) - 0.35
    z_hi = max(float(np.nanmax(z_4)), float(np.nanmax(z_5))) + 0.78
    z_lo = min(z_lo, -1.15)
    z_hi = max(z_hi, 5.15)
    z_yticks = [-1, 2, 4]

    fig = plt.figure(figsize=(DOUBLE_COL_W + 0.55, 9.00), facecolor=PAL["white"])
    outer = gridspec.GridSpec(
        4, 2, figure=fig,
        left=0.115, right=0.978, top=0.925, bottom=0.102,
        hspace=0.30, wspace=0.14,
    )

    leg_handles = [
        plt.Line2D([0], [0], color="#8E96A0", lw=0.85, ls="--", marker="o", markersize=1.9,
                   markeredgewidth=0.0, label="4ch (DNA-only)"),
        plt.Line2D([0], [0], color="#2E6699", lw=1.05, ls="-", marker="o", markersize=2.1,
                   markeredgewidth=0.0, label="5ch (+Tumour ATAC)"),
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", bbox_to_anchor=(0.545, 0.975),
        ncol=2, frameon=False, fontsize=6.4, handlelength=2.1, columnspacing=1.6,
    )

    x_edges = np.arange(22, dtype=float) - 10.5  # -10.5 .. +10.5
    y_edges = np.arange(17, dtype=float) - 0.5   # -0.5 .. 15.5
    norm_g = mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)
    pcm_ref = None
    panel_axes = []

    for idx in range(8):
        rr, cc = divmod(idx, 2)
        sub = outer[rr, cc].subgridspec(2, 1, height_ratios=[0.24, 1.00], hspace=0.045)
        ax_top = fig.add_subplot(sub[0])
        ax_hm = fig.add_subplot(sub[1])
        panel_axes.append((ax_top, chr(ord("a") + idx)))

        # ---- Top strip: Positional importance (z-score) ----
        ax_top.axhline(0.0, color="#C9D0D8", lw=0.42, zorder=1)
        ax_top.axvline(0.0, color="#E4E8EE", lw=4.2, zorder=0)
        ax_top.plot(
            offsets, z_4[idx], color="#8E96A0", lw=0.72, ls="--",
            marker="o", markersize=1.45, markeredgewidth=0.0, zorder=3,
        )
        ax_top.plot(
            offsets, z_5[idx], color="#2E6699", lw=0.95, ls="-",
            marker="o", markersize=1.65, markeredgewidth=0.0, zorder=4,
        )
        ax_top.set_xlim(-10.5, 10.5)
        ax_top.set_ylim(z_lo, z_hi)
        ax_top.set_xticks([-10, -5, 0, 5, 10])
        ax_top.set_xticklabels([])
        ax_top.tick_params(axis="x", length=0)
        ax_top.set_yticks(z_yticks)
        if cc == 0:
            ax_top.set_yticklabels([str(t) for t in z_yticks], fontsize=4.3, color=PAL["ink"])
            ax_top.set_ylabel("Pos. imp.\n(z-score)", fontsize=4.5, labelpad=2.5, color=PAL["ink"], linespacing=1.05)
        else:
            ax_top.set_yticklabels([])
            ax_top.tick_params(axis="y", length=1.4)
        ax_top.tick_params(axis="y", width=0.40, pad=1.6)
        style_box_frame(ax_top, color="#555C65", lw=0.50)
        ax_top.set_title(
            f"{ctx_names[idx]}  (n = {ctx_counts[idx]})",
            fontsize=6.1, fontweight="normal", color=PAL["ink"], pad=3.5,
        )

        # ---- Bottom heatmap: 16 dinucleotides × 21 offsets (pure vector pcolormesh) ----
        mat = mean_5[idx].copy()  # (16, 21)
        # Background light grey on center column p=0 (for the 15 non-CG rows)
        ax_hm.axvspan(-0.5, 0.5, facecolor="#E6E8EC", edgecolor="none", zorder=0)
        # Mask non-CG entries in center column p=0 (only CG occurs at p=0)
        mat_masked = np.ma.masked_invalid(mat)
        pcm_ref = ax_hm.pcolormesh(
            x_edges, y_edges, mat_masked,
            cmap=GRAMMAR_CMAP, norm=norm_g, shading="flat",
            edgecolors="#FFFFFF", linewidth=0.42, rasterized=False, zorder=2,
        )
        ax_hm.set_xlim(-10.5, 10.5)
        ax_hm.set_ylim(15.5, -0.5)
        ax_hm.set_yticks(np.arange(16))
        if cc == 0:
            ax_hm.set_yticklabels(dinucs, fontsize=4.25, color=PAL["ink"])
            ax_hm.set_ylabel("Dinucleotide", fontsize=5.1, labelpad=3.2, color=PAL["ink"])
        else:
            ax_hm.set_yticklabels([])
        ax_hm.tick_params(axis="y", length=1.6, width=0.40, pad=1.6)

        ax_hm.set_xticks([-10, -5, 0, 5, 10])
        if rr == 3:
            ax_hm.set_xticklabels(["−10", "−5", "0", "+5", "+10"], fontsize=5.0, color=PAL["ink"])
        else:
            ax_hm.set_xticklabels([])
        ax_hm.tick_params(axis="x", length=2.0, width=0.42, pad=1.8)
        style_box_frame(ax_hm, color="#4A5058", lw=0.52)

    # Shared x-axis label & bottom centered horizontal vector colorbar (ChromaMethyl Fig. 5C style)
    fig.text(
        0.535, 0.068,
        "Position relative to CpG dinucleotide (bp)",
        ha="center", va="center", fontsize=6.6, color=PAL["ink"],
    )
    cax = fig.add_axes([0.335, 0.036, 0.400, 0.015])
    cb = fig.colorbar(pcm_ref, cax=cax, orientation="horizontal")
    cb_ticks = np.linspace(-vlim, vlim, 9)
    cb.set_ticks(cb_ticks)
    cb.ax.set_xticklabels([f"{t:+.2f}" if abs(t) > 1e-9 else "0.00" for t in cb_ticks], fontsize=4.7)
    cb.ax.tick_params(length=2.0, width=0.45, pad=1.6, colors=PAL["ink"])
    cb.set_label(
        "Mean Δ correct-class logit after 2-bp dinucleotide occlusion (5ch)",
        fontsize=5.8, labelpad=2.2, color=PAL["ink"],
    )
    cb.outline.set_edgecolor("#3C4249")
    cb.outline.set_linewidth(0.55)

    place_aligned_panel_labels(fig, panel_axes, x_pad=0.042, y_pad=0.010)
    out = save_pub_fig(fig, Path(r"e:\antigravity\melody\figures_pub\out"), "ExtFig13_Dinuc_Grammar_Atlas_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
