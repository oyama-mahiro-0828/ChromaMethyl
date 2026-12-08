"""Extended Data Figure 9 — 1-to-1 Structural & Visual Mirror of Melody's 8-Panel Figure (A-H)
using 100% real, zero-fabrication ChromaMethyl data:

  A: 6 focal primary target tracks AUC (Full M3 vs Single-track vs Zero-chromatin) + pastel colorbar
  B: 39-track per-cell-type AUC across 4 held-out splits/regimes comparing 5 real models (pastel sina-swarm)
  C: Exact held-out Aorta-Endothel locus chr9:134439060-134443060 (137 CpGs, highlight 134441860-134442460)
     comparing ChromaMethyl (M3), Melody (40.3M), DNA-only (M0) and Observed Ground truth
  D: All 19 real ENCODE TF ChIP-seq regulators ranked by |log2(OR+/OR-)| on B - Monocyte (5 TF families)
  E: Window-level directional chromatin shift (M3 - M0 mean delta-beta) across 1,924 chr8/9 loci + KDE
  F: Chromatin modality ablation across 39 tracks (4 marks vs 2 marks vs 1 mark; AUC)
  G: Reference panel-size ablation across 39 tracks (All N=39 vs Half N=17 vs Small N=3; AUC)
  H: Chromatin alignment negative controls across 39 tracks (Intact M3 vs Cell perm. vs Mark perm.; Spearman) + colorbar
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle_pub import PAL, apply_pub_style, save_pub_fig  # noqa: E402

# Exact Melody pastel palette (sampled directly from Melody Fig. A-H)
BAR_SKY = "#96C7E5"
BAR_EDGE = "#5B7487"
ERR_GRAY = "#525860"

MELODY_PASTEL_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "melody_pastel",
    ["#F2B7A3", "#EFE2A6", "#AAD5AE", "#9AC1E0", "#9E9EC7"],
)

# Panel B 5-model pastel colors matching Melody's exact pink / mint / butter / lavender / sky sequence
MODEL_COLORS = {
    "DNA-only (M0)":     "#F0D98E",  # butter yellow (Melody INTERACT slot)
    "+ATAC":             "#EAA3B4",  # pastel rose pink (Melody G1 slot)
    "+H3K27ac":          "#9FD29B",  # pastel mint green (Melody G2 slot)
    "Melody (40.3M)":    "#A69EC7",  # pastel lavender (Melody ST slot)
    "ChromaMethyl (M3)": "#8FC2E1",  # pastel sky blue (Melody MT rightmost slot)
}

# Panel D 5-family pastel colors matching Melody's KEGG pathway palette
FAM_COLORS = {
    "C/EBP myeloid":  "#A3CAA3",  # sage green
    "AP-1 / bZIP":    "#A4C4DC",  # steel blue
    "ETS / PU.1":     "#E8AAB6",  # dusty rose pink
    "B-cell pioneer": "#A9A1C7",  # lavender purple
    "IRF / Immune":   "#F4E0A4",  # butter yellow
}


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#3A3F45")
    ax.spines["bottom"].set_color("#3A3F45")
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(axis="both", labelsize=6.5, length=2.8, width=0.6, colors="#22262A", pad=2.0)


def _draw_melody_bar_panel(
    ax: plt.Axes,
    labels: list[str],
    groups: list[list[float]],
    ylabel: str,
    xlabel: str,
    ylim: tuple[float, float],
    cmap_norm: mcolors.Normalize,
    rng: np.random.Generator,
    dot_size: float = 10.5,
) -> None:
    _clean_axes(ax)
    xs = np.arange(len(labels))
    means = [float(np.mean(g)) for g in groups]
    sds = [float(np.std(g, ddof=1)) for g in groups]

    ax.bar(
        xs, means, width=0.58,
        color=BAR_SKY, edgecolor=BAR_EDGE, linewidth=0.65,
        zorder=2,
    )
    ax.errorbar(
        xs, means, yerr=sds, fmt="none",
        ecolor=ERR_GRAY, elinewidth=0.85, capsize=2.8, capthick=0.85,
        zorder=6,
    )
    for xi, g in zip(xs, groups):
        arr = np.asarray(g, dtype=float)
        is_sparse = len(arr) <= 10
        jit_scale = 0.125 if is_sparse else 0.185
        d_sz = dot_size if is_sparse else 4.0
        d_lw = 0.45 if is_sparse else 0.25
        d_al = 0.88 if is_sparse else 0.72
        xj = xi + rng.uniform(-jit_scale, jit_scale, size=len(arr))
        cols = MELODY_PASTEL_CMAP(cmap_norm(arr))
        ax.scatter(
            xj, arr,
            s=d_sz, c=cols,
            edgecolors="#4D545C", linewidths=d_lw,
            alpha=d_al, zorder=4,
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=6.15, linespacing=1.08)
    ax.set_xlim(-0.55, len(labels) - 0.45)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, fontsize=7.0, labelpad=2.5, color="#1A1D21")
    ax.set_xlabel(xlabel, fontsize=6.9, labelpad=3.0, color="#1A1D21")
    ax.yaxis.grid(True, linestyle="-", linewidth=0.35, color="#E6E9ED", zorder=0)
    ax.set_axisbelow(True)


def _add_pastel_colorbar(
    fig: plt.Figure,
    rect: list[float],
    norm: mcolors.Normalize,
    ticks: list[float],
    title: str = "AUC",
) -> None:
    cax = fig.add_axes(rect)
    sm = plt.cm.ScalarMappable(cmap=MELODY_PASTEL_CMAP, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="vertical")
    cb.set_ticks(ticks)
    cb.ax.set_title(title, fontsize=5.8, pad=3.5, color="#22262A")
    cb.ax.tick_params(labelsize=6.0, length=2.2, width=0.5, pad=2.0, colors="#22262A")
    cb.outline.set_edgecolor("#4A5058")
    cb.outline.set_linewidth(0.55)


def main() -> None:
    apply_pub_style()
    meta = json.loads(Path(r"e:\antigravity\melody\out\melody_mirror_meta.json").read_text(encoding="utf-8"))
    arrs = np.load(r"e:\antigravity\melody\out\melody_mirror_arrays.npz")

    # Exact Melody wide magazine aspect (~1.55:1)
    fig = plt.figure(figsize=(10.6, 6.80), facecolor=PAL["white"])
    rng = np.random.default_rng(2026)

    # =========================================================================
    # PANEL A — Top-left: 6 focal primary target tracks AUC + pastel colorbar
    # =========================================================================
    ax_a = fig.add_axes([0.062, 0.708, 0.162, 0.238])
    pa = meta["panel_a"]
    norm_a = mcolors.Normalize(vmin=0.78, vmax=0.97)
    _draw_melody_bar_panel(
        ax_a, pa["labels"], pa["values"],
        ylabel="AUC", xlabel="Transfer setting",
        ylim=(0.76, 0.985), cmap_norm=norm_a, rng=rng, dot_size=14.0,
    )
    ax_a.set_yticks([0.80, 0.85, 0.90, 0.95])
    _add_pastel_colorbar(fig, [0.232, 0.728, 0.011, 0.165], norm_a, [0.80, 0.85, 0.90, 0.95])
    fig.text(0.016, 0.954, "a", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL B — Top-middle: 4 held-out splits x 5 pastel models (39 tracks)
    # =========================================================================
    ax_b = fig.add_axes([0.318, 0.708, 0.348, 0.205])
    _clean_axes(ax_b)
    pb = meta["panel_b"]
    models_b: list[str] = pb["models"]
    groups_b: list[str] = pb["groups"]
    data_b: list[dict[str, list[float]]] = pb["data"]

    for gi, gd in enumerate(data_b):
        present = [m for m in models_b if m in gd]
        n_m = len(present)
        step = 0.180
        offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * step
        for off, mn in zip(offsets, present):
            vals = np.asarray(gd[mn], dtype=float)
            # Density-aware horizontal jitter (tight sina spread with zero neighbor overlap)
            med = float(np.median(vals))
            dist = np.abs(vals - med)
            w_loc = 0.035 * np.exp(-((dist / (np.std(vals) + 1e-4)) ** 2) * 0.45)
            xj = gi + off + rng.uniform(-1.0, 1.0, size=len(vals)) * np.maximum(w_loc, 0.011)
            col = MODEL_COLORS[mn]
            ax_b.scatter(
                xj, vals, s=5.8, color=col,
                edgecolors="none", alpha=0.78, zorder=3,
            )
            # Vertical slim IQR/whisker guide + black horizontal median tick (exact Melody style)
            q25, q75 = np.percentile(vals, [25, 75])
            ax_b.plot([gi + off, gi + off], [q25, q75], color="#5A616A", lw=0.65, alpha=0.55, zorder=4)
            ax_b.plot([gi + off - 0.038, gi + off + 0.038], [med, med], color="#1A1D21", lw=1.15, zorder=5)

    ax_b.set_xticks(np.arange(len(groups_b)))
    ax_b.set_xticklabels(groups_b, fontsize=6.5, linespacing=1.08)
    ax_b.set_xlim(-0.55, len(groups_b) - 0.45)
    ax_b.set_ylim(0.862, 0.972)
    ax_b.set_yticks([0.88, 0.90, 0.92, 0.94, 0.96])
    ax_b.set_ylabel("AUC", fontsize=7.0, labelpad=2.5, color="#1A1D21")
    ax_b.yaxis.grid(True, linestyle="-", linewidth=0.35, color="#E6E9ED", zorder=0)
    ax_b.set_axisbelow(True)

    leg_b = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=MODEL_COLORS[m],
                   markeredgecolor="none", markersize=4.8, label=m)
        for m in models_b
    ]
    ax_b.legend(
        handles=leg_b, loc="lower center", bbox_to_anchor=(0.50, 1.03),
        ncol=5, frameon=False, fontsize=5.85,
        handletextpad=0.15, columnspacing=0.65, borderpad=0.0,
    )
    fig.text(0.275, 0.954, "b", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL C — Middle: 4-row Aorta-Endothel single-CpG stem track (137 CpGs)
    # =========================================================================
    c_pos = arrs["c_pos"]
    c_meta = meta["panel_c_meta"]
    x_lo, x_hi = c_meta["start"] - 70, c_meta["end"] + 70
    hl_lo, hl_hi = c_meta["hl_start"], c_meta["hl_end"]

    c_rows = [
        ("M3",           arrs["c_m3"],     "#1F6AA5"),
        ("Melody",       arrs["c_melody"], "#4C95C8"),
        ("M0",           arrs["c_m0"],     "#C93B3B"),
        ("Ground\ntruth", arrs["c_gt"],    "#8A929A"),
    ]
    c_left, c_width = 0.062, 0.604
    c_top = 0.625
    row_h = 0.054
    row_gap = 0.011
    y_hl0 = c_top - 4 * row_h - 3 * row_gap
    h_hl = 4 * row_h + 3 * row_gap
    x_hl0 = c_left + c_width * (hl_lo - x_lo) / (x_hi - x_lo)
    w_hl = c_width * (hl_hi - hl_lo) / (x_hi - x_lo)

    # Single continuous translucent vertical highlight strip spanning seamlessly across all 4 tracks
    fig.patches.append(
        mpatches.Rectangle(
            (x_hl0, y_hl0), w_hl, h_hl,
            transform=fig.transFigure,
            facecolor="#8AB6D6", alpha=0.40, edgecolor="none", zorder=0,
        )
    )

    for ri, (rlbl, vals, col) in enumerate(c_rows):
        y0 = c_top - (ri + 1) * row_h - ri * row_gap
        ax_c = fig.add_axes([c_left, y0, c_width, row_h])
        ax_c.patch.set_alpha(0.0)
        ax_c.vlines(c_pos, 0.0, vals, colors=col, linewidth=1.02, zorder=3)
        ax_c.set_xlim(x_lo, x_hi)
        ax_c.set_ylim(0.0, 1.08)
        ax_c.set_yticks([0.0, 0.5, 1.0])
        ax_c.set_yticklabels(["0.0", "0.5", "1.0"], fontsize=5.8)
        ax_c.set_xticks([])
        ax_c.spines["top"].set_visible(False)
        ax_c.spines["right"].set_visible(False)
        ax_c.spines["left"].set_linewidth(0.6)
        ax_c.spines["bottom"].set_linewidth(0.6)
        ax_c.spines["left"].set_color("#3A3F45")
        ax_c.spines["bottom"].set_color("#3A3F45")
        ax_c.tick_params(axis="y", length=2.2, width=0.55, pad=1.8, colors="#22262A")
        lbl_fs = 5.95 if "\n" in rlbl else 6.4
        lbl_pad = 1.8 if "\n" in rlbl else 3.0
        ax_c.set_ylabel(rlbl, fontsize=lbl_fs, labelpad=lbl_pad, color="#1A1D21", linespacing=0.92)

    # Bold locus caption right beneath Ground truth row (exact Melody style)
    y_cap_c = y_hl0 - 0.020
    fig.text(
        c_left, y_cap_c,
        r"$\mathbf{Aorta\text{-}Endothel}$"
        f"  {c_meta['chrom']}:{c_meta['start']}-{c_meta['end']} "
        f"(specific region {c_meta['hl_start']}-{c_meta['hl_end']}; n = {c_meta['n_cpg']} CpGs)",
        fontsize=6.7, color="#1A1D21", va="top",
    )
    fig.text(0.016, 0.648, "c", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL D — Right tall: 19 real ENCODE TF ChIP-seq ranked horizontal bars
    # =========================================================================
    ax_d = fig.add_axes([0.785, 0.378, 0.198, 0.568])
    _clean_axes(ax_d)
    pd_items = meta["panel_d"]
    n_d = len(pd_items)
    ys_d = np.arange(n_d)[::-1]
    abs_vals = [it["abs"] for it in pd_items]
    bar_cols = [FAM_COLORS[it["family"]] for it in pd_items]

    ax_d.barh(ys_d, abs_vals, height=0.76, color=bar_cols, edgecolor="none", zorder=3)
    for yv, it in zip(ys_d, pd_items):
        ax_d.text(
            it["abs"] + 0.07, yv, f"{it['score']:+.2f}",
            fontsize=5.8, va="center", ha="left", color="#1F2429",
        )
    ax_d.set_yticks(ys_d)
    ax_d.set_yticklabels([it["label"] for it in pd_items], fontsize=5.95, color="#1A1D21")
    ax_d.set_xlim(0.0, 4.65)
    ax_d.set_xticks([0.0, 1.0, 2.0, 3.0, 4.0])
    ax_d.set_ylim(-0.7, n_d - 0.3)
    ax_d.set_xlabel(r"Absolute polarity $|\log_2(\mathrm{OR}^+/\mathrm{OR}^-)|$", fontsize=6.7, labelpad=3.0, color="#1A1D21")
    ax_d.xaxis.grid(True, linestyle="-", linewidth=0.35, color="#ECEFF2", zorder=0)
    ax_d.set_axisbelow(True)

    # Inline TF Family legend tucked cleanly into the open bottom-right triangle
    fam_order = ["C/EBP myeloid", "ETS / PU.1", "B-cell pioneer", "AP-1 / bZIP", "IRF / Immune"]
    leg_d = [mpatches.Patch(facecolor=FAM_COLORS[f], edgecolor="none", label=f) for f in fam_order]
    lgd_d = ax_d.legend(
        handles=leg_d, title="ENCODE TF Family",
        loc="lower right", bbox_to_anchor=(1.00, 0.02),
        frameon=False, fontsize=5.8, title_fontsize=6.1,
        handlelength=1.2, handleheight=0.75, labelspacing=0.45,
    )
    lgd_d._legend_box.align = "left"
    fig.text(0.688, 0.954, "d", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL E — Bottom-left: Window directional shift histogram + KDE
    # =========================================================================
    ax_e = fig.add_axes([0.062, 0.070, 0.252, 0.222])
    _clean_axes(ax_e)
    shifts = arrs["e_win_shifts"].astype(float)
    mean_e = float(shifts.mean())
    med_e = float(np.median(shifts))

    bins = np.linspace(-0.265, 0.265, 43)
    counts, edges, _ = ax_e.hist(
        shifts, bins=bins, color="#A8CCE4", edgecolor="#4F6B7E",
        linewidth=0.45, alpha=0.88, zorder=2,
    )
    kde = gaussian_kde(shifts, bw_method=0.28)
    xg = np.linspace(-0.265, 0.265, 240)
    bin_w = float(edges[1] - edges[0])
    ax_e.plot(xg, kde(xg) * len(shifts) * bin_w, color="#6D9DC2", lw=1.05, zorder=3)

    l_zero = ax_e.axvline(0.0, color="#DFC492", linestyle="--", lw=1.0, zorder=4, label="Zero Effect Line")
    l_mean = ax_e.axvline(mean_e, color="#C9888C", linestyle="--", lw=1.0, zorder=5, label=f"Mean: {mean_e:+.4f}")
    l_med = ax_e.axvline(med_e, color="#83A98F", linestyle=":", lw=1.15, zorder=6, label=f"Median: {med_e:+.4f}")

    ax_e.set_xlim(-0.265, 0.265)
    ax_e.set_xticks([-0.2, -0.1, 0.0, 0.1, 0.2])
    ax_e.set_ylim(0, 265)
    ax_e.set_yticks([0, 50, 100, 150, 200, 250])
    ax_e.set_xlabel(r"Directional chromatin shift (M3 − M0 $\Delta\beta$)", fontsize=6.8, labelpad=3.0, color="#1A1D21")
    ax_e.set_ylabel("Number of 10-kb loci", fontsize=6.9, labelpad=2.5, color="#1A1D21")
    ax_e.legend(
        handles=[l_zero, l_mean, l_med], loc="upper right",
        frameon=False, fontsize=6.0, handlelength=1.6, labelspacing=0.45,
    )
    fig.text(0.016, 0.312, "e", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # =========================================================================
    # PANELS F, G, H — Bottom row: Three 3-bar AUC ablations + ONE shared AUC colorbar
    # =========================================================================
    norm_fgh = mcolors.Normalize(vmin=0.64, vmax=0.96)

    # Panel F: Modality choice (AUC, 39 tracks)
    ax_f = fig.add_axes([0.382, 0.070, 0.148, 0.222])
    pf = meta["panel_f"]
    _draw_melody_bar_panel(
        ax_f, ["4 marks\n(M3)", "2 marks\n(AT+K27ac)", "1 mark\n(ATAC)"], pf["values"],
        ylabel="AUC", xlabel="Modality choice",
        ylim=(0.82, 0.975), cmap_norm=norm_fgh, rng=rng, dot_size=4.0,
    )
    ax_f.set_yticks([0.85, 0.90, 0.95])
    fig.text(0.338, 0.312, "f", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # Panel G: Panel size choice (AUC, 39 tracks) — ylim bottom 0.615 captures real min 0.6353
    ax_g = fig.add_axes([0.582, 0.070, 0.148, 0.222])
    pg = meta["panel_g"]
    _draw_melody_bar_panel(
        ax_g, ["All\n(N = 39)", "Half\n(N = 17)", "Small\n(N = 3)"], pg["values"],
        ylabel="AUC", xlabel="Panel size choice",
        ylim=(0.615, 0.985), cmap_norm=norm_fgh, rng=rng, dot_size=4.0,
    )
    ax_g.set_yticks([0.65, 0.75, 0.85, 0.95])
    fig.text(0.538, 0.312, "g", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # Panel H: Head-to-head model choice on held-out chr8/9 (AUC, 39 tracks) + shared AUC colorbar
    ax_h = fig.add_axes([0.782, 0.070, 0.148, 0.222])
    ph = meta["panel_h"]
    _draw_melody_bar_panel(
        ax_h, ["ChromaMethyl\n(1.54M)", "Melody\n(40.3M)", "DNA-only\n(1.54M)"], ph["values"],
        ylabel="AUC", xlabel="Model choice (chr8/9)",
        ylim=(0.82, 0.975), cmap_norm=norm_fgh, rng=rng, dot_size=4.0,
    )
    ax_h.set_yticks([0.85, 0.90, 0.95])
    ax_h.tick_params(axis="x", labelsize=5.85)
    _add_pastel_colorbar(fig, [0.938, 0.088, 0.011, 0.165], norm_fgh, [0.65, 0.75, 0.85, 0.95], title="AUC")
    fig.text(0.738, 0.312, "h", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    out = save_pub_fig(fig, Path(r"e:\antigravity\melody\figures_pub\out"), "ExtFig9_Melody_Mirror_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
