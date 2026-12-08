#!/usr/bin/env python3
"""Extended Data Figure 1 (ChromaMethyl Editorial Style): Donor Identity vs. Chromatin Quality (BLUEPRINT)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from scipy.stats import pearsonr, spearmanr

from figstyle_pub import (
    CMAP_BIOPHYS_DIV,
    DOUBLE_COL_W,
    PAL,
    add_heatmap_cell_grid,
    apply_pub_style,
    place_aligned_panel_labels,
    save_pub_fig,
)


def _ols_ci_band(x: np.ndarray, y: np.ndarray, xs: np.ndarray, n_boot: int = 800):
    rng = np.random.default_rng(42)
    m, b = np.polyfit(x, y, 1)
    y_hat = m * xs + b
    boots = np.empty((n_boot, len(xs)))
    n = len(x)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(x[idx]) < 1e-8:
            boots[k] = y_hat
        else:
            mk, bk = np.polyfit(x[idx], y[idx], 1)
            boots[k] = mk * xs + bk
    return y_hat, np.percentile(boots, 5, axis=0), np.percentile(boots, 95, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality-json", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\quality.json")
    ap.add_argument("--out-dir", default=r"e:\antigravity\melody\figures_pub\out")
    args = ap.parse_args()

    apply_pub_style()
    q = json.loads(Path(args.quality_json).read_text(encoding="utf-8"))
    donors_meta, lodo_bin, lodo_cont = q["donors"], q["lodo_deltas"]["binary"], q["lodo_deltas"]["continuous"]
    mark_z = q["mark_level_quality"]["donor_mark_z"]
    donor_ids = sorted(donors_meta.keys(), key=lambda d: (0 if donors_meta[d]["panel"] == "macrophage" else 1, -lodo_cont[d]["delta_spearman"]))

    fig = plt.figure(figsize=(DOUBLE_COL_W, 4.65))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.0], width_ratios=[1.12, 1.0], hspace=0.32, wspace=0.30)

    # Panel a: Per-Donor Own vs LODO Reference (Single crisp zero line — fixed double-dash bug!)
    ax_a = fig.add_subplot(gs[0, 0])
    y = np.arange(len(donor_ids))
    ax_a.axvspan(-0.005, 0.005, color="#F3F5F7", zorder=0, label="±0.005 equivalence")
    ax_a.axvline(0.0, color=PAL["muted"], ls="--", lw=0.55, zorder=1)
    ax_a.axhline(2.5, color=PAL["border"], ls=":", lw=0.55)

    for i, did in enumerate(donor_ids):
        cb, cc = lodo_bin[did], lodo_cont[did]
        db, (lo_b, hi_b) = cb["delta_spearman"], cb["delta_spearman_ci95"]
        dc, (lo_c, hi_c) = cc["delta_spearman"], cc["delta_spearman_ci95"]
        ax_a.errorbar(db, i - 0.14, xerr=[[max(0, db - lo_b)], [max(0, hi_b - db)]],
                      fmt="o", color=PAL["blue"], markersize=3.0, elinewidth=0.72, capsize=1.4,
                      label="Binary input" if i == 0 else None, zorder=4)
        ax_a.errorbar(dc, i + 0.14, xerr=[[max(0, dc - lo_c)], [max(0, hi_c - dc)]],
                      fmt="s", color=PAL["teal"], markersize=2.9, elinewidth=0.72, capsize=1.4,
                      label="Continuous input" if i == 0 else None, zorder=4)

    ax_a.set_yticks(y)
    ax_a.set_yticklabels([f"{d}" for d in donor_ids], fontsize=5.3)
    ax_a.text(-0.031, 1.0, "Macrophage\n(n=3)", ha="left", va="center", fontsize=4.3, color=PAL["blue_dark"], fontweight="bold")
    ax_a.text(-0.031, 4.0, "Monocyte\n(n=3)", ha="left", va="center", fontsize=4.3, color=PAL["teal_dark"], fontweight="bold")
    ax_a.invert_yaxis(); ax_a.set_xlim(-0.032, 0.015); ax_a.set_ylim(5.65, -0.75)
    ax_a.set_xlabel("ΔSpearman (donor-matched − LODO ref., 95% CI)")
    ax_a.set_title("Donor-matched vs. LODO reference (8/12 ref ≥ own)", loc="left", pad=5)
    ax_a.legend(loc="upper left", fontsize=4.8, frameon=False)

    # Panel b: Own vs LODO Reference Scatter
    ax_b = fig.add_subplot(gs[0, 1])
    lo_lim, hi_lim = 0.558, 0.662
    ax_b.plot([lo_lim, hi_lim], [lo_lim, hi_lim], color=PAL["border"], ls="--", lw=0.60, zorder=1)
    for did in donor_ids:
        is_mac = donors_meta[did]["panel"] == "macrophage"
        ob, rb = lodo_bin[did]["own_spearman"], lodo_bin[did]["ref_spearman"]
        oc, rc = lodo_cont[did]["own_spearman"], lodo_cont[did]["ref_spearman"]
        ax_b.scatter([rb], [ob], s=15, marker="o" if is_mac else "^",
                     facecolor=PAL["blue"] if is_mac else PAL["white"], edgecolor=PAL["blue"], lw=0.65, zorder=3)
        ax_b.scatter([rc], [oc], s=15, marker="s" if is_mac else "D",
                     facecolor=PAL["teal"] if is_mac else PAL["white"], edgecolor=PAL["teal"], lw=0.65, zorder=4)
    ax_b.scatter([], [], color=PAL["blue"], marker="o", s=15, label="Macrophage (binary)")
    ax_b.scatter([], [], color=PAL["teal"], marker="s", s=15, label="Macrophage (cont.)")
    ax_b.scatter([], [], facecolor=PAL["white"], edgecolor=PAL["blue"], marker="^", s=15, lw=0.65, label="Monocyte (binary)")
    ax_b.scatter([], [], facecolor=PAL["white"], edgecolor=PAL["teal"], marker="D", s=15, lw=0.65, label="Monocyte (cont.)")
    ax_b.set_xlim(lo_lim, hi_lim); ax_b.set_ylim(lo_lim, hi_lim)
    ax_b.set_xlabel("LODO reference chromatin Spearman")
    ax_b.set_ylabel("Donor-matched chromatin Spearman")
    ax_b.set_title("Own vs. reference concordance (6 donors)", loc="left", pad=5)
    ax_b.text(0.05, 0.95, "Same-cell prediction r = 0.93–0.97\nZero-chromatin drop: −0.11 to −0.14",
              transform=ax_b.transAxes, va="top", ha="left", fontsize=4.8, color=PAL["muted"])
    ax_b.legend(loc="lower right", fontsize=4.7, frameon=False)

    # Panel c: Q_int Regression (Single crisp y=0 line!)
    ax_c = fig.add_subplot(gs[1, 0])
    q_int = np.array([donors_meta[d]["Q_int"] for d in donor_ids])
    d_cont = np.array([lodo_cont[d]["delta_spearman"] for d in donor_ids])
    d_bin = np.array([lodo_bin[d]["delta_spearman"] for d in donor_ids])
    r_cont, r_bin = pearsonr(q_int, d_cont)[0], pearsonr(q_int, d_bin)[0]
    rho_cont, rho_bin = spearmanr(q_int, d_cont).statistic, spearmanr(q_int, d_bin).statistic

    ax_c.axhline(0.0, color=PAL["muted"], ls="--", lw=0.55, zorder=1)
    xs = np.linspace(q_int.min() - 0.12, q_int.max() + 0.12, 60)
    yc_hat, yc_lo, yc_hi = _ols_ci_band(q_int, d_cont, xs)
    yb_hat, yb_lo, yb_hi = _ols_ci_band(q_int, d_bin, xs)
    ax_c.fill_between(xs, np.clip(yc_lo, -0.0265, 0.0125), np.clip(yc_hi, -0.0265, 0.0125), color=PAL["teal"], alpha=0.11, edgecolor="none", zorder=1)
    ax_c.fill_between(xs, np.clip(yb_lo, -0.0265, 0.0125), np.clip(yb_hi, -0.0265, 0.0125), color=PAL["blue"], alpha=0.08, edgecolor="none", zorder=1)
    ax_c.plot(xs, yc_hat, color=PAL["teal"], lw=0.95, zorder=2)
    ax_c.plot(xs, yb_hat, color=PAL["blue"], lw=0.85, ls=":", zorder=2)
    ax_c.scatter(q_int, d_bin, color=PAL["blue"], s=17, marker="o", edgecolor=PAL["white"], lw=0.35,
                 label=f"Binary (ρ={rho_bin:+.2f}, r={r_bin:+.2f})", zorder=3)
    ax_c.scatter(q_int, d_cont, color=PAL["teal"], s=18, marker="s", edgecolor=PAL["white"], lw=0.35,
                 label=f"Cont. (ρ={rho_cont:+.2f}, r={r_cont:+.2f})", zorder=4)
    for did, qi, dc in zip(donor_ids, q_int, d_cont):
        if did == "C0010K":
            ax_c.annotate(did, (qi, dc), xytext=(6, -8), textcoords="offset points", ha="left", fontsize=4.8, color=PAL["muted"])
        elif did == "C005VG":
            ax_c.annotate(did, (qi, dc), xytext=(0.14, -0.0155), textcoords="data", ha="left", va="center", fontsize=4.8, color=PAL["muted"],
                          arrowprops=dict(arrowstyle="-", lw=0.40, color=PAL["muted"]))
        elif did == "C001UY":
            ax_c.annotate(did, (qi, dc), xytext=(-14, 7), textcoords="offset points", ha="right", fontsize=4.8, color=PAL["muted"],
                          arrowprops=dict(arrowstyle="-", lw=0.40, color=PAL["muted"]))
    ax_c.set_xlim(-1.32, 0.86); ax_c.set_ylim(-0.027, 0.013)
    ax_c.set_xlabel("Chromatin panel-compatibility score ($Q_{\\mathrm{int}}$)")
    ax_c.set_ylabel("ΔSpearman (own − LODO ref.)")
    ax_c.set_title("Input quality vs. residual ΔSpearman", loc="left", pad=5)
    ax_c.legend(loc="upper left", fontsize=4.8, frameon=False)

    # Panel d: Per-mark quality z-score heatmap (crisp RdBu + white cell gridlines)
    ax_d = fig.add_subplot(gs[1, 1])
    marks = ["dnase", "h3k27ac", "h3k4me1", "h3k27me3"]
    zmat = np.array([[mark_z[d][m] for m in marks] for d in donor_ids])
    im = ax_d.imshow(zmat, cmap=CMAP_BIOPHYS_DIV, norm=TwoSlopeNorm(vmin=-1.6, vcenter=0.0, vmax=1.6), aspect="auto")
    for i in range(len(donor_ids)):
        for j in range(len(marks)):
            val = zmat[i, j]
            ax_d.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=4.9,
                      color=PAL["white"] if abs(val) > 0.95 else PAL["ink"])
    ax_d.set_xticks(np.arange(len(marks)))
    ax_d.set_xticklabels(["DNase /\nATAC", "H3K27ac", "H3K4me1", "H3K27me3"], fontsize=5.2)
    ax_d.set_yticks(np.arange(len(donor_ids)))
    ax_d.set_yticklabels([f"{d} ({'Mac' if donors_meta[d]['panel']=='macrophage' else 'Mono'})" for d in donor_ids], fontsize=5.0)
    add_heatmap_cell_grid(ax_d, len(donor_ids), len(marks), lw=0.55)
    ax_d.axhline(2.5, color=PAL["white"], lw=1.2)
    ax_d.set_title("Per-mark input quality z-score", loc="left", pad=5)
    cbar = fig.colorbar(im, ax=ax_d, fraction=0.05, pad=0.04, aspect=20)
    cbar.set_label("Quality z-score", fontsize=5.0)
    cbar.ax.tick_params(labelsize=4.8, length=1.5, width=0.4)
    cbar.outline.set_linewidth(0.4)

    place_aligned_panel_labels(fig, [(ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d")], x_pad=0.046, y_pad=0.012)
    out = save_pub_fig(fig, Path(args.out_dir), "ExtFig1_Donor_Quality_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
