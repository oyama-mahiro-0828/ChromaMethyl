"""Supplementary Figure 11 (Nature Biotechnology Style):
Row 1: 10-250 kb Cis-Co-Methylation Scatters (FOXA1, HNF4A, ERBB2, GATA3, ESR1) across 5 drivers.
Row 2: 1,000-iter Bootstrap 95% CI forest (f), 65 ATAC-only CUP cohort concordance (g),
       and CUP classifier posterior probability separation (h).
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle_pub import (
    DOUBLE_COL_W,
    PAL,
    apply_pub_style,
    place_aligned_panel_labels,
    save_pub_fig,
    style_box_frame,
)


def main() -> None:
    apply_pub_style()
    d = np.load(r"e:\antigravity\melody\out\extfig6_data.npz", allow_pickle=True)

    fig = plt.figure(figsize=(DOUBLE_COL_W, 4.70), facecolor=PAL["white"])
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.05], hspace=0.44)
    gs_r1 = gs[0].subgridspec(1, 5, wspace=0.40)
    gs_r2 = gs[1].subgridspec(1, 3, width_ratios=[1.10, 1.05, 0.95], wspace=0.44)

    # ── Row 1 (a-e): All 5 canonical drivers 10-250 kb cis-co-methylation ──
    scatter_cfgs = [
        ("a", "FOXA1", PAL["blue"]),
        ("b", "HNF4A", PAL["teal"]),
        ("c", "ERBB2", PAL["coral"]),
        ("d", "GATA3", "#7C3AED"),
        ("e", "ESR1", "#D97706"),
    ]
    axes_all = []
    for idx, (lbl, gene, col) in enumerate(scatter_cfgs):
        ax = fig.add_subplot(gs_r1[0, idx])
        axes_all.append((ax, lbl))
        ro, rp = d[f"{gene}_obs"], d[f"{gene}_oof"]
        r_val, p_val = pearsonr(ro, rp)
        ax.axhline(0, color="#E4E7EC", lw=0.45, zorder=1)
        ax.axvline(0, color="#E4E7EC", lw=0.45, zorder=1)
        lim = max(float(np.abs(ro).max()), float(np.abs(rp).max()), 0.35) * 1.12
        ax.plot([-lim, lim], [-lim, lim], color=PAL["border"], ls="--", lw=0.55, zorder=2)
        ax.scatter(ro, rp, s=7.0 if len(ro) < 100 else 4.2, color=col, alpha=0.68, edgecolors="none", zorder=3)
        m_fit, b_fit = np.polyfit(ro, rp, 1)
        xs = np.linspace(ro.min(), ro.max(), 50)
        ax.plot(xs, m_fit * xs + b_fit, color=PAL["spine"], lw=0.80, zorder=4)
        ax.text(0.05, 0.95, f"r = {r_val:.3f}\nP = {p_val:.1e}\nn = {len(ro)}",
                transform=ax.transAxes, ha="left", va="top", fontsize=4.1, color=PAL["ink"], linespacing=1.15)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("450K co-meth. r", fontsize=4.8)
        if idx == 0:
            ax.set_ylabel("OOF 5ch co-meth. r", fontsize=4.8)
        ax.set_title(f"{gene} (10–250 kb)", loc="left", pad=4, fontsize=5.4)
        style_box_frame(ax)

    # ── Panel f: 1,000-iter Bootstrap 95% CI across all 5 drivers ──
    ax_f = fig.add_subplot(gs_r2[0, 0])
    axes_all.append((ax_f, "f"))
    genes = ["FOXA1", "HNF4A", "ERBB2", "GATA3", "ESR1"]
    rng_b = np.random.default_rng(42)
    r_vals, ci_lo, ci_hi, ns = [], [], [], []
    for g in genes:
        ro_g, rp_g = np.asarray(d[f"{g}_obs"], dtype=float), np.asarray(d[f"{g}_oof"], dtype=float)
        rv = float(pearsonr(ro_g, rp_g).statistic)
        n_g = len(ro_g)
        idx_b = rng_b.integers(0, n_g, size=(1000, n_g))
        xb, yb = ro_g[idx_b], rp_g[idx_b]
        xb -= xb.mean(axis=1, keepdims=True)
        yb -= yb.mean(axis=1, keepdims=True)
        denom = np.sqrt((xb * xb).sum(axis=1) * (yb * yb).sum(axis=1))
        rb = np.where(denom > 1e-12, (xb * yb).sum(axis=1) / denom, rv)
        lo_g, hi_g = np.percentile(rb, [2.5, 97.5])
        r_vals.append(rv); ci_lo.append(float(lo_g)); ci_hi.append(float(hi_g)); ns.append(n_g)

    yf = np.arange(len(genes))
    ax_f.xaxis.grid(True, lw=0.40, color="#ECEFF3", zorder=0)
    ax_f.axvline(0.0, color="#AEB6C0", lw=0.55, ls="--", zorder=1)
    for i, (rv, lo_g, hi_g, nn) in enumerate(zip(r_vals, ci_lo, ci_hi, ns)):
        ax_f.plot([0.0, rv], [i, i], color="#B7CBE0", lw=0.85, ls=":", zorder=2)
        ax_f.plot([lo_g, hi_g], [i, i], color="#234870", lw=1.35, solid_capstyle="round", zorder=3)
        ax_f.plot([lo_g, lo_g], [i - 0.10, i + 0.10], color="#234870", lw=0.85, zorder=3)
        ax_f.plot([hi_g, hi_g], [i - 0.10, i + 0.10], color="#234870", lw=0.85, zorder=3)
        sz = 18.0 + 3.0 * np.sqrt(nn)
        ax_f.scatter([rv], [i], s=sz, color="#2D6FA8", edgecolors="#FFFFFF", linewidths=0.70, zorder=5)
        ax_f.text(max(hi_g, rv) + 0.03, i, f"{rv:.3f} (n={nn})", va="center", ha="left",
                  fontsize=4.3, color=PAL["ink"], fontweight="bold" if i == 0 else "normal")
    ax_f.invert_yaxis()
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels(genes, fontsize=4.9, fontstyle="italic")
    ax_f.set_xlim(-0.02, 1.18)
    ax_f.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_f.set_xlabel("Spatial concordance r (95% CI)")
    ax_f.set_title("10–250 kb cis-network fidelity", loc="left", pad=5)

    # ── Panel g: 65 ATAC-only CUP donors per-cohort concordance ──
    ax_g = fig.add_subplot(gs_r2[0, 1])
    axes_all.append((ax_g, "g"))
    y_po = np.array([str(x) for x in d["y_po"]])
    pred_po = np.array([str(x) for x in d["pred_po"]])
    prob_po = np.array(d["prob_po"], dtype=float)
    cohorts_po = ["BRCA", "COAD", "SKCM", "UCEC", "CHOL"]
    yg = np.arange(len(cohorts_po))
    matched_cnt, mismatch_cnt = [], []
    for c in cohorts_po:
        mask = y_po == c
        ok = int(np.sum(pred_po[mask] == y_po[mask]))
        bad = int(np.sum(mask)) - ok
        matched_cnt.append(ok)
        mismatch_cnt.append(bad)
    ax_g.barh(yg, matched_cnt, height=0.56, color=PAL["blue"], edgecolor="none", label="Matched clinical label", zorder=3)
    ax_g.barh(yg, mismatch_cnt, left=matched_cnt, height=0.56, color=PAL["coral"], edgecolor="none", label="Discordant", zorder=3)
    for i, (ok, bad) in enumerate(zip(matched_cnt, mismatch_cnt)):
        tot = ok + bad
        ax_g.text(tot + 0.6, i, f"{ok}/{tot} ({100*ok/tot:.0f}%)", va="center", ha="left", fontsize=4.3, color=PAL["ink"])
    ax_g.set_yticks(yg)
    ax_g.set_yticklabels(cohorts_po, fontsize=4.7)
    ax_g.invert_yaxis()
    ax_g.set_xlim(0, 40)
    ax_g.xaxis.grid(True, lw=0.40, color="#EEF2F6", zorder=0)
    ax_g.set_xlabel("ATAC-only donors (n = 65)")
    ax_g.set_title("CUP cohort concordance (59/65)", loc="left", pad=5)
    ax_g.legend(loc="lower right", fontsize=4.1, frameon=False)

    # ── Panel h: Posterior probability separation (Matched vs Discordant) ──
    ax_h = fig.add_subplot(gs_r2[0, 2])
    axes_all.append((ax_h, "h"))
    is_match = pred_po == y_po
    p_ok = prob_po[is_match]
    p_bad = prob_po[~is_match]
    rng_j = np.random.default_rng(7)
    bp = ax_h.boxplot([p_ok, p_bad], positions=[0, 1], widths=0.42, patch_artist=True,
                      showfliers=False, medianprops=dict(color=PAL["ink"], lw=1.1),
                      boxprops=dict(lw=0.7), whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
    bp["boxes"][0].set_facecolor("#BFDBFE")
    bp["boxes"][1].set_facecolor("#FECACA")
    ax_h.scatter(rng_j.normal(0, 0.06, len(p_ok)), p_ok, s=11, color=PAL["blue"], alpha=0.72, zorder=4)
    ax_h.scatter(rng_j.normal(1, 0.06, len(p_bad)), p_bad, s=14, color=PAL["coral"], alpha=0.85, zorder=4)
    ax_h.axhline(float(np.median(prob_po)), color=PAL["muted"], ls="--", lw=0.7, zorder=2)
    ax_h.text(0.5, 0.14, f"Overall med = {np.median(prob_po):.3f}", ha="center", fontsize=4.2, color=PAL["muted"])
    ax_h.set_xticks([0, 1])
    ax_h.set_xticklabels([f"Matched\n(n={len(p_ok)})", f"Discordant\n(n={len(p_bad)})"], fontsize=4.6)
    ax_h.set_ylim(0.05, 1.05)
    ax_h.yaxis.grid(True, lw=0.40, color="#EEF2F6", zorder=0)
    ax_h.set_ylabel("OOF classifier posterior")
    ax_h.set_title("CUP posterior confidence", loc="left", pad=5)

    place_aligned_panel_labels(fig, axes_all, x_pad=0.042, y_pad=0.015)
    out = save_pub_fig(fig, Path(r"e:\antigravity\melody\figures_pub\out"), "ExtFig6_LongRange_CUP_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
