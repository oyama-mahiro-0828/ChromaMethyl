#!/usr/bin/env python3
"""Figure 5 (ChromaMethyl Editorial Style): Cross-Cancer LOCO, External AML Calibration,
ENCODE Cell-Line Transfer, Tumour Purity, Copy-Number (GISTIC FGA), Clinical Stages & CpG Win Rate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from figstyle_pub import (
    COHORT6_PAL,
    DOUBLE_COL_W,
    HIERA_BLUE_SEQ,
    PAL,
    apply_pub_style,
    place_aligned_panel_labels,
    save_pub_fig,
    style_box_frame,
)


def _draw_tertile_panel(
    ax: plt.Axes,
    pts: pd.DataFrame,
    curves: pd.DataFrame,
    axis_name: str,
    x_col: str,
    title: str,
    stat_text: str,
    stat_col: str,
    show_legend: bool = True,
) -> None:
    sub = pts[[x_col, "delta_sp", "cohort"]].dropna().copy()
    sub["tertile"] = pd.qcut(sub[x_col], q=3, labels=[0, 1, 2]).astype(int)
    rng = np.random.default_rng(77)

    for t_idx in (0, 1, 2):
        vals = sub.loc[sub["tertile"] == t_idx, "delta_sp"].to_numpy()
        cohs = sub.loc[sub["tertile"] == t_idx, "cohort"].to_numpy()
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        iqr = q3 - q1
        wlo = np.min(vals[vals >= q1 - 1.5 * iqr])
        whi = np.max(vals[vals <= q3 + 1.5 * iqr])

        ax.plot([t_idx, t_idx], [wlo, whi], color=PAL["border"], lw=0.55, zorder=1)
        ax.add_patch(plt.Rectangle((t_idx - 0.20, q1), 0.40, q3 - q1,
                                   facecolor="none", edgecolor=PAL["border"], lw=0.55, zorder=2))
        ax.plot([t_idx - 0.20, t_idx + 0.20], [med, med], color=PAL["slate"], lw=0.75, zorder=2)

        jx = t_idx + rng.uniform(-0.14, 0.14, size=len(vals))
        c_arr = [COHORT6_PAL.get(c, PAL["slate"]) for c in cohs]
        ax.scatter(jx, vals, c=c_arr, s=3.4, alpha=0.35, edgecolors="none", zorder=3)

    c_t = curves[(curves["axis"] == axis_name) & (curves["bin_type"] == "tertile")].sort_values("bin")
    xs = np.arange(len(c_t))
    raw_y, raw_lo, raw_hi = c_t["delta_sp"].to_numpy(), c_t["delta_sp_lo"].to_numpy(), c_t["delta_sp_hi"].to_numpy()
    adj_y = c_t["delta_sp_adjusted"].to_numpy()

    ax.errorbar(xs - 0.08, raw_y, yerr=[raw_y - raw_lo, raw_hi - raw_y],
                fmt="o-", color=PAL["blue"], lw=1.0, markersize=3.2, elinewidth=0.75, capsize=1.6,
                label="Raw mean (95% CI)", zorder=5)
    ax.plot(xs + 0.08, adj_y, marker="D", color=PAL["coral"], lw=0.95, ls="--", markersize=2.8,
            label="Covariate-adjusted", zorder=6)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["T1 (low)", "T2 (mid)", "T3 (high)"], fontsize=5.2)
    ax.set_xlim(-0.48, 2.48)
    ax.set_ylim(-0.004, 0.174)
    ax.set_ylabel("Per-patient ΔSpearman (5ch − 4ch)")
    ax.set_title(title, loc="left", pad=5)
    ax.text(0.96, 0.95, stat_text, transform=ax.transAxes, ha="right", va="top",
            fontsize=4.9, color=stat_col)
    if show_legend:
        ax.legend(loc="upper left", fontsize=4.7, frameon=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-json", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\tcga_atac_full.json")
    ap.add_argument("--cal-json", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\tcga_external_calibration.json")
    ap.add_argument("--cellline-json", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\tcga_cellline_3lines.json")
    ap.add_argument("--pts-csv", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\tcga_purity_cnv_patient_points.csv")
    ap.add_argument("--curves-csv", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\tcga_purity_cnv_figure_data.csv")
    ap.add_argument("--out-dir", default=r"e:\antigravity\melody\figures_pub\out")
    args = ap.parse_args()

    apply_pub_style()
    taf = json.loads(Path(args.full_json).read_text(encoding="utf-8"))
    cal = json.loads(Path(args.cal_json).read_text(encoding="utf-8"))
    cl = json.loads(Path(args.cellline_json).read_text(encoding="utf-8"))
    pts = pd.read_csv(args.pts_csv)
    curves = pd.read_csv(args.curves_csv)

    fig = plt.figure(figsize=(DOUBLE_COL_W, 7.25))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.00, 1.02, 1.02], hspace=0.46, wspace=0.62)

    # Panel a: 6-Cancer LOCO Scatter (Short clean title — zero overlap with 'b'; pure white interior!)
    ax_a = fig.add_subplot(gs[0, 0:2])
    l5, l4 = taf["loco"]["5ch"], taf["loco"]["4ch"]
    cancers_loco = sorted(l5.keys(), key=lambda c: l5[c]["test_macro_spearman"], reverse=True)
    s5_l = np.array([l5[c]["test_macro_spearman"] for c in cancers_loco])
    s4_l = np.array([l4[c]["test_macro_spearman"] for c in cancers_loco])
    lo_l, hi_l = 0.725, 0.885

    ax_a.plot([lo_l, hi_l], [lo_l, hi_l], color=PAL["border"], ls="--", lw=0.65, zorder=1)
    for c, v4, v5 in zip(cancers_loco, s4_l, s5_l):
        col = COHORT6_PAL.get(c, PAL["blue"])
        ax_a.scatter([v4], [v5], s=22, color=col, alpha=0.92, edgecolor=PAL["white"], lw=0.40, zorder=4)
    offsets_l = {
        "LUAD": (10, 4), "KIRP": (4, 18), "BRCA": (-2, -16),
        "PRAD": (12, -8), "COAD": (2, 16), "STAD": (10, -10),
    }
    for c, v4, v5 in zip(cancers_loco, s4_l, s5_l):
        dx, dy = offsets_l.get(c, (8, 4))
        ax_a.annotate(c, (v4, v5), xytext=(dx, dy), textcoords="offset points",
                      fontsize=4.6, color=PAL["ink"], ha="left" if dx >= 0 else "right",
                      arrowprops=dict(arrowstyle="-", lw=0.38, color=PAL["muted"]))
    ax_a.text(0.95, 0.06, "6/6 unseen cancers\nmean Δ = +0.067", transform=ax_a.transAxes,
              ha="right", va="bottom", fontsize=4.6, color=PAL["blue_dark"], linespacing=1.18)
    ax_a.set_xlim(lo_l, hi_l); ax_a.set_ylim(lo_l, hi_l)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_xlabel("4ch DNA-only Spearman")
    ax_a.set_ylabel("5ch ATAC Spearman")
    ax_a.set_title("Unseen-cancer transfer (LOCO)", loc="left", pad=5)

    # Panel b: External AML WGBS Transfer (450K-compatible primary vs. all-CpG + self-z sensitivity; n = 12)
    ax_b = fig.add_subplot(gs[0, 2:4])
    dom_x = np.array([0.0, 1.0])
    w_b = 0.21
    aml_bars = [
        ("5ch zero",     [0.5149, 0.3738], HIERA_BLUE_SEQ[0], -1.5 * w_b),
        ("4ch DNA",      [0.5717, 0.4066], HIERA_BLUE_SEQ[1], -0.5 * w_b),
        ("5ch real",     [0.6264, 0.4248], HIERA_BLUE_SEQ[2], +0.5 * w_b),
        ("5ch self-z*",  [0.6410, 0.4573], HIERA_BLUE_SEQ[3], +1.5 * w_b),
    ]
    for lbl, vals, col, dx in aml_bars:
        ax_b.bar(dom_x + dx, vals, width=w_b * 0.88, color=col, edgecolor="none", label=lbl, zorder=3)
    for d_i, (sp_r, sp_sz) in enumerate([(0.6264, 0.6410), (0.4248, 0.4573)]):
        ax_b.text(d_i + 0.5 * w_b, sp_r + 0.012, f"{sp_r:.3f}", ha="center", va="bottom",
                  fontsize=4.2, fontweight="bold", color=PAL["ink"])
        ax_b.text(d_i + 1.5 * w_b, sp_sz + 0.012, f"{sp_sz:.3f}", ha="center", va="bottom",
                  fontsize=4.0, color=PAL["blue_dark"])
    ax_b.text(0.04, 0.94, "450K: +0.111 vs zero\n+0.055 vs 4ch (~1.35k)",
              transform=ax_b.transAxes, ha="left", va="top",
              fontsize=4.15, color=PAL["blue_dark"], linespacing=1.16)
    ax_b.set_xticks(dom_x)
    ax_b.set_xticklabels(["450K-comp.\n(~1,350 CpG)", "all-CpG\n(~40,170 CpG)"], fontsize=4.5)
    ax_b.set_xlim(-0.52, 1.52); ax_b.set_ylim(0.0, 0.80)
    ax_b.set_ylabel("Macro WGBS Spearman (n = 12)")
    ax_b.set_title("External AML WGBS transfer", loc="left", pad=13)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.50, 1.00), ncol=2, fontsize=3.85, handletextpad=0.22, columnspacing=0.45, frameon=False)

    # Panel c: ENCODE Cell Lines on 450K-compatible domain (with all-CpG sensitivity noted)
    ax_c = fig.add_subplot(gs[0, 4:6])
    lines = ["A549", "HepG2", "K562"]
    line_lbls = ["A549\n(lung)", "HepG2\n(liver)", "K562\n(blood)"]
    res_450k = {
        "A549":  {"zero": 0.4167, "dna4": 0.4574, "real": 0.5870, "all": 0.3869},
        "HepG2": {"zero": 0.2895, "dna4": 0.3143, "real": 0.5008, "all": 0.3964},
        "K562":  {"zero": 0.2773, "dna4": 0.3267, "real": 0.3824, "all": 0.2478},
    }
    xc = np.arange(len(lines))
    w_bar = 0.24
    arms_c = [
        ("zero", "5ch zero-ATAC", HIERA_BLUE_SEQ[0], -w_bar),
        ("dna4", "4ch DNA-only", HIERA_BLUE_SEQ[1], 0.0),
        ("real", "5ch real (450K)", HIERA_BLUE_SEQ[3], +w_bar),
    ]
    for key, lbl, col, dx in arms_c:
        vals = [res_450k[ln][key] for ln in lines]
        ax_c.bar(xc + dx, vals, width=w_bar * 0.88, color=col, edgecolor="none", label=lbl, zorder=3)
    for i, ln in enumerate(lines):
        vr = res_450k[ln]["real"]
        va = res_450k[ln]["all"]
        ax_c.text(i + w_bar, vr + 0.012, f"{vr:.3f}", ha="center", va="bottom",
                  fontsize=4.4, fontweight="bold", color=PAL["ink"])
        ax_c.scatter([i + w_bar], [va], s=14, marker="D", facecolor=PAL["white"],
                     edgecolor=PAL["blue_dark"], lw=0.65, zorder=5,
                     label="5ch all-CpG" if i == 0 else None)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(line_lbls, fontsize=5.0)
    ax_c.set_xlim(-0.52, 2.52); ax_c.set_ylim(0.0, 0.72)
    ax_c.set_ylabel("Per-line WGBS Spearman")
    ax_c.set_title("ENCODE WGBS (450K-comp.)", loc="left", pad=5)
    ax_c.legend(loc="upper right", ncol=2, fontsize=3.9, handletextpad=0.22, columnspacing=0.45, frameon=False)

    # Panels d, e, f
    gs_bot = gs[1, :].subgridspec(1, 3, width_ratios=[1.0, 0.96, 1.06], wspace=0.52)
    ax_d = fig.add_subplot(gs_bot[0, 0])
    _draw_tertile_panel(ax_d, pts, curves, "purity", "purity", "Tumour purity stratification", "ρ = +0.32\nP = 0.0012", PAL["blue_dark"], True)

    ax_e = fig.add_subplot(gs_bot[0, 1])
    _draw_tertile_panel(ax_e, pts, curves, "cnv_fga", "cnv_fga", "Copy-number burden (GISTIC FGA)", "β = +0.0054\nP = 0.48 (n.s.)", PAL["muted"], False)
    ax_e.set_ylabel("")

    ax_f = fig.add_subplot(gs_bot[0, 2])
    ols_rows = [
        ("Unadjusted\n(n = 169)", 0.0665, 0.0626, 0.0707, PAL["slate"]),
        ("Val + test\n(n = 48)", 0.0646, 0.0585, 0.0708, PAL["sky"]),
        ("+Purity/ploidy\n+clinical", 0.0677, 0.0594, 0.0767, PAL["blue"]),
        ("+Purity/FGA\n+clinical", 0.0709, 0.0619, 0.0792, PAL["blue_dark"]),
    ]
    yf = np.arange(len(ols_rows))
    ax_f.axvline(0.0665, color=PAL["border"], ls="--", lw=0.60, zorder=1)
    for i, (lbl, est, lo, hi, col) in enumerate(ols_rows):
        ax_f.errorbar(est, i, xerr=[[est - lo], [hi - est]], fmt="D" if i >= 2 else "o",
                      color=col, markersize=3.2, elinewidth=0.80, capsize=1.6, zorder=4)
        ax_f.text(hi + 0.0012, i, f"+{est:.4f}", va="center", ha="left", fontsize=4.5, color=PAL["ink"])
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels([r[0] for r in ols_rows], fontsize=4.7)
    ax_f.invert_yaxis()
    ax_f.set_xlim(0.052, 0.091); ax_f.set_ylim(3.55, -0.55)
    ax_f.set_xlabel("Adjusted ΔSpearman (95% CI)")
    ax_f.set_title("Multivariable covariate adjustment", loc="left", pad=5)

    # Row 3: Panels g, h, i
    gs_r3 = gs[2, :].subgridspec(1, 3, width_ratios=[1.48, 0.88, 0.96], wspace=0.42)
    gs_g = gs_r3[0, 0].subgridspec(2, 3, hspace=0.46, wspace=0.22)
    coh6_list = ["BRCA", "COAD", "KIRP", "LUAD", "PRAD", "STAD"]
    pts_rows = pts.to_dict("records")
    ax_g0 = None
    for idx_c, ck in enumerate(coh6_list):
        rr, cc = divmod(idx_c, 3)
        ax_m = fig.add_subplot(gs_g[rr, cc])
        if idx_c == 0:
            ax_g0 = ax_m
        sub = [r for r in pts_rows if str(r.get("cohort", r.get("cancer", ""))) == ck and np.isfinite(float(r.get("purity", np.nan)))]
        xp = np.array([float(r["purity"]) for r in sub])
        yp = np.array([float(r["delta_sp"]) for r in sub])
        col_c = COHORT6_PAL.get(ck, PAL["blue"])
        ax_m.scatter(xp, yp, s=6.5, color=col_c, alpha=0.72, edgecolors="none", zorder=3)
        if len(xp) >= 4:
            cf = np.polyfit(xp, yp, 1)
            xline = np.linspace(xp.min(), xp.max(), 20)
            ax_m.plot(xline, np.polyval(cf, xline), color=PAL["spine"], lw=0.70, ls="--", zorder=4)
            rho_c = spearmanr(xp, yp).statistic
            ax_m.text(0.95, 0.07, f"ρ={rho_c:+.2f}", transform=ax_m.transAxes,
                      ha="right", va="bottom", fontsize=4.0, color=col_c,
                      bbox=dict(fc=PAL["white"], ec="none", alpha=0.95, pad=0.6), zorder=5)
        ax_m.set_title(f"{ck} (n={len(xp)})", fontsize=4.5, pad=2)
        ax_m.tick_params(labelsize=3.9)
        ax_m.set_xlim(0.15, 1.02); ax_m.set_ylim(0.01, 0.14)
        style_box_frame(ax_m)
        if cc == 0:
            ax_m.set_ylabel("ΔSp", fontsize=4.4)
        else:
            ax_m.set_yticklabels([])
        if rr == 1:
            ax_m.set_xlabel("Purity", fontsize=4.4)
        else:
            ax_m.set_xticklabels([])

    # Panel h: Clinical Stage I-IV Individual Patients + Mean ± 95% CI Trajectory (zero default boxplots!)
    from scipy.stats import kruskal
    ax_h = fig.add_subplot(gs_r3[0, 1])
    st_labels = [("1", "I"), ("2", "II"), ("3", "III"), ("4", "IV")]
    st_groups, st_means, st_cis, st_xt = [], [], [], []
    rng_s = np.random.default_rng(29)
    for idx_s, (sk, slbl) in enumerate(st_labels):
        vals_s = np.array([float(r["delta_sp"]) for r in pts_rows if str(int(r.get("stage_cat", -1))) == sk], dtype=float)
        st_groups.append(vals_s)
        mu_s = float(vals_s.mean())
        ci_s = 1.96 * float(vals_s.std(ddof=1)) / np.sqrt(max(len(vals_s), 1))
        st_means.append(mu_s); st_cis.append(ci_s)
        xj = idx_s + rng_s.uniform(-0.18, 0.18, size=len(vals_s))
        ax_h.scatter(xj, vals_s, s=5.2, color="#6A93C2", alpha=0.32, edgecolors="none", zorder=2)
        st_xt.append(f"{slbl}\n(n={len(vals_s)})")
    all_s = np.concatenate(st_groups)
    ax_h.axhline(float(all_s.mean()), color="#B9C4D0", ls="--", lw=0.60, zorder=1)
    xs_s = np.arange(4, dtype=float)
    ax_h.plot(xs_s, st_means, color="#1C3F6E", lw=1.05, zorder=4)
    ax_h.errorbar(
        xs_s, st_means, yerr=st_cis, fmt="o", color="#1C3F6E",
        mfc=PAL["white"], mec="#1C3F6E", mew=0.95, ms=3.8,
        elinewidth=1.0, capsize=2.2, capthick=0.85, zorder=5,
    )
    kw_p = float(kruskal(*st_groups).pvalue)
    ax_h.text(0.96, 0.96, f"KW P = {kw_p:.2f}", transform=ax_h.transAxes,
              ha="right", va="top", fontsize=4.3, color=PAL["muted"])
    ax_h.set_xticks(xs_s)
    ax_h.set_xticklabels(st_xt, fontsize=4.35)
    ax_h.set_xlim(-0.48, 3.48)
    ax_h.set_ylim(-0.005, 0.162)
    ax_h.set_xlabel("Clinical stage")
    ax_h.set_ylabel("Per-patient ΔSpearman")
    ax_h.set_title("Stage invariance (mean ± 95% CI)", loc="left", pad=4)

    # Panel i: Per-Patient CpG Win Rate
    ax_i = fig.add_subplot(gs_r3[0, 2])
    for ck in coh6_list:
        sub = [r for r in pts_rows if str(r.get("cohort", r.get("cancer", ""))) == ck]
        xf = np.array([float(r["frac_cpg_improved"]) * 100.0 for r in sub])
        yf_i = np.array([float(r["delta_sp"]) for r in sub])
        ax_i.scatter(xf, yf_i, s=8.5, color=COHORT6_PAL.get(ck, PAL["blue"]), alpha=0.76, edgecolor=PAL["white"], lw=0.22, zorder=3)
    ax_i.axvline(50.0, color=PAL["border"], ls="--", lw=0.55, zorder=1)
    ax_i.set_xlabel("CpGs improved per patient (%)")
    ax_i.set_ylabel("Per-patient ΔSpearman")
    ax_i.set_title("Per-patient CpG win rate", loc="left", pad=4)

    coh_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=col, markeredgecolor="none",
                   markersize=4.2, alpha=0.85, label=coh)
        for coh, col in COHORT6_PAL.items()
    ]
    fig.subplots_adjust(bottom=0.075)
    fig.legend(handles=coh_handles, loc="lower center", bbox_to_anchor=(0.50, 0.004),
               ncol=6, fontsize=4.8, handletextpad=0.22, columnspacing=0.95, frameon=False)

    place_aligned_panel_labels(fig, [
        (ax_a, "a"), (ax_b, "b"), (ax_c, "c"),
        (ax_d, "d"), (ax_e, "e"), (ax_f, "f"),
        (ax_g0, "g"), (ax_h, "h"), (ax_i, "i"),
    ], x_pad=0.044, y_pad=0.010, row_tol=0.05)

    out = save_pub_fig(fig, Path(args.out_dir), "Fig5_CrossContext_Purity_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
