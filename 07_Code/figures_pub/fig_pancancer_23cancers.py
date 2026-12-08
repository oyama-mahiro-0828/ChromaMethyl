#!/usr/bin/env python3
"""Figure 4 (ChromaMethyl Editorial Style): Pan-Cancer 23-Cancer Methylome Completion,
Paired Patients, Chromatin-Class ΔMSE, 169-Patient Joint KDE, 5-Fold OOF, Waterfall, and 23-Cohort Density Grid.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, wilcoxon

from figstyle_pub import (
    CMAP_BIOPHYS_SEQ,
    COHORT6_PAL,
    DOUBLE_COL_W,
    PAL,
    apply_pub_style,
    draw_stat_bracket,
    place_aligned_panel_labels,
    save_pub_fig,
    style_box_frame,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pc-json", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\tcga_pancancer339.json")
    ap.add_argument("--bio-json", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\tcga_atac_biology.json")
    ap.add_argument("--pts-csv", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\tcga_purity_cnv_patient_points.csv")
    ap.add_argument("--oof-summary", default="")
    ap.add_argument("--out-dir", default=r"e:\antigravity\melody\figures_pub\out")
    args = ap.parse_args()

    apply_pub_style()
    pc = json.loads(Path(args.pc_json).read_text(encoding="utf-8"))
    bio = json.loads(Path(args.bio_json).read_text(encoding="utf-8"))
    pts = pd.read_csv(args.pts_csv)

    r5, r4 = pc["results"]["5ch"], pc["results"]["4ch"]
    use_oof = bool(args.oof_summary and Path(args.oof_summary).exists())
    if use_oof:
        oof = json.loads(Path(args.oof_summary).read_text(encoding="utf-8"))
        per_c5 = {c: v["macro_spearman"] for c, v in oof["per_cohort"].items()}
        n_c = {c: v.get("n_donors", 0) for c, v in oof["per_cohort"].items()}
        macro5, tag_lbl, stem = oof["full_genome_macro_spearman"], "5ch OOF", "Fig4_PanCancer_23Cancers_OOF_NC"
    else:
        per_c5 = {c: v["macro_spearman"] for c, v in r5["test_per_cancer"].items()}
        n_c = {c: v.get("n_patients", v.get("n", 0)) for c, v in r5["test_per_cancer"].items()}
        macro5, tag_lbl, stem = r5["test_macro_spearman"], "5ch ATAC", "Fig4_PanCancer_23Cancers_NC"

    per_c4 = {c: v["macro_spearman"] for c, v in r4["test_per_cancer"].items()}
    macro4 = r4["test_macro_spearman"]
    cancers = sorted(per_c5.keys(), key=lambda c: per_c5[c], reverse=True)
    n_up_c = sum(per_c5[c] > per_c4[c] for c in cancers)
    rare_set = set(r5.get("rare_cancers", []))

    fig = plt.figure(figsize=(DOUBLE_COL_W, 12.25))
    gs = fig.add_gridspec(5, 3, height_ratios=[0.94, 0.95, 0.92, 2.08, 1.42], width_ratios=[1.05, 1.00, 1.08], hspace=0.46, wspace=0.48)

    # Panel a: 23 TCGA Cancers y = x Scatter (Pure white interior, small crisp dots, non-colliding leaders!)
    ax_a = fig.add_subplot(gs[0, 0])
    s5 = np.array([per_c5[c] for c in cancers])
    s4 = np.array([per_c4[c] for c in cancers])
    lo_a, hi_a = 0.725, 0.892
    ax_a.plot([lo_a, hi_a], [lo_a, hi_a], color=PAL["border"], ls="--", lw=0.65, zorder=1)
    for c, v4, v5 in zip(cancers, s4, s5):
        is_r = (c in rare_set) or (n_c.get(c, 0) <= 2)
        col = PAL["amber"] if is_r else PAL["blue"]
        sz = 14 + min(n_c.get(c, 1) * 3.0, 24)
        ax_a.scatter([v4], [v5], s=sz, color=col, alpha=0.88, edgecolor=PAL["white"], lw=0.35, zorder=4)

    for cname, (tx, ty) in [("MESO", (0.836, 0.882)), ("LUAD", (0.862, 0.858)), ("COAD", (0.742, 0.808)), ("LGG", (0.790, 0.785))]:
        if cname in per_c5:
            ci = cancers.index(cname)
            ax_a.annotate(cname, (s4[ci], s5[ci]), xytext=(tx, ty), textcoords="data",
                          fontsize=4.5, color=PAL["ink"], ha="center", va="center",
                          arrowprops=dict(arrowstyle="-", lw=0.38, color=PAL["muted"]))
    ax_a.scatter([], [], s=18, color=PAL["blue"], edgecolor=PAL["white"], lw=0.3, label="Common (n ≥ 10)")
    ax_a.scatter([], [], s=18, color=PAL["amber"], edgecolor=PAL["white"], lw=0.3, label="Rare (n < 10)")
    ax_a.text(0.05, 0.95, f"{n_up_c}/{len(cancers)} cohorts\nΔ = +{macro5 - macro4:.3f}",
              transform=ax_a.transAxes, ha="left", va="top", fontsize=4.7, color=PAL["blue_dark"], linespacing=1.18)
    ax_a.set_xlim(lo_a, hi_a); ax_a.set_ylim(lo_a, hi_a)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_xlabel("4ch DNA-only Spearman")
    ax_a.set_ylabel(f"{tag_lbl} Spearman")
    ax_a.set_title("Per-cancer accuracy (23 cohorts)", loc="left", pad=5)
    ax_a.legend(loc="lower right", fontsize=4.5, frameon=False)

    # Panel b: Paired Slopegraph + Hairline Flanking Boxplots (n = 54)
    ax_b = fig.add_subplot(gs[0, 1])
    common_pts = sorted(set(r5["test_per_patient"].keys()) & set(r4["test_per_patient"].keys()))
    p4_vals = np.array([r4["test_per_patient"][k]["spearman"] for k in common_pts])
    p5_vals = np.array([r5["test_per_patient"][k]["spearman"] for k in common_pts])
    x_l, x_r = 0.12, 0.88
    for v4, v5 in zip(p4_vals, p5_vals):
        ax_b.plot([x_l, x_r], [v4, v5], color=PAL["border"], lw=0.40, alpha=0.65, zorder=2)
    ax_b.scatter(np.full_like(p4_vals, x_l), p4_vals, s=8.0, color=PAL["slate"], alpha=0.80, edgecolors="none", zorder=3)
    ax_b.scatter(np.full_like(p5_vals, x_r), p5_vals, s=8.0, color=PAL["blue"], alpha=0.85, edgecolors="none", zorder=3)
    for pos_x, arr, fcol, ecol in [(-0.14, p4_vals, PAL["grey_light"], PAL["slate"]),
                                   (1.14, p5_vals, PAL["blue_light"], PAL["blue_dark"])]:
        ax_b.boxplot([arr], positions=[pos_x], widths=0.17, patch_artist=True, showfliers=False, zorder=4,
                     boxprops=dict(facecolor=fcol, edgecolor=ecol, lw=0.55),
                     medianprops=dict(color=PAL["ink"], lw=1.0),
                     whiskerprops=dict(color=ecol, lw=0.55), capprops=dict(color=ecol, lw=0.55))
    draw_stat_bracket(ax_b, 0.0, 1.0, 0.902, 0.011, "54/54 ($P = 1.6 \\times 10^{-10}$)", fontsize=4.6)
    ax_b.set_xticks([0.0, 1.0])
    ax_b.set_xticklabels(["4ch\n(DNA-only)", "5ch\n(DNA+ATAC)"], fontsize=5.0)
    ax_b.set_xlim(-0.42, 1.42); ax_b.set_ylim(0.695, 0.960)
    ax_b.set_ylabel("Per-patient Spearman")
    ax_b.set_title("Paired held-out patients (n = 54)", loc="left", pad=5)

    # Panel c: 7 Chromatin Classes ΔMSE (Clean lollipop/CI without duplicate % labels — % lives in Panel h!)
    ax_c = fig.add_subplot(gs[0, 2])
    by_cls = bio["per_window"]["by_class"]
    cls_order = [
        ("proximal_enhancer", "Prox. enh.", PAL["blue"]),
        ("distal_active", "Distal active", PAL["blue"]),
        ("mixed", "Mixed", PAL["sky"]),
        ("promoter", "Promoter", PAL["sky"]),
        ("other_cCRE", "Other cCRE", PAL["teal"]),
        ("cpg_island", "CpG island", PAL["teal"]),
        ("quiescent", "Quiescent", PAL["grey"]),
    ]
    yc = np.arange(len(cls_order))
    for i, (ck, clbl, col) in enumerate(cls_order):
        rec = by_cls[ck]
        est, (lo, hi) = rec["delta_mse_mean"], rec["delta_mse_ci95"]
        ax_c.plot([0.0, est], [i, i], color=col, lw=1.15, alpha=0.50, zorder=2)
        ax_c.errorbar(est, i, xerr=[[est - lo], [hi - est]], fmt="o", color=col,
                      markersize=3.2, elinewidth=0.72, capsize=1.4, zorder=4)
        ax_c.text(hi + 0.0012, i, f"{est*1e3:.1f}", va="center", ha="left", fontsize=4.4, color=PAL["muted"])
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([c[1] for c in cls_order], fontsize=5.0)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, 0.042)
    ax_c.set_xlabel(r"Mean $\Delta$MSE (95% CI; labels $\times 10^{-3}$)")
    ax_c.set_title("Chromatin-class ΔMSE gain", loc="left", pad=5)

    # Panel d: Joint Per-Patient ΔSp vs ΔMAE + Marginal KDEs
    gs_j = gs[1, 0].subgridspec(2, 2, width_ratios=[4.3, 1.0], height_ratios=[1.0, 4.3], hspace=0.05, wspace=0.05)
    ax_d = fig.add_subplot(gs_j[1, 0])
    ax_dx = fig.add_subplot(gs_j[0, 0], sharex=ax_d)
    ax_dy = fig.add_subplot(gs_j[1, 1], sharey=ax_d)
    for coh, col in COHORT6_PAL.items():
        sub = pts[pts["cohort"] == coh]
        ax_d.scatter(sub["delta_sp"], sub["delta_mae"], s=10, color=col, alpha=0.78, edgecolor=PAL["white"], lw=0.22, label=coh, zorder=4)
    ax_d.axvline(0.0, color=PAL["border"], lw=0.50, ls="--")
    ax_d.axhline(0.0, color=PAL["border"], lw=0.50, ls="--")
    ax_d.set_xlim(-0.006, 0.155)
    ax_d.set_xlabel("Per-patient ΔSpearman")
    ax_d.set_ylabel("Per-patient ΔMAE (4ch − 5ch)")
    ax_d.legend(loc="lower right", fontsize=4.6, ncol=2, handletextpad=0.20, columnspacing=0.45, markerscale=0.85)
    ax_d.text(0.06, 0.94, f"{int((pts['delta_sp']>0).sum())}/{len(pts)} (6 cancers)", transform=ax_d.transAxes,
              fontsize=4.7, color=PAL["blue_dark"], va="top", ha="left")
    xs = np.linspace(pts["delta_sp"].min() - 0.01, pts["delta_sp"].max() + 0.01, 100)
    ys = np.linspace(pts["delta_mae"].min() - 0.005, pts["delta_mae"].max() + 0.005, 100)
    kx, ky = gaussian_kde(pts["delta_sp"])(xs), gaussian_kde(pts["delta_mae"])(ys)
    ax_dx.fill_between(xs, 0, kx, color=PAL["blue"], alpha=0.22, edgecolor="none")
    ax_dx.plot(xs, kx, color=PAL["blue"], lw=0.75); ax_dx.axis("off")
    ax_dx.set_title("Per-patient ΔSpearman vs. ΔMAE", loc="left", pad=4)
    ax_dy.fill_betweenx(ys, 0, ky, color=PAL["blue"], alpha=0.22, edgecolor="none")
    ax_dy.plot(ky, ys, color=PAL["blue"], lw=0.75); ax_dy.axis("off")

    # Panel e: Strict 5-Fold OOF Stability (zoomed x-axis + all 7 bars labeled cleanly!)
    ax_e = fig.add_subplot(gs[1, 1])
    oof_slices = [
        ("6-cancer (n=24)", 0.8491, PAL["teal"]),
        ("All 23 (n=54)", 0.8432, PAL["teal"]),
        ("OOF test-54", 0.8402, PAL["blue"]),
        ("OOF all 339", 0.8384, PAL["blue"]),
        ("OOF 473k CpGs", 0.8374, PAL["blue"]),
        ("Rare <10 (n=15)", 0.8342, PAL["amber"]),
        ("4ch DNA (n=54)", 0.7848, PAL["grey"]),
    ]
    ye = np.arange(len(oof_slices))
    ax_e.axvline(0.8340, color=PAL["border"], ls=":", lw=0.55, zorder=1)
    ax_e.axvline(0.8407, color=PAL["border"], ls=":", lw=0.55, zorder=1)
    ax_e.barh(ye, [x[1] for x in oof_slices], height=0.50, color=[x[2] for x in oof_slices], edgecolor="none", zorder=3)
    for i, (lbl, v, _) in enumerate(oof_slices):
        ax_e.text(v + 0.0025, i, f"{v:.3f}", va="center", ha="left", fontsize=4.4, color=PAL["ink"], zorder=6)
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([x[0] for x in oof_slices], fontsize=4.6)
    ax_e.invert_yaxis()
    ax_e.set_xlim(0.74, 0.880)
    ax_e.set_xticks([0.75, 0.80, 0.85])
    ax_e.set_ylim(6.7, -0.65)
    ax_e.set_xlabel("Macro Spearman correlation")
    ax_e.set_title("Strict 5-fold OOF stability", loc="left", pad=4)

    # Panel f: Cohort MAE vs Spearman (Fixed PRAD y-axis collision!)
    ax_f = fig.add_subplot(gs[1, 2])
    tot_n = [r5["test_per_cancer"][c].get("n_total", r5["test_per_cancer"][c].get("n_patients", 1) * 5) for c in cancers]
    mae5_c = [r5["test_per_cancer"][c]["macro_mae"] for c in cancers]
    sp5_c = [per_c5[c] for c in cancers]
    for c, m_v, s_v, tn in zip(cancers, mae5_c, sp5_c, tot_n):
        is_r = (c in rare_set) or (n_c.get(c, 0) <= 2)
        col = PAL["amber"] if is_r else PAL["blue"]
        ax_f.scatter([m_v], [s_v], s=14 + min(tn, 60) * 0.4, color=col, alpha=0.86, edgecolor=PAL["white"], lw=0.35, zorder=4)
    for cname, (dx, dy) in [("LUAD", (12, -2)), ("BRCA", (10, 6)), ("COAD", (6, -12)), ("PRAD", (14, -12)), ("MESO", (16, 2))]:
        if cname in per_c5:
            ci = cancers.index(cname)
            ax_f.annotate(cname, (mae5_c[ci], sp5_c[ci]), xytext=(dx, dy), textcoords="offset points",
                          fontsize=4.5, color=PAL["ink"], ha="left",
                          arrowprops=dict(arrowstyle="-", lw=0.38, color=PAL["muted"]))
    ax_f.scatter([], [], s=18, color=PAL["blue"], edgecolor=PAL["white"], label="Common (n ≥ 10)")
    ax_f.scatter([], [], s=18, color=PAL["amber"], edgecolor=PAL["white"], label="Rare (n < 10)")
    ax_f.set_xlim(0.112, 0.168)
    ax_f.set_ylim(0.792, 0.878)
    ax_f.set_xlabel("Per-cancer 5ch macro MAE")
    ax_f.set_ylabel("Per-cancer 5ch Spearman")
    ax_f.set_title("Per-cancer MAE vs. Spearman", loc="left", pad=4)
    ax_f.legend(loc="lower left", fontsize=4.5, frameon=False)

    # Panel g: All-23-Cancer ΔSpearman Waterfall (ALL 23 LABELS SHOWN, borderless bars!)
    ax_g = fig.add_subplot(gs[2, 0])
    d_cancers = sorted([(c, per_c5[c] - per_c4[c]) for c in cancers], key=lambda x: x[1], reverse=True)
    xg = np.arange(len(d_cancers))
    d_cols = [PAL["amber"] if (c in rare_set or n_c.get(c, 0) <= 2) else PAL["blue"] for c, _ in d_cancers]
    ax_g.bar(xg, [v for _, v in d_cancers], width=0.74, color=d_cols, edgecolor="none", zorder=3)
    ax_g.axhline(np.mean([v for _, v in d_cancers]), color=PAL["coral"], ls="--", lw=0.65, zorder=4)
    ax_g.set_xticks(xg)
    ax_g.set_xticklabels([c for c, _ in d_cancers], rotation=90, ha="center", fontsize=3.6)
    ax_g.bar([], [], color=PAL["blue"], label="Common")
    ax_g.bar([], [], color=PAL["amber"], label="Rare")
    ax_g.legend(loc="upper right", fontsize=4.2, frameon=False, handlelength=0.8)
    ax_g.set_ylabel("ΔSpearman (5ch − 4ch)")
    ax_g.set_title(f"Per-cancer ΔSpearman (+{d_cancers[-1][1]:.3f} to +{d_cancers[0][1]:.3f})", loc="left", pad=4)

    # Panel h: 2D Chromatin-Class Enrichment Bubble Scatter (ΔMSE vs Window Win Rate, zero AI lollipops)
    ax_h = fig.add_subplot(gs[2, 1])
    cls_n = [by_cls[ck].get("n_windows", by_cls[ck].get("n", 200)) for ck, _, _ in cls_order]
    cls_fg = [by_cls[ck]["frac_gain"] * 100.0 for ck, _, _ in cls_order]
    cls_dmse = [by_cls[ck]["delta_mse_mean"] * 1000.0 for ck, _, _ in cls_order]
    cls_lbls = [c[1] for c in cls_order]
    ax_h.axhline(66.0, color="#DCE2E8", ls="--", lw=0.50, zorder=1)
    ax_h.axvline(14.0, color="#DCE2E8", ls="--", lw=0.50, zorder=1)
    ax_h.axvspan(14.0, 32.5, ymin=(66.0 - 58.0) / (75.5 - 58.0), ymax=1.0,
                 facecolor="#EDF4FB", edgecolor="none", alpha=0.65, zorder=0)
    sc_h = ax_h.scatter(
        cls_dmse, cls_fg,
        s=[20 + np.sqrt(max(n, 1)) * 0.45 for n in cls_n],
        c=cls_dmse, cmap="YlGnBu", vmin=2.0, vmax=31.0,
        edgecolor="#1F2429", lw=0.42, alpha=0.92, zorder=4,
    )
    lbl_offsets = {
        "Prox. enh.": (-1, 8.0, "center"),
        "Distal active": (5, -7.0, "left"),
        "Promoter": (0, 7.5, "center"),
        "Mixed": (6, 0.5, "left"),
        "CpG island": (-6, -2.0, "right"),
        "Other cCRE": (6, -1.0, "left"),
        "Quiescent": (6, 1.0, "left"),
    }
    for x_v, y_v, lb in zip(cls_dmse, cls_fg, cls_lbls):
        dx, dy, ha_s = lbl_offsets.get(lb, (4, 4, "left"))
        ax_h.annotate(
            lb, (x_v, y_v), xytext=(dx, dy), textcoords="offset points",
            fontsize=4.15, color=PAL["ink"], ha=ha_s, va="center",
            fontweight="bold" if x_v >= 16.0 else "normal",
        )
    ax_h.set_xlim(2.0, 33.0); ax_h.set_ylim(58.0, 76.2)
    ax_h.set_xticks([5, 10, 15, 20, 25, 30]); ax_h.set_yticks([60, 65, 70, 75])
    ax_h.set_xlabel(r"Mean $\Delta$MSE ($\times 10^{-3}$)")
    ax_h.set_ylabel("Windows improved (%)")
    ax_h.set_title("Chromatin-class gain vs. win rate", loc="left", pad=4)

    # Panel i: Per-Patient ΔSpearman Sina-Swarm + Median-IQR Diamond (zero default boxplots!)
    ax_i = fig.add_subplot(gs[2, 2])
    coh_d = {c: [] for c in ["BRCA", "COAD", "KIRP", "LUAD", "PRAD", "STAD"]}
    for _, row in pts.iterrows():
        ck = str(row.get("cancer", row.get("cohort", "")))
        if ck in coh_d:
            coh_d[ck].append(float(row["delta_sp"]))
    c_keys = [c for c in ["COAD", "BRCA", "KIRP", "STAD", "LUAD", "PRAD"] if coh_d[c]]
    rng_i = np.random.default_rng(17)
    ax_i.axhline(0.0, color="#D8DEE6", ls=":", lw=0.55, zorder=1)
    for idx_i, ck in enumerate(c_keys):
        vals_i = np.sort(np.array(coh_d[ck], dtype=float))
        col_i = COHORT6_PAL.get(ck, PAL["blue"])
        # Density-proportional sina jitter
        bins_s = np.histogram(vals_i, bins=8)[0]
        bw_s = (vals_i.max() - vals_i.min() + 1e-6) / 8.0
        jit = []
        for v_pt in vals_i:
            bi = min(7, int((v_pt - vals_i.min()) / bw_s))
            spread = 0.24 * (bins_s[bi] / max(bins_s.max(), 1))
            jit.append(rng_i.uniform(-spread, spread))
        ax_i.scatter(idx_i + np.array(jit), vals_i, s=8.5, color=col_i, alpha=0.52,
                     edgecolors="none", zorder=2)
        q25, med, q75 = np.percentile(vals_i, [25, 50, 75])
        ax_i.plot([idx_i, idx_i], [q25, q75], color="#1F2429", lw=1.25, solid_capstyle="round", zorder=4)
        ax_i.scatter([idx_i], [med], s=22, marker="D", facecolor=PAL["white"],
                     edgecolor="#1F2429", lw=0.78, zorder=5)
    ax_i.set_xticks(np.arange(len(c_keys)))
    ax_i.set_xticklabels(c_keys, fontsize=4.6)
    ax_i.set_xlim(-0.55, len(c_keys) - 0.45)
    ax_i.set_ylim(-0.005, 0.162)
    ax_i.set_ylabel("Per-patient ΔSpearman")
    ax_i.set_title("Six-cohort patient gain (sina + IQR)", loc="left", pad=4)

    # Panel j: 4×6 All-23-Cancer High-Contrast OOF Density Matrix (deep navy perceptual ramp + PowerNorm)
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm
    CMAP_DENS_HI = LinearSegmentedColormap.from_list(
        "dens_hi",
        [(0.00, "#FFFFFF"), (0.14, "#D4ECFA"), (0.36, "#5CA4D8"),
         (0.64, "#1C569C"), (0.86, "#0B2559"), (1.00, "#05102E")],
    )
    gs_j = gs[3, :].subgridspec(4, 6, hspace=0.50, wspace=0.18)
    atlas_dir = Path(r"F:\ChromaMethyl_data_20261119\02_processed\atlas_404\atlas_oof_release\tcga_atlas_package_v404_oof_20261124")
    pats_j = list(csv.DictReader(open(atlas_dir / "patients.tsv", encoding="utf-8"), delimiter="\t"))
    p5_j = np.load(atlas_dir / "pred_5ch.npy", mmap_mode="r")[:, ::120].astype(np.float32)
    mb_j = np.load(atlas_dir / "measured_beta.npy", mmap_mode="r")[:, ::120].astype(np.float32)
    mm_j = np.load(atlas_dir / "measured_mask.npy", mmap_mode="r")[:, ::120].astype(bool)

    coh_rows_j = {}
    for r in pats_j:
        if r["measured_450k"] == "true" and r["truth_column"] not in ("", "-1"):
            coh_rows_j.setdefault(r["cohort"], []).append((int(r["atlas_row"]), int(r["truth_column"])))

    ax_j0 = None
    for idx_c, ck in enumerate(cancers[:23]):
        rr, cc = divmod(idx_c, 6)
        ax_m = fig.add_subplot(gs_j[rr, cc])
        if idx_c == 0:
            ax_j0 = ax_m
        pairs_c = coh_rows_j.get(ck, [])
        if pairs_c:
            ars, tcs = [x[0] for x in pairs_c], [x[1] for x in pairs_c]
            om = mb_j[tcs].copy()
            om[~mm_j[tcs]] = np.nan
            obs_c, prd_c = np.nanmean(om, axis=0), np.nanmean(p5_j[ars], axis=0)
            ok_c = np.isfinite(obs_c) & np.isfinite(prd_c)
            H_c, xe_c, ye_c = np.histogram2d(obs_c[ok_c], prd_c[ok_c], bins=26, range=[[0, 1], [0, 1]])
            pos_h = H_c[H_c > 0]
            vmax_c = float(np.percentile(pos_h, 97)) if len(pos_h) else 10.0
            H_plot = np.ma.masked_where(H_c.T <= 0, H_c.T)
            ax_m.pcolormesh(
                xe_c, ye_c, H_plot, cmap=CMAP_DENS_HI,
                norm=PowerNorm(gamma=0.45, vmin=0.5, vmax=max(vmax_c, 3.0)),
                shading="flat", edgecolors="none", zorder=2,
            )
            ax_m.plot([0, 1], [0, 1], color="#D64541", ls="--", lw=0.58, alpha=0.88, zorder=3)
            ax_m.text(0.06, 0.92, f"{per_c5[ck]:.2f}", transform=ax_m.transAxes,
                      ha="left", va="top", fontsize=4.1, fontweight="bold", color="#0B2559",
                      bbox=dict(fc="white", ec="none", alpha=0.78, pad=0.3), zorder=4)
        ax_m.set_title(f"{ck} ({len(pairs_c)})", fontsize=4.25, pad=2.0)
        ax_m.set_xlim(0.0, 1.0); ax_m.set_ylim(0.0, 1.0)
        ax_m.set_aspect("equal", adjustable="box")
        ax_m.set_xticks([0, 1]); ax_m.set_yticks([0, 1])
        ax_m.tick_params(labelsize=3.6, pad=1)
        style_box_frame(ax_m, color="#AAB4C0", lw=0.45)
        if cc > 0:
            ax_m.set_yticklabels([])
        if rr < 3:
            ax_m.set_xticklabels([])

    ax_leg24 = fig.add_subplot(gs_j[3, 5])
    ax_leg24.axis("off")
    ax_leg24.text(0.5, 0.78, "All 23 TCGA cohorts", ha="center", va="center", fontsize=4.3, fontweight="bold", color=PAL["ink"])
    ax_leg24.text(0.5, 0.40, "x: Obs 450K β\ny: 5ch OOF β\nHigh-contrast density", ha="center", va="center",
                  fontsize=3.8, color=PAL["muted"], linespacing=1.22)

    # Panels k & l: Melody-Style Base-Resolution Tumour Locus Tracks (FOXA1 & ESR1)
    from scipy.stats import spearmanr
    from fig_ext6_pancancer_locus_case import _draw_igv_stem_stack, _load_all_loci

    atlas_dir_kl = Path(r"F:\ChromaMethyl_data_20261119\02_processed\atlas_404\atlas_oof_release\tcga_atlas_package_v404_oof_20261124")
    loci_kl = _load_all_loci(atlas_dir_kl)
    coh_kl = loci_kl["coh_all"]
    brca_m = (coh_kl == "BRCA")
    nonb_m = ~brca_m
    gs_kl = gs[4, :].subgridspec(1, 2, wspace=0.26)

    fx = loci_kl["FOXA1"]
    om_f = np.nanmean(fx["obs"][brca_m], axis=1)
    order_f = np.argsort(om_f)
    lo_idx, hi_idx = order_f[:11], order_f[-11:]
    obs_hi, obs_lo = np.nanmean(fx["obs"][brca_m][hi_idx], axis=0), np.nanmean(fx["obs"][brca_m][lo_idx], axis=0)
    prd_hi, prd_lo = fx["prd"][brca_m][hi_idx].mean(axis=0), fx["prd"][brca_m][lo_idx].mean(axis=0)
    ok_f = np.isfinite(obs_hi) & np.isfinite(obs_lo)
    pf = fx["pos"][ok_f]
    obs_hi, obs_lo, prd_hi, prd_lo = obs_hi[ok_f], obs_lo[ok_f], prd_hi[ok_f], prd_lo[ok_f]
    d_obs_f, d_prd_f = obs_hi - obs_lo, prd_hi - prd_lo
    sp_f = spearmanr(d_obs_f, d_prd_f).statistic
    ax_k0 = _draw_igv_stem_stack(
        fig, gs_kl[0, 0], pf, fx["tss"], pf.min() - 0.0005, pf.max() + 0.0005,
        hi_band=(fx["tss"] - 0.0018, fx["tss"] + 0.0014),
        gene_name="FOXA1", strand=-1,
        title="FOXA1 base-resolution CpG tracks in BRCA (54 CpGs)",
        tracks=[
            ("Q4 obs", obs_hi, "#C9524C"), ("Q4 OOF", prd_hi, "#E0877D"),
            ("Q1 obs", obs_lo, "#265E9B"), ("Q1 OOF", prd_lo, "#6AA4D6"),
        ],
        d_obs=d_obs_f, d_prd=d_prd_f,
        delta_ylabel="Δβ (Q4−Q1)", delta_ylim=(-0.10, 0.86), delta_yticks=[0.0, 0.4, 0.8],
        sp_r=sp_f, xlabel="FOXA1 locus on chr14 (Mb, hg38)",
        xticks=[37.586, 37.590, 37.594, 37.598, 37.602],
        xtick_lbls=["37.586", "37.590", "37.594", "37.598", "37.602"],
        r_pos="top",
    )

    es = loci_kl["ESR1"]
    obs_eb, obs_en = np.nanmean(es["obs"][brca_m], axis=0), np.nanmean(es["obs"][nonb_m], axis=0)
    prd_eb, prd_en = es["prd"][brca_m].mean(axis=0), es["prd"][nonb_m].mean(axis=0)
    ok_e = np.isfinite(obs_eb) & np.isfinite(obs_en)
    pe = es["pos"][ok_e]
    obs_eb, obs_en, prd_eb, prd_en = obs_eb[ok_e], obs_en[ok_e], prd_eb[ok_e], prd_en[ok_e]
    d_obs_e, d_prd_e = obs_eb - obs_en, prd_eb - prd_en
    sp_e = spearmanr(d_obs_e, d_prd_e).statistic
    xt_e = list(np.linspace(round(pe.min(), 3), round(pe.max(), 3), 5))
    ax_l0 = _draw_igv_stem_stack(
        fig, gs_kl[0, 1], pe, es["tss"], pe.min() - 0.00025, pe.max() + 0.00025,
        hi_band=(es["tss"] - 0.0008, es["tss"] + 0.0009),
        gene_name="ESR1", strand=1,
        title="ESR1 base-resolution CpG tracks: BRCA vs. non-BRCA (45 CpGs)",
        tracks=[
            ("Oth obs", obs_en, "#6E7B8B"), ("Oth OOF", prd_en, "#9BA6B2"),
            ("BRCA obs", obs_eb, "#265E9B"), ("BRCA OOF", prd_eb, "#6AA4D6"),
        ],
        d_obs=d_obs_e, d_prd=d_prd_e,
        delta_ylabel="Δβ (BRCA−Oth)", delta_ylim=(-0.48, 0.14), delta_yticks=[-0.4, 0.0],
        sp_r=sp_e, xlabel="ESR1 locus on chr6 (Mb, hg38)",
        xticks=xt_e, xtick_lbls=[f"{v:.3f}" for v in xt_e],
        r_pos="bottom",
    )

    place_aligned_panel_labels(fig, [
        (ax_a, "a"), (ax_b, "b"), (ax_c, "c"),
        (ax_dx, "d"), (ax_e, "e"), (ax_f, "f"),
        (ax_g, "g"), (ax_h, "h"), (ax_i, "i"),
        (ax_j0, "j"), (ax_k0, "k"), (ax_l0, "l"),
    ], x_pad=0.044, y_pad=0.008, row_tol=0.05)

    out = save_pub_fig(fig, Path(args.out_dir), stem)
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
