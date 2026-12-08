"""Redraw the ENTIRE bottom section of Main Fig. 7 (Rows 4-5, replacing pale lollipops,
colliding bubble scatters, redundant barren 5-row forest plot, stubby CUP bars, and chunky 4-bar blocks)
into 5 ultra-clean, high-density, 100%-unified pure-vector Nature panels:
  1. New_F7_18Cohort_DMC_RichMatrix.pdf    — 18 cancers x 4-metric tiles + Top-1% overlap bars
  2. New_F7_Deconv39_RichWaterfall.pdf     — ALL 39 cell types waterfall color-coded by Epithelial/Stromal/Immune
  3. New_F7_CUP_Confusion_Posterior.pdf    — 5x5 ATAC-only CUP confusion matrix + posterior raincloud
  4. New_F7_RNAseq_Repression_Paired.pdf   — 4ch DNA vs 5ch ATAC cross-gene repression + per-gene median r
  5. New_F7_RNAseq_NegShare_Stacked.pdf    — 100% diverging stacked negative-gene share + 97.2% replication badge
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"e:\antigravity\melody")
RT = Path(r"F:\ChromaMethyl_data_20261119\02_processed\result_tables")
V33 = ROOT / "bioRxiv_v4_AI" / "v33_dense8"
CROPS = V33 / "crops"
CROPS.mkdir(parents=True, exist_ok=True)

PAL = {
    "blue": "#3B6CB7",
    "blue_dk": "#1E3F7A",
    "blue_lt": "#B9D2EC",
    "teal": "#2E8B7A",
    "teal_dk": "#165C4A",
    "amber": "#D98A2B",
    "coral": "#C95246",
    "purple": "#7E64A8",
    "slate": "#94A3B8",
    "grey": "#CBD5E1",
    "ink": "#1B2028",
    "muted": "#586270",
    "grid": "#E8EDF3",
}


def _set_rc(base: float = 5.5) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": base,
        "axes.titlesize": base + 0.6,
        "axes.titleweight": "bold",
        "axes.labelsize": base - 0.1,
        "xtick.labelsize": base - 0.6,
        "ytick.labelsize": base - 0.6,
        "axes.linewidth": 0.55,
        "axes.edgecolor": "#475569",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _save(fig: plt.Figure, name: str) -> None:
    out = CROPS / f"{name}.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.025, facecolor="white")
    plt.close(fig)
    print(f"  EXPORTED {out.name}", flush=True)


def export_f7_18cohort_dmc_rich_matrix() -> None:
    """Replace pale 18-row lollipop (7f) + colliding bubble scatter (7g) with ONE sleek 18-cohort
    4-metric heatmap tile matrix + Top-1% overlap bar strip!
    """
    _set_rc(5.3)
    dmc = json.loads((RT / "downstream_dmc.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(dmc["cohorts"]).sort_values("spearman_d", ascending=False).reset_index(drop=True)
    n = len(df)

    fig = plt.figure(figsize=(3.90, 2.28), facecolor="white")
    gs = GridSpec(1, 2, width_ratios=[1.70, 0.92], wspace=0.06, top=0.82, bottom=0.03, left=0.16, right=0.98, figure=fig)
    ax_h = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_h)

    cmap_b = mcolors.LinearSegmentedColormap.from_list("cb7", ["#EEF4FC", "#A6CBEB", "#3B77BC", "#1A3F78"])
    cmap_t = mcolors.LinearSegmentedColormap.from_list("ct7", ["#EDF8F4", "#9ED9C5", "#2E9278", "#145746"])

    for i, r in df.iterrows():
        sp_n = np.clip((r["spearman_d"] - 0.38) / 0.30, 0, 1)
        pr_n = np.clip((r["pearson_d"] - 0.42) / 0.30, 0, 1)
        sa_n = np.clip((r["sign_all"] - 0.58) / 0.20, 0, 1)
        st_n = np.clip((r["sign_top1pct"] - 0.84) / 0.16, 0, 1)
        for j, (col, txt, dark) in enumerate([
            (cmap_b(sp_n), f"{r['spearman_d']:.2f}", sp_n > 0.58),
            (cmap_b(pr_n), f"{r['pearson_d']:.2f}",  pr_n > 0.58),
            (cmap_t(sa_n), f"{r['sign_all']*100:.0f}%", sa_n > 0.58),
            (cmap_t(st_n), f"{r['sign_top1pct']*100:.1f}%", st_n > 0.56),
        ]):
            ax_h.add_patch(Rectangle((j - 0.5, i - 0.46), 1.0, 0.92, facecolor=col, edgecolor="white", lw=0.65))
            ax_h.text(j, i, txt, ha="center", va="center", fontsize=4.2,
                      fontweight="bold" if j == 3 else "normal",
                      color="white" if dark else PAL["ink"])

    ax_h.axvline(1.5, color="white", lw=1.4, zorder=4)
    ax_h.set_xlim(-0.5, 3.5); ax_h.set_ylim(n - 0.5, -0.5)
    ax_h.set_xticks([0, 1, 2, 3])
    ax_h.set_xticklabels(["Sp Δβ", "Pr Δβ", "All %", "Top1%"], fontsize=4.65, fontweight="bold")
    ax_h.xaxis.tick_top()
    ax_h.set_yticks(np.arange(n))
    ax_h.set_yticklabels([f"{r['cohort']} ({int(r['n'])})" for _, r in df.iterrows()], fontsize=4.45)
    ax_h.tick_params(length=0, pad=1.8)
    for spn in ax_h.spines.values():
        spn.set_visible(False)

    ov = df["top1pct_overlap"].to_numpy()
    ax_b.barh(np.arange(n), ov, height=0.68, color=PAL["purple"], alpha=0.84, edgecolor="none", zorder=3)
    ax_b.axvline(float(np.median(ov)), color=PAL["amber"], lw=0.80, ls="--", zorder=2)
    for i, v in enumerate(ov):
        ax_b.text(v + 0.008, i, f"{v:.2f}", va="center", ha="left", fontsize=4.15, color=PAL["ink"],
                  bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.25), zorder=5)
    ax_b.set_xlim(0.0, 0.36); ax_b.set_xticks([0.0, 0.15, 0.30]); ax_b.set_xticklabels(["0", ".15", ".30"], fontsize=4.3)
    ax_b.xaxis.tick_top(); ax_b.set_xlabel("Top-1% Jaccard", fontsize=4.55, fontweight="bold", labelpad=3); ax_b.xaxis.set_label_position("top")
    ax_b.tick_params(axis="y", left=False, labelleft=False); ax_b.tick_params(axis="x", length=1.8, pad=1.4)
    ax_b.grid(True, axis="x", color=PAL["grid"], lw=0.4, zorder=0); ax_b.set_axisbelow(True)
    for s in ("bottom", "right"):
        ax_b.spines[s].set_visible(False)
    ax_b.spines["left"].set_color("#CBD5E1"); ax_b.spines["top"].set_color("#94A3B8")

    fig.suptitle("18-cohort DMC concordance & directional accuracy (med Top-1% sign = 93.3%)",
                 x=0.02, y=0.985, ha="left", fontsize=5.65, fontweight="bold", color=PAL["ink"])
    _save(fig, "New_F7_18Cohort_DMC_RichMatrix")


def _clean_ct(raw: str) -> str:
    s = raw.split("_", 1)[1].rsplit("-Z", 1)[0].replace("-", " ").replace("_", " ")
    rep = {
        "Thyroid Ep": "Thyroid Epi.", "Breast Luminal Ep": "Breast Luminal",
        "Breast Basal Ep": "Breast Basal", "Oligodend": "Oligodendrocytes",
        "Prostate Ep": "Prostate Epi.", "Liver Hepatocytes": "Hepatocytes",
        "Bladder Ep": "Bladder Epi.", "Lung Alveolar": "Lung Alveolar",
        "Gastric Ep": "Gastric Epi.", "Colon Ep": "Colon Epi.",
        "Kidney Ep": "Kidney Epi.", "Pancreas Duct": "Pancreas Duct",
        "Pancreas Acinar": "Pancreas Acinar", "Pancreas Beta": "Pancreas β",
        "Epidermal Keratino": "Keratinocytes", "Keratinocytes": "Keratinocytes",
    }
    for k, v in rep.items():
        if k.lower() in s.lower():
            return v
    return s[:18]


def _tme_class(raw: str) -> str:
    t = raw.lower()
    if any(k in t for k in ("blood-", "monocyte", "granulocyte", "macrophage", "nk", "b-", "t-")):
        return "Immune"
    if any(k in t for k in ("fibroblast", "endothel", "adipocyte", "smooth", "muscle", "cardiomyocyte", "osteoblast")):
        return "Stromal / Mes."
    return "Epithelial / Paren."


def export_f7_deconv39_rich_waterfall() -> None:
    """Replace pale 12-stick lollipop (7h) with a rich full 39-cell-type ranked bar spectrum
    color-coded by Epithelial/Parenchymal, Stromal/Mesenchymal, and Immune lineages!
    """
    _set_rc(5.3)
    dec = json.loads((RT / "downstream_deconvolution.json").read_text(encoding="utf-8"))
    rows = []
    for r in dec["rows"]:
        pv = r.get("pearson")
        if pv is None or not np.isfinite(float(pv)):
            continue
        rows.append({
            "name": _clean_ct(r["cell_type"]),
            "cls": _tme_class(r["cell_type"]),
            "r": float(pv),
        })
    df = pd.DataFrame(rows).sort_values("r", ascending=False).reset_index(drop=True)
    n = len(df)
    cls_col = {"Epithelial / Paren.": PAL["blue"], "Stromal / Mes.": PAL["amber"], "Immune": PAL["teal"]}

    fig, ax = plt.subplots(figsize=(4.05, 2.28), facecolor="white")
    xs = np.arange(n)
    cols = [cls_col[c] for c in df["cls"]]
    ax.bar(xs, df["r"].to_numpy(), width=0.78, color=cols, alpha=0.88, edgecolor="none", zorder=3)
    med_r = float(dec["median_pearson"])
    ax.axhline(med_r, color=PAL["ink"], lw=0.85, ls="--", zorder=4)
    ax.text(n - 0.8, med_r + 0.025, f"Median r = {med_r:.3f}", ha="right", va="bottom",
            fontsize=4.75, fontweight="bold", color=PAL["ink"])

    # Cleanly annotate top-6 high-fidelity lineages and bottom-3 rare subsets
    top_n = 7
    ax.set_xticks(xs)
    lbls = []
    for i, r in df.iterrows():
        if i < top_n or i in (10, 15, 20, 25, 30, 34, 36, 38):
            lbls.append(r["name"])
        else:
            lbls.append("")
    ax.set_xticklabels(lbls, fontsize=4.2, rotation=48, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.8, n - 0.2); ax.set_ylim(0.0, 1.07); ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_ylabel("NNLS Deconvolution Pearson r (n = 339)", fontsize=5.15)
    ax.set_title("39-cell-type deconvolution spectrum (339 strict-OOF tumours)", loc="left", pad=14, fontsize=5.65, fontweight="bold")

    # Coarse TME summary box tucked neatly in upper-right empty space (over low bars x=22..38, y=0.68..1.03)
    tme_txt = "Coarse TME fidelity:\n• Total immune: r = 0.746\n• Epithelial (21): r = 0.648\n• Stromal (8): r = 0.559"
    ax.text(0.98, 0.96, tme_txt, transform=ax.transAxes, ha="right", va="top", fontsize=4.55,
            color=PAL["ink"], linespacing=1.22,
            bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec="#CBD5E1", lw=0.5))

    leg = [Patch(fc=cls_col[k], label=k) for k in ("Epithelial / Paren.", "Stromal / Mes.", "Immune")]
    ax.legend(handles=leg, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, frameon=False,
              fontsize=4.55, handlelength=0.9, columnspacing=0.75)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color=PAL["grid"], lw=0.42, zorder=0); ax.set_axisbelow(True)
    _save(fig, "New_F7_Deconv39_RichWaterfall")


def export_f7_cup_confusion_posterior() -> None:
    """Replace stubby 5-bar CUP chart (7j) + skinny boxplots (7k) with a crisp 5x5 Confusion
    Matrix Heatmap + attached Posterior Confidence Raincloud!
    """
    _set_rc(5.3)
    e6 = np.load(ROOT / "out" / "extfig6_data.npz", allow_pickle=True)
    y_true = [str(x) for x in e6["y_po"]]
    y_pred = [str(x) for x in e6["pred_po"]]
    prob = e6["prob_po"].astype(float)

    classes = ["BRCA", "COAD", "SKCM", "UCEC", "CHOL"]
    # Build 5 x 6 matrix (5 true cohorts x [5 predicted + Other])
    pred_cols = ["BRCA", "COAD", "SKCM", "UCEC", "Other"]
    mat = np.zeros((5, 5), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        if yt not in classes:
            continue
        ri = classes.index(yt)
        ci = pred_cols.index(yp) if yp in pred_cols[:4] else 4
        mat[ri, ci] += 1
    row_tot = mat.sum(axis=1, keepdims=True)
    row_pct = mat / np.maximum(row_tot, 1)

    fig = plt.figure(figsize=(3.45, 1.82), facecolor="white")
    gs = GridSpec(1, 2, width_ratios=[1.50, 0.92], wspace=0.22, top=0.80, bottom=0.18, left=0.15, right=0.98, figure=fig)
    ax_m = fig.add_subplot(gs[0, 0])
    ax_p = fig.add_subplot(gs[0, 1])

    cmap_cm = mcolors.LinearSegmentedColormap.from_list("cm7", ["#F7FAFD", "#BFD8F2", "#4B82C4", "#1B427B"])
    for i in range(5):
        for j in range(5):
            v = mat[i, j]
            p = row_pct[i, j]
            is_diag = (i == j and j < 4)
            col = cmap_cm(p) if (is_diag or v == 0) else ("#F6C5BD" if p > 0.4 else "#FBE5E1")
            ax_m.add_patch(Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, facecolor=col, edgecolor="white", lw=0.9))
            txt = f"{v}" if v == 0 else f"{v}\n({p*100:.0f}%)"
            dark = is_diag and p > 0.55
            ax_m.text(j, i, txt, ha="center", va="center", fontsize=4.25 if v > 0 else 4.0,
                      fontweight="bold" if v > 0 else "normal",
                      color="white" if dark else (PAL["ink"] if v > 0 else "#B8C2CE"), linespacing=0.95)

    ax_m.set_xlim(-0.5, 4.5); ax_m.set_ylim(4.5, -0.5)
    ax_m.set_xticks(range(5)); ax_m.set_xticklabels(pred_cols, fontsize=4.55)
    ax_m.set_yticks(range(5)); ax_m.set_yticklabels([f"{c} ({row_tot[i,0]})" for i, c in enumerate(classes)], fontsize=4.55)
    ax_m.set_xlabel("Predicted primary site", fontsize=4.9, labelpad=3)
    ax_m.set_ylabel("Clinical site", fontsize=4.9, labelpad=2)
    ax_m.tick_params(length=0, pad=1.8)
    for spn in ax_m.spines.values():
        spn.set_visible(False)

    # Right subpanel: Posterior confidence matched (59) vs discordant (6)
    matched = np.array([yt == yp for yt, yp in zip(y_true, y_pred)])
    p_m, p_d = prob[matched], prob[~matched]
    rng = np.random.default_rng(11)
    for xi, (vals, col) in enumerate([(p_m, PAL["blue"]), (p_d, PAL["coral"])]):
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax_p.add_patch(Rectangle((xi - 0.25, q25), 0.50, q75 - q25, fc=col, alpha=0.25, ec=col, lw=0.85, zorder=2))
        ax_p.plot([xi - 0.25, xi + 0.25], [med, med], color=PAL["ink"], lw=1.35, zorder=5)
        ax_p.scatter(xi + rng.uniform(-0.15, 0.15, len(vals)), vals, s=8.0, color=col, alpha=0.78, ec="white", lw=0.2, zorder=4)
        ax_p.text(xi, float(vals.min()) - 0.055 if xi == 1 else 0.13, f"med\n{med:.2f}", ha="center", va="center",
                  fontsize=4.35, fontweight="bold", color=PAL["blue_dk"] if xi == 0 else PAL["coral"])
    ax_p.axhline(float(np.median(prob)), color="#64748B", lw=0.7, ls="--", zorder=1)
    ax_p.set_xticks([0, 1]); ax_p.set_xticklabels([f"Match\n(n={len(p_m)})", f"Miss\n(n={len(p_d)})"], fontsize=4.55)
    ax_p.set_xlim(-0.55, 1.55); ax_p.set_ylim(0.05, 1.07); ax_p.set_yticks([0.2, 0.5, 0.8, 1.0])
    ax_p.set_ylabel("OOF posterior", fontsize=4.85, labelpad=2)
    ax_p.spines["top"].set_visible(False); ax_p.spines["right"].set_visible(False)
    ax_p.grid(True, axis="y", color=PAL["grid"], lw=0.4, zorder=0); ax_p.set_axisbelow(True)

    fig.suptitle("ATAC-only primary-site CUP (59/65 = 90.8%) & posterior", x=0.02, y=0.975, ha="left", fontsize=5.65, fontweight="bold", color=PAL["ink"])
    _save(fig, "New_F7_CUP_Confusion_Posterior")


def export_f7_rnaseq_unified_pair() -> None:
    """Replace BOTH chunky oversized 4-bar blocks (7l & 7m) with two refined, sleek panels:
      1. New_F7_RNAseq_Repression_Paired.pdf: 4ch DNA vs 5ch ATAC cross-gene promoter repression + per-gene median r
      2. New_F7_RNAseq_NegShare_Stacked.pdf:  100% diverging stacked negative-gene share + 97.2% replication badge
    """
    _set_rc(5.3)
    df = pd.read_csv(ROOT / "ChromaMethyl_BioRender_SourceData" / "Fig6" / "Fig6ef_62donors_rnaseq_validation.csv")
    n = len(df)
    y = np.arange(n)
    ylbls = [f"{r['cancer']}\n(n={int(r['n_pred_only_RNAseq'])})" for _, r in df.iterrows()]

    # Panel 1: Sleek paired horizontal cross-gene (4ch vs 5ch) + per-gene median r diamonds
    fig, ax = plt.subplots(figsize=(2.75, 1.82), facecolor="white")
    h = 0.34
    r4 = df["cross_gene_4ch_r"].to_numpy()
    r5 = df["cross_gene_5ch_r"].to_numpy()
    pg = df["per_gene_median_r"].to_numpy()

    ax.barh(y - h / 2, -r4, height=h, color=PAL["grey"], edgecolor="none", label="4ch DNA cross-gene", zorder=3)
    ax.barh(y + h / 2, -r5, height=h, color=PAL["blue"], edgecolor="none", label="5ch ATAC cross-gene", zorder=3)
    ax.scatter(-pg, y, s=30, marker="D", fc=PAL["amber"], ec="white", lw=0.55, label="Per-gene med r (P=.005*)", zorder=6)

    for i in range(n):
        ax.text(-r5[i] + 0.015, i + h / 2, f"{r5[i]:.3f}", va="center", ha="left", fontsize=4.5, fontweight="bold", color=PAL["blue_dk"])
        ax.text(-pg[i], i - 0.38, f"{pg[i]:.2f}", va="bottom", ha="center", fontsize=4.15, fontweight="bold", color="#A36114")

    ax.set_yticks(y); ax.set_yticklabels(ylbls, fontsize=4.8, linespacing=0.95)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.70); ax.set_xticks([0.0, 0.2, 0.4, 0.6]); ax.set_xticklabels(["0.0", "−0.2", "−0.4", "−0.6"], fontsize=4.7)
    ax.set_xlabel("Promoter β vs. RNA-seq correlation (r < 0)", fontsize=5.0)
    ax.set_title("Orthogonal RNA-seq (n = 62 ATAC-only)", loc="left", pad=18, fontsize=5.65, fontweight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False,
              fontsize=4.25, handlelength=0.9, columnspacing=0.55, labelspacing=0.22)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(True, axis="x", color=PAL["grid"], lw=0.42, zorder=0); ax.set_axisbelow(True)
    _save(fig, "New_F7_RNAseq_Repression_Paired")

    # Panel 2: Sleek 100% diverging stacked negative-gene share + 97.2% replication badge
    fig, ax = plt.subplots(figsize=(2.65, 1.82), facecolor="white")
    neg = df["pct_negative_genes"].to_numpy()
    pos = 100.0 - neg
    ax.barh(y, neg, height=0.56, color=PAL["teal"], alpha=0.90, edgecolor="none", label="Negative (r < 0)", zorder=3)
    ax.barh(y, pos, left=neg, height=0.56, color="#E6ECF2", edgecolor="none", label="Positive (r ≥ 0)", zorder=3)
    ax.plot([50.0, 50.0], [-0.52, n - 0.56], color=PAL["ink"], lw=0.85, ls="--", zorder=4)
    ax.text(51.5, -0.58, "50% null", ha="left", va="bottom", fontsize=4.4, color=PAL["muted"])

    for i, r in df.iterrows():
        ax.text(3.0, i, f"{neg[i]:.1f}% ({int(r['n_genes']):,} g)",
                ha="left", va="center", fontsize=4.35, fontweight="bold", color="white", zorder=7)

    ax.set_yticks(y); ax.set_yticklabels([r["cancer"] for _, r in df.iterrows()], fontsize=4.9)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 100.0); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=4.65)
    ax.set_ylim(n + 0.08, -0.82)
    ax.set_xlabel("Genome-wide gene share (~16.5k genes)", fontsize=5.0)
    ax.set_title("Concordant promoter repression (4/4)", loc="left", pad=14, fontsize=5.65, fontweight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=False,
              fontsize=4.45, handlelength=0.9, columnspacing=0.7)
    # Clean bottom summary strip: 97.2% replication across 1,234 measured-negative genes!
    ax.text(50.0, n - 0.05, r"97.2% replication on 1,234 measured-neg. genes ($P = 1.8\times 10^{-27}$)",
            ha="center", va="bottom", fontsize=4.0, fontweight="bold", color=PAL["teal_dk"], zorder=12,
            bbox=dict(boxstyle="round,pad=0.22", fc="#EDF8F4", ec="#B7E2D3", lw=0.45, alpha=1.0))
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    _save(fig, "New_F7_RNAseq_NegShare_Stacked")


def main() -> None:
    export_f7_18cohort_dmc_rich_matrix()
    export_f7_deconv39_rich_waterfall()
    export_f7_cup_confusion_posterior()
    export_f7_rnaseq_unified_pair()
    print("\nALL 5 UNIFIED v34.0 FIG. 7 BOTTOM PANELS EXPORTED!")


if __name__ == "__main__":
    main()
