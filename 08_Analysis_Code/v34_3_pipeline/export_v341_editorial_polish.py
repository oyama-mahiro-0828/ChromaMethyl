"""High-end Nature editorial redesign of the final 2 user-flagged spots:
  1. Fig. 5g -> New_F5_External_CancerWGBS_Editorial.pdf
       Replaces clunky grouped bars + giant diamonds/triangles with a crisp 5-cohort x 4-metric
       tonal heatmap matrix + right-aligned Δρ gain bar strip matching Fig. 5a/5b/5c/5h/5i!
  2. Fig. 7h -> New_F7_CUP_Confusion_Raincloud_Editorial.pdf
       Refined 5x5 confusion matrix + true KDE Half-Violin Raincloud with all 65 ATAC-only donors
       color-coded by clinical cancer type (BRCA, COAD, SKCM, UCEC, CHOL)!
  3. Fig. 7i -> New_F7_RNAseq_SlopeArrow_Editorial.pdf
       Replaces clunky flat bars + orange diamonds with a sleek precision paired shift plot
       (4ch DNA circle -> 5ch ATAC cobalt dot with directional shift callout Δr = -0.12..-0.15
       + refined per-gene median r anchor markers on a clean repression axis)!
  4. Fig. 7j -> New_F7_RNAseq_DonutGrid_Editorial.pdf
       Replaces plain green progress bars with an editorial 2x2 Precision Donut-Ring Grid
       (BRCA 79.9%, COAD 74.9%, SKCM 67.4%, UCEC 68.3%, each with 50% null tick) + sleek
       bottom replication bar (97.2% across 1,234 measured-negative genes, P = 1.8e-27)!
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle, Wedge
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

ROOT = Path(r"e:\antigravity\melody")
V33 = ROOT / "bioRxiv_v4_AI" / "v33_dense8"
CROPS = V33 / "crops"
CROPS.mkdir(parents=True, exist_ok=True)

PAL = {
    "navy": "#173768",
    "blue": "#3567B0",
    "blue_lt": "#B9D2EC",
    "teal": "#248272",
    "teal_dk": "#135247",
    "teal_lt": "#CBEAE2",
    "amber": "#D4842A",
    "coral": "#C44E44",
    "purple": "#735BA0",
    "slate": "#7A869A",
    "mist": "#EAEFF5",
    "ink": "#18202B",
    "muted": "#5A6577",
    "grid": "#EDF1F6",
}


def _set_rc(base: float = 5.4) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": base,
        "axes.titlesize": base + 0.55,
        "axes.titleweight": "bold",
        "axes.labelsize": base - 0.15,
        "xtick.labelsize": base - 0.55,
        "ytick.labelsize": base - 0.55,
        "axes.linewidth": 0.52,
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


def export_f5_cancer_wgbs_editorial() -> None:
    """5-cohort x 4-metric tonal matrix + right Δρ gain bar strip (zero clunky shapes!)."""
    _set_rc(5.3)
    rows = [
        ("AML 450K\n(n=12)",   0.5149, 0.5717, 0.6264, 0.6410, True),
        ("AML all-CpG\n(~40k)",0.3738, 0.4066, 0.4248, 0.4573, True),
        ("A549\n(lung)",       0.4167, 0.4574, 0.5870, 0.3869, False),
        ("HepG2\n(liver)",     0.2895, 0.3143, 0.5008, 0.3964, False),
        ("K562\n(blood)",      0.2773, 0.3267, 0.3824, 0.2478, False),
    ]
    n = len(rows)

    fig = plt.figure(figsize=(3.15, 2.08), facecolor="white")
    gs = GridSpec(1, 2, width_ratios=[1.62, 0.92], wspace=0.07, top=0.77, bottom=0.14, left=0.22, right=0.98, figure=fig)
    ax_h = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_h)

    cmap_b = mcolors.LinearSegmentedColormap.from_list("cb5", ["#F3F6FB", "#BCD4EE", "#457BC0", "#173768"])
    cmap_t = mcolors.LinearSegmentedColormap.from_list("ct5", ["#F0FAF7", "#A2DBC8", "#2B8B77", "#124E42"])

    gains = []
    for i, (lbl, z0, d4, r5, aux, is_aml) in enumerate(rows):
        gains.append(r5 - d4)
        # Side cohort type indicator strip
        ax_h.add_patch(Rectangle((-0.72, i - 0.42), 0.16, 0.84,
                                 fc=PAL["teal"] if is_aml else PAL["blue"], ec="none"))
        cells = [
            (cmap_b(np.clip((z0 - 0.24) / 0.42, 0, 1)), f"{z0:.3f}", (z0 - 0.24) / 0.42 > 0.60, False),
            (cmap_b(np.clip((d4 - 0.24) / 0.42, 0, 1)), f"{d4:.3f}", (d4 - 0.24) / 0.42 > 0.60, False),
            (cmap_b(np.clip((r5 - 0.24) / 0.42, 0, 1)), f"{r5:.3f}", (r5 - 0.24) / 0.42 > 0.56, True),
            (cmap_t(np.clip((aux - 0.22) / 0.45, 0, 1)), f"{aux:.3f}*" if is_aml else f"{aux:.3f}", (aux - 0.22) / 0.45 > 0.58, is_aml),
        ]
        for j, (col, txt, dark, bold) in enumerate(cells):
            ax_h.add_patch(Rectangle((j - 0.48, i - 0.44), 0.96, 0.88, facecolor=col, edgecolor="white", lw=0.85))
            ax_h.text(j, i, txt, ha="center", va="center", fontsize=4.45,
                      fontweight="bold" if bold else "normal",
                      color="white" if dark else PAL["ink"])

    ax_h.axhline(1.5, color=PAL["ink"], lw=0.75, zorder=5)
    ax_h.axvline(2.5, color="white", lw=1.6, zorder=4)
    ax_h.set_xlim(-0.76, 3.52); ax_h.set_ylim(n - 0.5, -0.5)
    ax_h.set_xticks([0, 1, 2, 3])
    ax_h.set_xticklabels(["5ch\nzero", "4ch\nDNA", "5ch\nreal", "self-z*/\nall-CpG"], fontsize=4.45, fontweight="bold")
    ax_h.xaxis.tick_top()
    ax_h.set_yticks(np.arange(n)); ax_h.set_yticklabels([r[0] for r in rows], fontsize=4.65, linespacing=0.95)
    ax_h.tick_params(length=0, pad=1.8)
    for spn in ax_h.spines.values():
        spn.set_visible(False)

    bcols = [PAL["teal"] if r[5] else PAL["blue"] for r in rows]
    ax_b.barh(np.arange(n), gains, height=0.60, color=bcols, alpha=0.88, edgecolor="none", zorder=3)
    ax_b.axhline(1.5, color=PAL["ink"], lw=0.75, zorder=5)
    for i, g in enumerate(gains):
        ax_b.text(g + 0.006, i, f"+{g:.3f}", va="center", ha="left", fontsize=4.45, fontweight="bold",
                  color=PAL["teal_dk"] if rows[i][5] else PAL["navy"])
    ax_b.set_xlim(0.0, 0.265); ax_b.set_xticks([0.0, 0.10, 0.20]); ax_b.set_xticklabels(["0", "+.10", "+.20"], fontsize=4.45)
    ax_b.xaxis.tick_top(); ax_b.set_xlabel("Δρ (real−DNA)", fontsize=4.55, fontweight="bold", labelpad=3); ax_b.xaxis.set_label_position("top")
    ax_b.tick_params(axis="y", left=False, labelleft=False); ax_b.tick_params(axis="x", length=1.8, pad=1.4)
    ax_b.grid(True, axis="x", color=PAL["grid"], lw=0.42, zorder=0); ax_b.set_axisbelow(True)
    for s in ("bottom", "right"):
        ax_b.spines[s].set_visible(False)
    ax_b.spines["left"].set_color("#CBD5E1"); ax_b.spines["top"].set_color("#94A3B8")

    fig.suptitle("External cancer WGBS transfer (AML n=12 & 3 ENCODE lines)", x=0.02, y=0.975, ha="left", fontsize=5.75, fontweight="bold", color=PAL["ink"])
    fig.text(0.50, 0.022, "*AML self-z calibration; ENCODE lines show 450K-comp. (cols 1–3) & all-CpG (col 4)",
             ha="center", va="bottom", fontsize=4.05, color=PAL["muted"])
    _save(fig, "New_F5_External_CancerWGBS_Editorial")


def export_f7_cup_raincloud_editorial() -> None:
    """Refined 5x5 confusion matrix + true KDE Half-Violin Raincloud with all 65 donors
    color-coded by clinical cancer type (BRCA, COAD, SKCM, UCEC, CHOL).
    """
    _set_rc(5.2)
    e6 = np.load(ROOT / "out" / "extfig6_data.npz", allow_pickle=True)
    y_true = np.array([str(x) for x in e6["y_po"]])
    y_pred = np.array([str(x) for x in e6["pred_po"]])
    prob = e6["prob_po"].astype(float)

    classes = ["BRCA", "COAD", "SKCM", "UCEC", "CHOL"]
    c_pal = {"BRCA": "#3567B0", "COAD": "#248272", "SKCM": "#735BA0", "UCEC": "#D4842A", "CHOL": "#C44E44"}
    pred_cols = ["BRCA", "COAD", "SKCM", "UCEC", "Other"]

    mat = np.zeros((5, 5), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        if yt in classes:
            mat[classes.index(yt), pred_cols.index(yp) if yp in pred_cols[:4] else 4] += 1
    row_tot = mat.sum(axis=1, keepdims=True)
    row_pct = mat / np.maximum(row_tot, 1)

    fig = plt.figure(figsize=(3.55, 1.92), facecolor="white")
    gs = GridSpec(1, 2, width_ratios=[1.38, 1.05], wspace=0.22, top=0.80, bottom=0.19, left=0.14, right=0.98, figure=fig)
    ax_m = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])

    cmap_cm = mcolors.LinearSegmentedColormap.from_list("cm_ed", ["#F6F8FC", "#B8D3EE", "#3D74B8", "#163566"])
    for i in range(5):
        for j in range(5):
            v = mat[i, j]; p = row_pct[i, j]
            is_diag = (i == j and j < 4)
            col = cmap_cm(p) if (is_diag or v == 0) else ("#F4C3BB" if p > 0.4 else "#FBE7E4")
            ax_m.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, facecolor=col, edgecolor="white", lw=0.8))
            txt = "·" if v == 0 else f"{v}\n({p*100:.0f}%)"
            dark = is_diag and p > 0.55
            ax_m.text(j, i, txt, ha="center", va="center", fontsize=4.2 if v > 0 else 5.2,
                      fontweight="bold" if v > 0 else "normal",
                      color="white" if dark else (PAL["ink"] if v > 0 else "#C5CDD8"), linespacing=0.92)
    ax_m.add_patch(Rectangle((-0.50, -0.50), 5.0, 5.0, fill=False, edgecolor="#CBD5E1", lw=0.6))
    ax_m.set_xlim(-0.52, 4.52); ax_m.set_ylim(4.52, -0.52)
    ax_m.set_xticks(range(5)); ax_m.set_xticklabels(pred_cols, fontsize=4.45)
    ax_m.set_yticks(range(5)); ax_m.set_yticklabels([f"{c} ({row_tot[i,0]})" for i, c in enumerate(classes)], fontsize=4.45)
    ax_m.set_xlabel("Predicted primary site", fontsize=4.75, labelpad=2.5)
    ax_m.set_ylabel("Clinical site", fontsize=4.75, labelpad=2.0)
    ax_m.tick_params(length=0, pad=1.8)
    for spn in ax_m.spines.values():
        spn.set_visible(False)

    # Right: True KDE Half-Violin Raincloud with cancer-colored dots!
    matched = (y_true == y_pred)
    rng = np.random.default_rng(17)
    yg = np.linspace(0.15, 1.02, 160)
    for xi, (mask, fill_c, lbl_top) in enumerate([
        (matched, "#C7DCF2", "med 0.92"),
        (~matched, "#F5CEC8", "med 0.61"),
    ]):
        vals = prob[mask]
        cts = y_true[mask]
        kde = gaussian_kde(vals, bw_method=0.35 if len(vals) > 10 else 0.55)
        dens = kde(yg)
        dens = dens / max(dens.max(), 1e-6) * 0.34
        # Left half-violin density
        ax_r.fill_betweenx(yg, xi - dens - 0.03, xi - 0.03, facecolor=fill_c, edgecolor=PAL["slate"], lw=0.45, alpha=0.85, zorder=2)
        # Sleek quantile bar on spine x = xi
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax_r.plot([xi, xi], [q25, q75], color=PAL["ink"], lw=1.8, solid_capstyle="round", zorder=5)
        ax_r.scatter([xi], [med], s=14, fc="white", ec=PAL["ink"], lw=0.8, zorder=6)
        # Right cohort-colored jittered patient dots!
        for v, ct in zip(vals, cts):
            ax_r.scatter([xi + 0.06 + rng.uniform(0.0, 0.24)], [v], s=8.5,
                         fc=c_pal.get(ct, PAL["slate"]), ec="white", lw=0.22, alpha=0.90, zorder=4)
        ax_r.text(xi, 1.055, lbl_top, ha="center", va="bottom", fontsize=4.35, fontweight="bold",
                  color=PAL["navy"] if xi == 0 else PAL["coral"])

    ax_r.axhline(float(np.median(prob)), color="#94A3B8", lw=0.65, ls="--", zorder=1)
    ax_r.set_xticks([0, 1]); ax_r.set_xticklabels([f"Matched\n(n={int(matched.sum())})", f"Missed\n(n={int((~matched).sum())})"], fontsize=4.45)
    ax_r.set_xlim(-0.46, 1.44); ax_r.set_ylim(0.14, 1.13); ax_r.set_yticks([0.2, 0.5, 0.8, 1.0])
    ax_r.set_ylabel("OOF posterior", fontsize=4.7, labelpad=2)
    ax_r.spines["top"].set_visible(False); ax_r.spines["right"].set_visible(False)
    ax_r.grid(True, axis="y", color=PAL["grid"], lw=0.4, zorder=0); ax_r.set_axisbelow(True)

    # Compact cohort dot legend along bottom right
    leg_c = [Line2D([0], [0], marker="o", color="none", mfc=c_pal[c], mec="none", ms=3.5, label=c) for c in classes]
    fig.legend(handles=leg_c, loc="lower right", bbox_to_anchor=(0.985, 0.005), ncol=5, frameon=False,
               fontsize=3.95, handletextpad=0.12, columnspacing=0.42)
    fig.suptitle("ATAC-only CUP primary-site matrix (59/65 = 90.8%) & raincloud",
                 x=0.02, y=0.975, ha="left", fontsize=5.55, fontweight="bold", color=PAL["ink"])
    _save(fig, "New_F7_CUP_Confusion_Raincloud_Editorial")


def export_f7_rnaseq_editorial_pair() -> None:
    """High-end editorial RNA-seq pair:
      1. New_F7_RNAseq_SlopeArrow_Editorial.pdf: Sleek gradient-arrow 4ch -> 5ch cross-gene repression
         shift plot + per-gene median r anchor dots (zero clunky flat bars!)
      2. New_F7_RNAseq_DonutGrid_Editorial.pdf: Crisp 2x2 Precision Donut-Ring Grid (each with 50%
         null tick) + sleek bottom 97.2% replication micro-bar!
    """
    _set_rc(5.2)
    df = pd.read_csv(ROOT / "ChromaMethyl_BioRender_SourceData" / "Fig6" / "Fig6ef_62donors_rnaseq_validation.csv")
    n = len(df)
    y = np.arange(n, dtype=float)
    c_pal = {"BRCA": "#3567B0", "COAD": "#248272", "SKCM": "#735BA0", "UCEC": "#D4842A"}

    # --- Panel 7i: Sleek Precision Shift-Connector Plot (ZERO clunky flat bars!) ---
    fig, ax = plt.subplots(figsize=(2.85, 1.92), facecolor="white")
    # Subtle soft repression backdrop on negative side
    ax.axvspan(-0.66, 0.0, facecolor="#F7FAFE", alpha=0.85, zorder=0)
    ax.axvline(0.0, color=PAL["ink"], lw=0.75, zorder=2)

    r4 = df["cross_gene_4ch_r"].to_numpy()
    r5 = df["cross_gene_5ch_r"].to_numpy()
    pg = df["per_gene_median_r"].to_numpy()

    for i, r in df.iterrows():
        col = c_pal[r["cancer"]]
        # Subtle row guide track from 0 to r5
        ax.plot([0.0, r5[i]], [i, i], color="#DCE4EE", lw=0.9, zorder=1)
        # Bold directional shift connector arrow from 4ch DNA -> 5ch ATAC!
        ax.annotate(
            "", xy=(r5[i] + 0.012, i), xytext=(r4[i] - 0.008, i),
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=col, lw=1.65),
            zorder=4,
        )
        # Hollow slate circle = 4ch DNA-only; solid rich circle = 5ch ATAC; warm diamond = per-gene med r
        ax.scatter([r4[i]], [i], s=24, fc="white", ec=PAL["slate"], lw=1.0, zorder=5)
        ax.scatter([r5[i]], [i], s=32, fc=col, ec="white", lw=0.55, zorder=6)
        ax.scatter([pg[i]], [i], s=22, marker="D", fc=PAL["amber"], ec="white", lw=0.45, zorder=6)

        # Clean editorial callouts (exact r5 left of dot, Δr shift right above arrow, per-gene r above diamond)
        ax.text(r5[i] - 0.018, i, f"{r5[i]:.2f}", ha="right", va="center", fontsize=4.55, fontweight="bold", color=col)
        ax.text((r4[i] + r5[i]) / 2.0, i - 0.25, f"Δ{r5[i] - r4[i]:+.2f}", ha="center", va="bottom",
                fontsize=4.0, fontweight="bold", color=col)
        ax.text(pg[i], i - 0.25, f"{pg[i]:.2f}*", ha="center", va="bottom", fontsize=4.0, color="#9A5B14")

    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['cancer']}\n(n={int(r['n_pred_only_RNAseq'])})" for _, r in df.iterrows()], fontsize=4.7, linespacing=0.95)
    ax.invert_yaxis()
    ax.set_xlim(-0.67, 0.03)
    ax.set_ylim(n - 0.35, -0.68)
    ax.set_xticks([-0.6, -0.4, -0.2, 0.0])
    ax.set_xticklabels(["−0.6", "−0.4", "−0.2", "0.0"], fontsize=4.6)
    ax.set_xlabel("Promoter β vs. RNA-seq r  (stronger repression ←)", fontsize=4.85)
    ax.set_title("Orthogonal RNA-seq shift (n = 62 ATAC-only)", loc="left", pad=17, fontsize=5.55, fontweight="bold")

    leg_i = [
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=PAL["slate"], mew=0.95, ms=4.2, label="4ch DNA"),
        Line2D([0], [0], marker="o", color="none", mfc=PAL["blue"], mec="white", ms=4.8, label="5ch ATAC"),
        Line2D([0], [0], marker="D", color="none", mfc=PAL["amber"], mec="white", ms=4.0, label="Per-gene med (*P=.005)"),
    ]
    ax.legend(handles=leg_i, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3, frameon=False,
              fontsize=4.05, handletextpad=0.18, columnspacing=0.48)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(True, axis="x", color=PAL["grid"], lw=0.42, zorder=0); ax.set_axisbelow(True)
    _save(fig, "New_F7_RNAseq_SlopeArrow_Editorial")

    # --- Panel 7j: Ultra-Refined 2x2 Precision Donut-Ring Grid + Sleek Bottom Replication Bar ---
    fig = plt.figure(figsize=(2.55, 1.92), facecolor="white")
    gs = GridSpec(3, 2, height_ratios=[1.0, 1.0, 0.36], hspace=0.14, wspace=0.06,
                  top=0.84, bottom=0.03, left=0.03, right=0.97, figure=fig)

    for idx, r in df.iterrows():
        ax_d = fig.add_subplot(gs[idx // 2, idx % 2])
        pct = float(r["pct_negative_genes"])
        col = c_pal[r["cancer"]]
        # Start at 12 o'clock (90 deg), sweep clockwise by pct%
        theta_end = 90.0
        theta_start = 90.0 - 360.0 * (pct / 100.0)
        # Background full ring (pale mist)
        ax_d.add_patch(Wedge((0, 0), 1.0, 0, 360, width=0.28, facecolor="#E8EEF4", edgecolor="none", zorder=1))
        # Active repression arc (rich cohort hue)
        ax_d.add_patch(Wedge((0, 0), 1.0, theta_start, theta_end, width=0.28, facecolor=col, edgecolor="white", lw=0.6, zorder=2))
        # Precision 50% null tick mark at 6 o'clock (270 deg)
        ax_d.plot([0.0, 0.0], [-1.07, -0.66], color=PAL["ink"], lw=0.85, ls="--", zorder=4)
        # Centered crisp readout inside ring
        ax_d.text(0.0, 0.24, r["cancer"], ha="center", va="center", fontsize=4.65, fontweight="bold", color=PAL["muted"])
        ax_d.text(0.0, -0.05, f"{pct:.1f}%", ha="center", va="center", fontsize=6.2, fontweight="bold", color=col)
        ax_d.text(0.0, -0.34, f"{int(r['n_genes']):,} g", ha="center", va="center", fontsize=3.95, color=PAL["slate"])
        ax_d.set_xlim(-1.18, 1.18); ax_d.set_ylim(-1.16, 1.12); ax_d.set_aspect("equal"); ax_d.axis("off")

    # Sleek bottom replication micro-bar (97.2% across 1,234 measured-negative genes)
    ax_rep = fig.add_subplot(gs[2, :])
    ax_rep.add_patch(Rectangle((0.0, 0.16), 100.0, 0.44, fc="#E8EEF4", ec="none", zorder=1))
    ax_rep.add_patch(Rectangle((0.0, 0.16), 97.2, 0.44, fc=PAL["teal"], ec="none", zorder=2))
    ax_rep.plot([50.0, 50.0], [0.10, 0.66], color=PAL["ink"], lw=0.75, ls="--", zorder=3)
    ax_rep.text(2.5, 0.38, r"Measured-neg. replication: 97.2% (n = 1,234, $P = 1.8\times 10^{-27}$)",
                ha="left", va="center", fontsize=4.05, fontweight="bold", color="white", zorder=5)
    ax_rep.set_xlim(0, 100); ax_rep.set_ylim(0, 0.80); ax_rep.axis("off")

    fig.suptitle("Negative-r gene share (4/4 vs. 50% null)", x=0.04, y=0.975, ha="left", fontsize=5.55, fontweight="bold", color=PAL["ink"])
    fig.text(0.96, 0.905, "dashed tick = 50% null", ha="right", va="top", fontsize=4.0, color=PAL["muted"])
    _save(fig, "New_F7_RNAseq_DonutGrid_Editorial")


def main() -> None:
    export_f5_cancer_wgbs_editorial()
    export_f7_cup_raincloud_editorial()
    export_f7_rnaseq_editorial_pair()
    print("\nALL 4 HIGH-END NATURE EDITORIAL PANELS EXPORTED!")


if __name__ == "__main__":
    main()
