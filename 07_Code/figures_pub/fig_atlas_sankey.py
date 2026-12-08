#!/usr/bin/env python3
"""Figure 6 (ChromaMethyl Editorial Style): 404-Donor Pan-Cancer Methylome Atlas Provenance,
Cohort Coverage, Top-12 OOF Accuracy Matrix, Downstream Biological Fidelity,
62-Donor RNA-seq Validation, 404-Donor PCA, Clustered 23×23 Similarity Matrix & Top-10 Boxplots.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib.colors as mcolors
from matplotlib.patches import Ellipse, Rectangle
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from figstyle_pub import (
    CMAP_BIOPHYS_DIV,
    CMAP_BIOPHYS_SEQ,
    DOUBLE_COL_W,
    PAL,
    SankeyFlow,
    SankeyNode,
    add_heatmap_cell_grid,
    apply_pub_style,
    draw_sankey,
    place_aligned_panel_labels,
    save_pub_fig,
    style_box_frame,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=r"F:\ChromaMethyl_data_20261119\01_raw\metadata\donors_manifest_summary.json")
    ap.add_argument("--pc-json", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\tcga_pancancer339.json")
    ap.add_argument("--out-dir", default=r"e:\antigravity\melody\figures_pub\out")
    args = ap.parse_args()

    apply_pub_style()
    meta = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    pc = json.loads(Path(args.pc_json).read_text(encoding="utf-8"))
    vc = meta["verified_counts"]
    meas_c, po_c, qc_c = meta["per_cancer_measured"], meta["per_cancer_atac_only"], meta["per_cancer_qc_pass"]

    fig = plt.figure(figsize=(DOUBLE_COL_W, 13.00))
    gs = fig.add_gridspec(6, 1, height_ratios=[0.90, 1.08, 0.84, 1.12, 1.18, 0.96], hspace=0.52)

    # Panel a: 4-Column Vector Sankey (wide right-side label spacing — zero overlap!)
    ax_a = fig.add_subplot(gs[0])
    focus_cancers = ["BRCA", "COAD", "KIRP", "PRAD", "LUAD", "STAD", "SKCM", "UCEC", "CHOL"]
    other_meas = sum(v for k, v in meas_c.items() if k not in focus_cancers)

    nodes = [
        SankeyNode("raw", "TCGA-ATAC\nData S1 v4", 0, PAL["slate"], f"n = {vc['sample_rows']}", label_side="left"),
        SankeyNode("qc_pass", "QC-passed", 1, PAL["blue"], f"n = {vc['passed_qc']} (83.3%)", label_side="left"),
        SankeyNode("qc_fail", "QC-failed /\nmissing", 1, PAL["grey"], f"n = {vc['qc_failed_or_missing']} (16.7%)", label_side="left"),
        SankeyNode("measured", "Measured 450K + ATAC", 2, PAL["teal"], f"n = {vc['with_450k']} (5-fold OOF)", label_side="left"),
        SankeyNode("pred_only", "ATAC-only (no 450K)", 2, PAL["amber"], f"n = {vc['atac_only_qc_pass']} (pred-only)", label_side="left"),
    ]
    col3_order = [
        ("KIRP", PAL["blue_dark"]), ("PRAD", PAL["blue"]), ("LUAD", PAL["sky"]), ("STAD", PAL["slate"]),
        ("OTHER", PAL["grey"]), ("BRCA", PAL["teal_dark"]), ("COAD", PAL["teal"]),
        ("UCEC", PAL["amber"]), ("SKCM", PAL["amber_dark"]), ("CHOL", PAL["coral"]),
    ]
    for cid, col_hex in col3_order:
        if cid == "OTHER":
            lbl = f"Other 14 cancers  {other_meas}"
        else:
            m_n, p_n = meas_c.get(cid, 0), po_c.get(cid, 0)
            lbl = f"{cid}  {m_n + p_n} ({m_n}+{p_n}*)" if p_n > 0 else f"{cid}  {m_n}"
        nodes.append(SankeyNode(f"c_{cid}", lbl, 3, col_hex, label_side="right"))

    flows = [
        SankeyFlow("raw", "qc_pass", vc["passed_qc"], color=PAL["blue"], alpha=0.25),
        SankeyFlow("raw", "qc_fail", vc["qc_failed_or_missing"], color=PAL["grey"], alpha=0.40),
        SankeyFlow("qc_pass", "measured", vc["with_450k"], color=PAL["teal"], alpha=0.26),
        SankeyFlow("qc_pass", "pred_only", vc["atac_only_qc_pass"], color=PAL["amber"], alpha=0.40),
    ]
    for cid, _ in col3_order:
        if cid == "OTHER":
            flows.append(SankeyFlow("measured", "c_OTHER", other_meas, color=PAL["teal"], alpha=0.22))
        else:
            m_n, p_n = meas_c.get(cid, 0), po_c.get(cid, 0)
            if m_n > 0:
                flows.append(SankeyFlow("measured", f"c_{cid}", m_n, color=PAL["teal"], alpha=0.24))
            if p_n > 0:
                flows.append(SankeyFlow("pred_only", f"c_{cid}", p_n, color=PAL["amber"], alpha=0.52))

    draw_sankey(
        ax_a, nodes=nodes, flows=flows,
        col_x=[0.12, 0.34, 0.60, 0.80],
        col_titles=["GDC manifest", "Quality control", "Atlas modality layer", "23 TCGA cancer cohorts"],
        node_width=0.017, pad_frac=0.026, y_min=0.10, y_max=0.88,
        label_fontsize=4.7, sublabel_fontsize=4.4, title_fontsize=5.5,
        min_node_h=0.018, min_right_gap=0.078,
    )
    ax_a.text(0.01, -0.02, "* Parentheses: measured + ATAC-only donors (65 predicted-only across 5 cancers; 404 × 486,427 CpGs).",
              ha="left", va="bottom", fontsize=4.4, color=PAL["muted"], style="italic")

    # Row 2: Panels b, c, d
    gs_mid = gs[1].subgridspec(1, 3, width_ratios=[1.22, 1.15, 0.92], wspace=0.46)

    # Panel b: All 23 Cancers Borderless Stacked Coverage
    ax_b = fig.add_subplot(gs_mid[0, 0])
    cancers_sorted = sorted(qc_c.keys(), key=lambda c: (qc_c[c], meas_c.get(c, 0)), reverse=True)
    x_pos = np.arange(len(cancers_sorted))
    m_vals = np.array([meas_c.get(c, 0) for c in cancers_sorted])
    p_vals = np.array([po_c.get(c, 0) for c in cancers_sorted])
    ax_b.bar(x_pos, m_vals, color=PAL["blue"], edgecolor="none", width=0.72, label="Measured (339)", zorder=3)
    ax_b.bar(x_pos, p_vals, bottom=m_vals, color=PAL["amber"], edgecolor="none", width=0.72, label="ATAC-only (65)", zorder=3)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(cancers_sorted, fontsize=3.9, rotation=90, ha="center")
    ax_b.set_ylabel("QC-passed donors")
    ax_b.set_xlim(-0.7, len(cancers_sorted) - 0.3); ax_b.set_ylim(0, 84)
    ax_b.legend(loc="upper right", fontsize=4.5, frameon=False)
    ax_b.set_title("Cohort donor coverage (n = 404)", loc="left", pad=5)

    # Panel c: Top-12 Cohort 4-Metric Heatmap + Pred-Only Mini-Bars (airy steel-blue + white cell dividers)
    gs_c = gs_mid[0, 1].subgridspec(1, 2, width_ratios=[3.6, 1.15], wspace=0.08)
    ax_c = fig.add_subplot(gs_c[0, 0])
    ax_c_bar = fig.add_subplot(gs_c[0, 1], sharey=ax_c)
    r5_pc, r4_pc = pc["results"]["5ch"]["test_per_cancer"], pc["results"]["4ch"]["test_per_cancer"]
    top12 = sorted(qc_c.keys(), key=lambda c: qc_c[c], reverse=True)[:12]
    raw_mat, po_pcts = np.zeros((12, 4)), np.zeros(12)
    for i, c in enumerate(top12):
        s5, s4, mae5 = r5_pc[c]["macro_spearman"], r4_pc[c]["macro_spearman"], r5_pc[c]["macro_mae"]
        raw_mat[i] = [s5, s4, s5 - s4, mae5]
        po_pcts[i] = 100.0 * po_c.get(c, 0) / max(qc_c[c], 1)

    norm_mat = np.zeros_like(raw_mat)
    for j in range(4):
        col_v = raw_mat[:, j]
        sc = (col_v - col_v.min()) / max(col_v.max() - col_v.min(), 1e-9)
        norm_mat[:, j] = (1.0 - sc) if j == 3 else sc

    ax_c.imshow(norm_mat, cmap=CMAP_BIOPHYS_SEQ, vmin=-0.12, vmax=1.25, aspect="auto")
    fmt_specs = ["{:.3f}", "{:.3f}", "+{:.3f}", "{:.3f}"]
    for i in range(12):
        for j in range(4):
            tcol = PAL["white"] if norm_mat[i, j] > 0.72 else PAL["ink"]
            ax_c.text(j, i, fmt_specs[j].format(raw_mat[i, j]), ha="center", va="center", fontsize=4.3, color=tcol)
    ax_c.set_xticks(np.arange(4))
    ax_c.set_xticklabels(["5ch\nSp", "4ch\nSp", "ΔSp", "5ch\nMAE"], fontsize=4.6)
    ax_c.set_yticks(np.arange(12))
    ax_c.set_yticklabels([f"{c} ({qc_c[c]})" for c in top12], fontsize=4.6)
    add_heatmap_cell_grid(ax_c, 12, 4, lw=0.45)
    ax_c.set_title("Top-12 cohort OOF performance", loc="left", pad=5)

    yc_b = np.arange(12)
    ax_c_bar.barh(yc_b, po_pcts, height=0.58, color=PAL["amber"], edgecolor="none", zorder=3)
    for i, pv in enumerate(po_pcts):
        if pv > 0:
            ax_c_bar.text(pv + 3.0, i, f"{pv:.0f}%", va="center", ha="left", fontsize=4.2, color=PAL["amber_dark"])
    ax_c_bar.set_xlim(0, 62); ax_c_bar.set_xticks([0, 25, 50]); ax_c_bar.set_xticklabels(["0", "25", "50%"], fontsize=4.2)
    ax_c_bar.set_xlabel("Pred-only", fontsize=4.5, color=PAL["muted"])
    ax_c_bar.tick_params(axis="y", left=False, labelleft=False)

    # Panel d: OOF Biological Fidelity (consistent decimal formatting + slim bars)
    ax_d = fig.add_subplot(gs_mid[0, 2])
    oof_tasks = [
        ("DMC top-1% sign", 0.933, PAL["blue"], "0.933"),
        ("Pan-cancer NMI", 0.830, PAL["sky"], "0.830"),
        ("Pan-cancer ARI", 0.652, PAL["sky"], "0.652"),
        ("TME: Epithelial", 0.648, PAL["teal"], "0.648"),
        ("TME: Stromal", 0.559, PAL["teal"], "0.559"),
        ("DMC med. Δβ r", 0.529, PAL["blue"], "0.529"),
        ("TME: Immune", 0.496, PAL["teal"], "0.496"),
    ]
    yd = np.arange(len(oof_tasks))
    ax_d.barh(yd, [t[1] for t in oof_tasks], height=0.48, color=[t[2] for t in oof_tasks], edgecolor="none", zorder=3)
    for i, (_, v, _, txt) in enumerate(oof_tasks):
        ax_d.text(v + 0.018, i, txt, va="center", ha="left", fontsize=4.5, color=PAL["ink"])
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([t[0] for t in oof_tasks], fontsize=4.7)
    ax_d.invert_yaxis(); ax_d.set_xlim(0.0, 1.15)
    ax_d.set_xlabel("Strict 5-fold OOF score (n = 339)")
    ax_d.set_title("OOF biological fidelity", loc="left", pad=5)

    # Row 3: Panels e, f (Borderless flat bars, clean titles)
    gs_bot = gs[2].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.38)
    ax_e = fig.add_subplot(gs_bot[0, 0])
    c_rna = ["BRCA (31)", "COAD (15)", "SKCM (9)", "UCEC (7)"]
    neg_pct = [79.9, 74.9, 67.4, 68.3]
    med_r = [-0.209, -0.214, -0.217, -0.250]
    xe = np.arange(len(c_rna))
    ax_e.bar(xe, neg_pct, width=0.46, color=PAL["blue"], edgecolor="none", zorder=3)
    ax_e.axhline(50.0, color=PAL["muted"], ls="--", lw=0.55, zorder=2)
    ax_e.text(3.38, 50.0, "50%\nnull", ha="left", va="center", fontsize=4.2, color=PAL["muted"])
    for i, (pct, rv) in enumerate(zip(neg_pct, med_r)):
        ax_e.text(i, pct + 2.0, f"{pct:.1f}%\n(r={rv:.3f})", ha="center", va="bottom", fontsize=4.4, color=PAL["ink"], linespacing=1.10)
    ax_e.set_xticks(xe); ax_e.set_xticklabels(c_rna, fontsize=4.9)
    ax_e.set_xlim(-0.55, 4.05); ax_e.set_ylim(0, 102)
    ax_e.set_ylabel("Negatively correlated genes (%)")
    ax_e.set_title("ATAC-only RNA-seq concordance (n = 62)", loc="left", pad=5)

    ax_f = fig.add_subplot(gs_bot[0, 1])
    r4_cg, r5_cg = [-0.409, -0.373, -0.427, -0.375], [-0.528, -0.520, -0.562, -0.514]
    xf, wf = np.arange(len(c_rna)), 0.34
    ax_f.bar(xf - wf / 2, [-v for v in r4_cg], width=wf, color=PAL["grey"], edgecolor="none", label="4ch DNA-only", zorder=3)
    ax_f.bar(xf + wf / 2, [-v for v in r5_cg], width=wf, color=PAL["blue"], edgecolor="none", label="5ch ChromaMethyl", zorder=3)
    for i, (v4, v5) in enumerate(zip(r4_cg, r5_cg)):
        ax_f.text(i + wf / 2, -v5 + 0.014, f"{-v5:.3f}", ha="center", va="bottom", fontsize=4.4, color=PAL["blue_dark"])
    ax_f.set_xticks(xf); ax_f.set_xticklabels(c_rna, fontsize=4.9)
    ax_f.set_ylim(0.0, 0.74)
    ax_f.set_ylabel("|Spearman r| (repression)")
    ax_f.set_title("Cross-gene promoter–RNA correlation", loc="left", pad=5)
    ax_f.legend(loc="upper right", ncol=2, fontsize=4.5, frameon=False)

    # Row 4: Panels g, h, i (extra wspace so h colorbar clears i y-ticks!)
    gs_r4 = gs[3].subgridspec(1, 3, width_ratios=[1.10, 1.18, 1.02], wspace=0.56)
    atlas_dir = Path(r"F:\ChromaMethyl_data_20261119\02_processed\atlas_404\atlas_oof_release\tcga_atlas_package_v404_oof_20261124")
    pats_a = list(csv.DictReader(open(atlas_dir / "patients.tsv", encoding="utf-8"), delimiter="\t"))
    p5_sub = np.nan_to_num(np.load(atlas_dir / "pred_5ch.npy", mmap_mode="r")[:, ::40].astype(np.float32), nan=0.5)
    coh_a = np.array([r["cohort"] for r in pats_a])
    is_po = np.array([r["predicted_only"] == "true" for r in pats_a])
    top_var_idx = np.argsort(p5_sub.std(axis=0))[-1500:]
    p5_var = p5_sub[:, top_var_idx]

    # Organ-system 7-group biological palette shared cleanly across Panel g (t-SNE) and Panel h (23x23 similarity)
    ORGAN_GROUPS = [
        ("Breast / Gyn",       "#D44E44", {"BRCA", "UCEC", "CESC"}),
        ("GI / Hepatic",       "#DB8C1E", {"COAD", "STAD", "LIHC", "CHOL"}),
        ("Renal",              "#1D8A78", {"KIRC", "KIRP"}),
        ("CNS / Neural",       "#7C52A3", {"LGG", "GBM", "SKCM", "PCPG"}),
        ("Thoracic / Squam.",  "#2D6AB0", {"LUAD", "LUSC", "HNSC", "BLCA", "ESCA", "MESO"}),
        ("Prostate / Germ",    "#4CA3D4", {"PRAD", "TGCT"}),
        ("Endocrine",          "#4E9954", {"THCA", "ACC"}),
    ]
    coh_to_col = {}
    for _, ocol, oset in ORGAN_GROUPS:
        for oc in oset:
            coh_to_col[oc] = ocol

    # Panel g: 404-Donor Pan-Cancer Cosine t-SNE Manifold (clean organ-system islands + crisp triangles for 65 ATAC-only!)
    ax_g = fig.add_subplot(gs_r4[0, 0])
    x30 = PCA(n_components=30, random_state=42).fit_transform(p5_var)
    z_404 = TSNE(n_components=2, perplexity=22, metric="cosine", init="pca",
                 learning_rate="auto", random_state=42).fit_transform(x30)
    ax_g.set_facecolor("#FFFFFF")
    for oname, ocol, oset in ORGAN_GROUPS:
        om = np.isin(coh_a, list(oset))
        if (om & (~is_po)).any():
            ax_g.scatter(z_404[om & (~is_po), 0], z_404[om & (~is_po), 1],
                         s=7.2, color=ocol, alpha=0.80, edgecolors="none", label=oname, zorder=3)
        if (om & is_po).any():
            ax_g.scatter(z_404[om & is_po, 0], z_404[om & is_po, 1],
                         s=10.5, marker="^", facecolor=ocol, edgecolor="#181C20", lw=0.38, alpha=0.94, zorder=5)
    # Direct island callouts with crisp white halo
    halo = [pe.withStroke(linewidth=1.5, foreground="#FFFFFF")]
    island_lbls = [
        ("BRCA",  ["BRCA"],        (+1.2, +5.2)),
        ("COAD",  ["COAD"],        (+0.8, +7.2)),
        ("PRAD",  ["PRAD"],        (-2.0, +4.2)),
        ("KIRP",  ["KIRP"],        (+0.5, -4.8)),
        ("KIRC",  ["KIRC"],        (+5.2, -3.5)),
        ("LIHC",  ["LIHC"],        (+0.5, -4.6)),
        ("LGG/GBM", ["LGG", "GBM"], (-5.5, +2.8)),
        ("SKCM",  ["SKCM"],        (+4.5, +2.4)),
        ("THCA",  ["THCA"],        (+1.0, +4.2)),
        ("LUAD",  ["LUAD"],        (+7.2, -1.8)),
    ]
    for dlbl, c_list, (dx, dy) in island_lbls:
        cm = np.isin(coh_a, c_list)
        if cm.any():
            cx_i, cy_i = float(np.median(z_404[cm, 0])), float(np.median(z_404[cm, 1]))
            ax_g.text(cx_i + dx, cy_i + dy, dlbl, fontsize=3.75, fontweight="bold",
                      color="#20262D", ha="center", va="center", path_effects=halo, zorder=7)
    ax_g.scatter([], [], s=8, marker="o", color="#4A525C", label="OOF (339)")
    ax_g.scatter([], [], s=12, marker="^", facecolor="#4A525C", edgecolor="#181C20", lw=0.48, label="ATAC (65)")
    xpad = (z_404[:, 0].max() - z_404[:, 0].min()) * 0.14
    ypad = (z_404[:, 1].max() - z_404[:, 1].min()) * 0.20
    ax_g.set_xlim(z_404[:, 0].min() - xpad, z_404[:, 0].max() + xpad)
    ax_g.set_ylim(z_404[:, 1].min() - ypad, z_404[:, 1].max() + ypad)
    ax_g.set_xticks([]); ax_g.set_yticks([])
    ax_g.set_xlabel("t-SNE 1 (top-1,500 var. CpGs)"); ax_g.set_ylabel("t-SNE 2")
    ax_g.set_title("404-donor pan-cancer manifold", loc="left", pad=4)
    style_box_frame(ax_g, color="#C5CDD6", lw=0.45)
    ax_g.legend(loc="upper center", bbox_to_anchor=(0.50, -0.11), fontsize=3.45, ncol=3,
                frameon=False, handletextpad=0.14, columnspacing=0.40, labelspacing=0.20)

    # Panel h: 23×23 Clustered Cohort Similarity with taller dendrogram
    gs_h = gs_r4[0, 1].subgridspec(3, 2, height_ratios=[0.22, 0.055, 1.00], width_ratios=[18.0, 1.0],
                                   hspace=0.03, wspace=0.07)
    ax_h_dend = fig.add_subplot(gs_h[0, 0])
    ax_h_org  = fig.add_subplot(gs_h[1, 0])
    ax_h      = fig.add_subplot(gs_h[2, 0])
    ax_h_cb   = fig.add_subplot(gs_h[2, 1])

    u_cohs = sorted(np.unique(coh_a))
    cents = np.vstack([p5_var[coh_a == c].mean(axis=0) for c in u_cohs])
    sim_23 = np.corrcoef(cents)
    d_mat = np.maximum(1.0 - np.clip(sim_23, -1, 1), 0.0)
    d_mat = 0.5 * (d_mat + d_mat.T)
    np.fill_diagonal(d_mat, 0.0)
    Z_23 = linkage(squareform(d_mat), method="average")
    order_23 = leaves_list(Z_23)
    sim_ord = sim_23[np.ix_(order_23, order_23)].copy()
    cohs_ord = [u_cohs[i] for i in order_23]

    # Top dendrogram
    dendrogram(Z_23, ax=ax_h_dend, orientation="top", no_labels=True, color_threshold=0,
               above_threshold_color="#5A636E")
    for ln in ax_h_dend.lines:
        ln.set_linewidth(0.48)
    for coll in ax_h_dend.collections:
        coll.set_linewidth(0.48)
    ax_h_dend.axis("off")
    ax_h_dend.set_title("Clustered 23×23 cohort similarity", loc="left", pad=2)

    # Top organ-system annotation color strip (matches Panel g palette!)
    ax_h_org.set_xlim(0, len(cohs_ord))
    ax_h_org.set_ylim(0, 1)
    for ci, cname in enumerate(cohs_ord):
        ax_h_org.add_patch(Rectangle((ci, 0), 1.0, 1.0, fc=coh_to_col.get(cname, "#9AA3AE"),
                                     ec="#FFFFFF", lw=0.25))
    ax_h_org.axis("off")

    # Mask self-diagonal (1.0) in clean light neutral grey so off-diagonal biological blocks shine!
    sim_plot = sim_ord.copy()
    np.fill_diagonal(sim_plot, np.nan)
    cmap_h23 = mcolors.LinearSegmentedColormap.from_list(
        "sapphire_sim23",
        ["#F8FAFD", "#DCEBF5", "#9EC8E4", "#4D8EC2", "#1B5692", "#0B2C59"],
    )
    cmap_h23.set_bad(color="#E8ECEF")
    im_23 = ax_h.imshow(sim_plot, cmap=cmap_h23, vmin=0.48, vmax=0.92, aspect="auto")

    # Highlight canonical PanCanAtlas organ-system super-clusters with crisp charcoal dashed boxes
    for grp_cohs in (["GBM", "LGG"], ["BLCA", "CESC", "LUSC", "ESCA", "HNSC"], ["KIRC", "KIRP"]):
        idxs = [cohs_ord.index(c) for c in grp_cohs if c in cohs_ord]
        if len(idxs) >= 2 and (max(idxs) - min(idxs) == len(idxs) - 1):
            i0, n_g = min(idxs), len(idxs)
            ax_h.add_patch(Rectangle((i0 - 0.5, i0 - 0.5), n_g, n_g, fc="none",
                                     ec="#1E2329", lw=0.68, ls="--", zorder=5))

    ax_h.set_xticks(np.arange(len(cohs_ord)))
    ax_h.set_xticklabels(cohs_ord, rotation=72, ha="right", fontsize=3.05)
    ax_h.set_yticks(np.arange(len(cohs_ord)))
    ax_h.set_yticklabels(cohs_ord, fontsize=3.05)
    ax_h.tick_params(length=1.1, width=0.35, pad=1.0)
    style_box_frame(ax_h, color="#B8C1CC", lw=0.45)
    cb_23 = fig.colorbar(im_23, cax=ax_h_cb)
    cb_23.set_label("Pearson r", fontsize=4.2)
    cb_23.set_ticks([0.5, 0.6, 0.7, 0.8, 0.9])
    cb_23.ax.tick_params(labelsize=3.8, length=1.3, width=0.38)
    cb_23.outline.set_linewidth(0.38)

    # Panel i: Sorted Horizontal Per-Donor OOF Spearman Strip + IQR Range (zero alternating boxplots!)
    ax_i = fig.add_subplot(gs_r4[0, 2])
    mb_sub = np.load(atlas_dir / "measured_beta.npy", mmap_mode="r")[:, ::40].astype(np.float32)
    mm_sub = np.load(atlas_dir / "measured_mask.npy", mmap_mode="r")[:, ::40].astype(bool)
    coh_sps = {}
    for r in pats_a:
        if r["measured_450k"] == "true" and r["truth_column"] not in ("", "-1"):
            ar, tc, ck = int(r["atlas_row"]), int(r["truth_column"]), r["cohort"]
            m_ok = mm_sub[tc] & np.isfinite(mb_sub[tc]) & np.isfinite(p5_sub[ar])
            if m_ok.sum() >= 50:
                sp_v = float(spearmanr(mb_sub[tc, m_ok], p5_sub[ar, m_ok]).statistic)
                if np.isfinite(sp_v):
                    coh_sps.setdefault(ck, []).append(sp_v)
    top10_c = sorted(coh_sps.keys(), key=lambda c: len(coh_sps[c]), reverse=True)[:10]
    top10_c = sorted(top10_c, key=lambda c: float(np.median(coh_sps[c])), reverse=True)
    rng_i = np.random.default_rng(19)
    for idx_t, ck in enumerate(top10_c):
        vals_t = np.array(coh_sps[ck], dtype=float)
        yj = idx_t + rng_i.uniform(-0.22, 0.22, size=len(vals_t))
        ax_i.scatter(vals_t, yj, s=6.0, color="#7CA5CE", alpha=0.52, edgecolors="none", zorder=2)
        q25, med, q75 = np.percentile(vals_t, [25, 50, 75])
        ax_i.plot([q25, q75], [idx_t, idx_t], color="#1C457A", lw=1.25, solid_capstyle="round", zorder=4)
        ax_i.scatter([med], [idx_t], s=18, marker="o", facecolor=PAL["white"],
                     edgecolor="#1C457A", lw=0.85, zorder=5)
        ax_i.text(0.904, idx_t, f"({len(vals_t)})", ha="right", va="center", fontsize=3.8, color=PAL["muted"])
    ax_i.axvline(0.8384, color="#D65A4F", ls="--", lw=0.55, alpha=0.80, zorder=1)
    ax_i.set_yticks(np.arange(len(top10_c)))
    ax_i.set_yticklabels(top10_c, fontsize=4.3)
    ax_i.invert_yaxis()
    ax_i.set_xlim(0.72, 0.910)
    ax_i.set_xticks([0.75, 0.80, 0.85])
    ax_i.set_xlabel("Per-donor OOF Spearman")
    ax_i.set_title("Top-10 cohorts (donors + IQR)", loc="left", pad=4)

    # Row 5 (Panels j & k): 2×2 Focal Driver Promoter Methylation Manifold (4 key drivers, crisp larger tiles) + 5×5 Calibration Matrix
    gs_r5 = gs[4].subgridspec(1, 2, width_ratios=[1.35, 1.00], wspace=0.30)

    loci_drv = [
        ("FOXA1", "chr14", 37594825), ("ESR1", "chr6", 151807682),
        ("ERBB2", "chr17", 39700064), ("HNF4A", "chr20", 44355700),
    ]
    cpg_drv = {g: [] for g, _, _ in loci_drv}
    with gzip.open(atlas_dir / "cpg_annotations.tsv.gz", "rt") as f_ann:
        f_ann.readline()
        for line in f_ann:
            parts = line.split("\t")
            ch, pos_i, ci = parts[3], int(parts[4]), int(parts[0])
            for gn, gch, gtss in loci_drv:
                if ch == gch and abs(pos_i - gtss) <= 10000:
                    cpg_drv[gn].append(ci)

    p5_mmap = np.load(atlas_dir / "pred_5ch.npy", mmap_mode="r")
    manifold_tiles = []
    for gn, _, _ in loci_drv:
        idx_g = np.array(cpg_drv[gn], dtype=int)
        vals_g = np.nanmean(p5_mmap[:, idx_g].astype(np.float32), axis=1)
        manifold_tiles.append((gn, vals_g, True))

    gs_j_outer = gs_r5[0, 0].subgridspec(1, 2, width_ratios=[16.0, 0.9], wspace=0.06)
    gs_j = gs_j_outer[0, 0].subgridspec(2, 2, hspace=0.28, wspace=0.14)
    cmap_j_z = mcolors.LinearSegmentedColormap.from_list(
        "scanpy_z_bwr",
        ["#104385", "#3C7EC0", "#A9CBE6", "#EFF2F5", "#F4C2B2", "#D95D4B", "#9E1922"],
    )
    ax_j0 = None
    sc_last = None
    for idx_m, (tname, tvals, is_gene) in enumerate(manifold_tiles):
        rr, cc = divmod(idx_m, 2)
        ax_m = fig.add_subplot(gs_j[rr, cc])
        if idx_m == 0:
            ax_j0 = ax_m
        ax_m.set_facecolor("#FFFFFF")
        z_v = (tvals - float(np.nanmean(tvals))) / max(float(np.nanstd(tvals)), 1e-4)
        z_v = np.clip(z_v, -2.2, 2.2)
        ord_z = np.argsort(np.abs(z_v))
        sc_last = ax_m.scatter(
            z_404[ord_z, 0], z_404[ord_z, 1],
            c=z_v[ord_z], cmap=cmap_j_z, vmin=-2.2, vmax=2.2,
            s=5.5, alpha=0.92, edgecolors="none", zorder=3,
        )
        ax_m.set_xlim(z_404[:, 0].min() - xpad * 0.75, z_404[:, 0].max() + xpad * 0.75)
        ax_m.set_ylim(z_404[:, 1].min() - ypad * 0.75, z_404[:, 1].max() + ypad * 0.75)
        ax_m.set_aspect("equal", adjustable="box")
        ax_m.set_title(tname, fontsize=5.0, pad=2.0, fontweight="bold", fontstyle="italic")
        ax_m.set_xticks([]); ax_m.set_yticks([])
        style_box_frame(ax_m, color="#D0D7E0", lw=0.40)
    ax_j_cb = fig.add_subplot(gs_j_outer[0, 1])
    cb_j = fig.colorbar(sc_last, cax=ax_j_cb)
    cb_j.set_label("Promoter β z-score", fontsize=4.3)
    cb_j.set_ticks([-2, -1, 0, 1, 2])
    cb_j.set_ticklabels(["−2", "−1", "0", "+1", "+2"])
    cb_j.ax.tick_params(labelsize=3.9, length=1.3, width=0.38)
    cb_j.outline.set_linewidth(0.38)

    # Panel k: True 1:1 Square 5×5 Observed vs Strict-OOF Predicted β Calibration Matrix
    ax_k = fig.add_subplot(gs_r5[0, 1])
    rad_meta = json.loads(Path(r"e:\antigravity\melody\out\radar_suite_metrics.json").read_text(encoding="utf-8"))
    tmat = np.array(rad_meta["oof_5x5_pct"], dtype=float)
    im_k = ax_k.imshow(tmat, cmap=CMAP_BIOPHYS_SEQ, vmin=0.0, vmax=82.0, aspect="equal")
    bin_lbls = ["0.0–0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1.0"]
    for ri in range(5):
        for ci in range(5):
            v = tmat[ri, ci]
            ax_k.text(ci, ri, f"{v:.1f}%", ha="center", va="center", fontsize=4.3,
                      color=PAL["white"] if v > 44.0 else PAL["ink"],
                      fontweight="bold" if ri == ci else "normal")
    ax_k.set_xticks(np.arange(5)); ax_k.set_xticklabels(bin_lbls, fontsize=4.2, rotation=32, ha="right")
    ax_k.set_yticks(np.arange(5)); ax_k.set_yticklabels(bin_lbls, fontsize=4.2)
    ax_k.set_xlabel("Strict-OOF 5ch predicted β bin", fontsize=4.6)
    ax_k.set_ylabel("Observed 450K β bin", fontsize=4.6)
    add_heatmap_cell_grid(ax_k, 5, 5, lw=0.55)
    ax_k.set_title("5×5 OOF β calibration matrix (%)", loc="left", pad=4)
    cb_k = fig.colorbar(im_k, ax=ax_k, fraction=0.052, pad=0.04, aspect=18)
    cb_k.set_label("Row %", fontsize=4.3)
    cb_k.ax.tick_params(labelsize=3.9, length=1.3, width=0.38)
    cb_k.outline.set_linewidth(0.38)

    # Row 6 (Panels l & m): 65-Donor ATAC-Only Tissue-of-Origin (TOO) Confusion Matrix & Posterior Strip
    gs_r6 = gs[5, 0].subgridspec(1, 2, width_ratios=[1.22, 1.00], wspace=0.18)
    ax_l = fig.add_subplot(gs_r6[0, 0])
    ax_m = fig.add_subplot(gs_r6[0, 1])

    d_too = np.load(r"e:\antigravity\melody\out\extfig6_data.npz", allow_pickle=True)
    y_po = np.array([str(x) for x in d_too["y_po"]])
    pred_po = np.array([str(x) for x in d_too["pred_po"]])
    prob_po = np.asarray(d_too["prob_po"], dtype=float)
    true_cohs = ["BRCA", "COAD", "SKCM", "UCEC", "CHOL"]
    pred_cohs = ["BRCA", "COAD", "SKCM", "UCEC", "CHOL", "ESCA"]
    mat_t = np.zeros((len(true_cohs), len(pred_cohs)), dtype=int)
    for yt, yp in zip(y_po, pred_po):
        ii = true_cohs.index(yt)
        jj = pred_cohs.index(yp) if yp in pred_cohs else len(pred_cohs) - 1
        mat_t[ii, jj] += 1

    ax_l.set_facecolor("#FFFFFF")
    for gi in range(len(true_cohs) + 1):
        ax_l.axhline(gi - 0.5, color="#ECEFF3", lw=0.45, zorder=0)
    for gj in range(len(pred_cohs) + 1):
        ax_l.axvline(gj - 0.5, color="#ECEFF3", lw=0.45, zorder=0)
    for ii in range(len(true_cohs)):
        for jj in range(len(pred_cohs)):
            cnt = mat_t[ii, jj]
            if cnt == 0:
                ax_l.scatter([jj], [ii], s=2.2, color="#D8DEE6", edgecolors="none", zorder=1)
            else:
                is_diag = (ii == jj)
                col_b = "#28649E" if is_diag else "#D45F52"
                ec_b = "#163B61" if is_diag else "#8F3126"
                sz_b = 34.0 + 180.0 * (cnt / 30.0) ** 0.72
                ax_l.scatter([jj], [ii], s=sz_b, color=col_b, edgecolors=ec_b, linewidths=0.55, alpha=0.92, zorder=3)
                if sz_b >= 92:
                    ax_l.text(jj, ii, f"{cnt}", ha="center", va="center", fontsize=4.5, fontweight="bold", color="#FFFFFF", zorder=4)
                else:
                    ax_l.text(jj + 0.28, ii, f"{cnt}", ha="left", va="center", fontsize=4.2, fontweight="bold", color=ec_b, zorder=4)
    ax_l.set_xlim(-0.55, len(pred_cohs) - 0.45)
    ax_l.set_ylim(len(true_cohs) - 0.5, -0.5)
    ax_l.set_xticks(np.arange(len(pred_cohs)))
    ax_l.set_xticklabels(pred_cohs, fontsize=4.4, rotation=24, ha="right")
    ax_l.set_yticks(np.arange(len(true_cohs)))
    ax_l.set_yticklabels([f"{c} ({(y_po == c).sum()})" for c in true_cohs], fontsize=4.5)
    ax_l.set_xlabel("Predicted cohort (23-cancer clf.)", fontsize=4.6)
    ax_l.set_ylabel("True ATAC-only cohort", fontsize=4.6)
    style_box_frame(ax_l, color="#C2CAD4", lw=0.45)
    acc_tot = float(np.mean(y_po == pred_po)) * 100.0
    ax_l.set_title(f"ATAC-only tissue-of-origin ({int((y_po == pred_po).sum())}/65 = {acc_tot:.1f}%)", loc="left", pad=4)

    rng_p = np.random.default_rng(7)
    ax_m.xaxis.grid(True, lw=0.40, color="#ECEFF3", zorder=0)
    ax_m.axvline(0.50, color="#B6BFC9", lw=0.55, ls="--", zorder=1)
    for ii, c in enumerate(true_cohs):
        m_c = (y_po == c)
        ok_c = m_c & (pred_po == c)
        err_c = m_c & (pred_po != c)
        if ok_c.any():
            yj = ii + rng_p.uniform(-0.19, 0.19, size=int(ok_c.sum()))
            ax_m.scatter(prob_po[ok_c], yj, s=11.0, color="#2D6FA8", alpha=0.80,
                         edgecolors="#FFFFFF", linewidths=0.35, zorder=3, label="Correct (59)" if ii == 0 else None)
            med_p = float(np.median(prob_po[ok_c]))
            ax_m.plot([med_p, med_p], [ii - 0.26, ii + 0.26], color="#14375C", lw=1.25, zorder=4)
        if err_c.any():
            yj = ii + rng_p.uniform(-0.14, 0.14, size=int(err_c.sum()))
            ax_m.scatter(prob_po[err_c], yj, s=16.0, marker="x", color="#D45F52", linewidths=0.95,
                         zorder=4.5, label="Misclass. (6)" if ii == 0 else None)
        acc_c = float(ok_c.sum()) / max(float(m_c.sum()), 1.0) * 100.0
        ax_m.text(1.03, ii, f"{acc_c:.0f}%", va="center", ha="left", fontsize=4.4,
                  fontweight="bold", color="#1E4B75" if acc_c >= 80 else "#A83B2E")
    ax_m.set_ylim(len(true_cohs) - 0.5, -0.5)
    ax_m.set_yticks(np.arange(len(true_cohs)))
    ax_m.set_yticklabels([])
    ax_m.set_xlim(0.15, 1.18)
    ax_m.set_xticks([0.25, 0.50, 0.75, 1.00])
    ax_m.set_xlabel("Predicted class probability", fontsize=4.6)
    ax_m.set_title("Per-donor TOO confidence & recall", loc="left", pad=4)
    ax_m.legend(loc="center left", bbox_to_anchor=(0.01, 0.35), frameon=False,
                fontsize=4.1, handletextpad=0.15, labelspacing=0.22)

    place_aligned_panel_labels(fig, [
        (ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d"),
        (ax_e, "e"), (ax_f, "f"),
        (ax_g, "g"), (ax_h_dend, "h"), (ax_i, "i"),
        (ax_j0, "j"), (ax_k, "k"), (ax_l, "l"), (ax_m, "m"),
    ], x_pad=0.042, y_pad=0.008, row_tol=0.05)

    out = save_pub_fig(fig, Path(args.out_dir), "Fig6_Atlas_Resource_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
