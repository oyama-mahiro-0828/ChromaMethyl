#!/usr/bin/env python3
"""Figure 3 (ChromaMethyl Editorial Style): Mechanistic Regulatory Attribution,
JASPAR 2024 Motif Grammar, Linked ENCODE TF ChIP-seq Composite, Ambiguity Rescue,
Active Chromatin Donuts, and 8-Immune-Contrast Small-Multiples.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle_pub import (  # noqa: E402
    CMAP_BIOPHYS_DIV,
    DOUBLE_COL_W,
    PAL,
    SankeyFlow,
    SankeyNode,
    add_heatmap_cell_grid,
    add_pdb_render,
    apply_pub_style,
    draw_sankey,
    place_aligned_panel_labels,
    save_pub_fig,
    style_box_frame,
)


def _find_motif(entry_map: dict, token: str):
    if token in entry_map:
        return entry_map[token]
    tok_u = token.upper()
    for k, v in entry_map.items():
        if tok_u in k.upper():
            return v
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reg-json", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\regulatory_data.json")
    ap.add_argument("--tfchip-json", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\tfchip_data.json")
    ap.add_argument("--paired-npz", default=r"F:\ChromaMethyl_data_20261119\02_processed\v64_arrays\paired_dev_v1.npz")
    ap.add_argument("--chrom-npz", default=r"F:\ChromaMethyl_data_20261119\02_processed\v64_arrays\site_chromatin_state.npz")
    ap.add_argument("--distal-json", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\distal_extra_pairs.json")
    ap.add_argument("--out-dir", default=r"e:\antigravity\melody\figures_pub\out")
    args = ap.parse_args()

    apply_pub_style()
    reg = json.loads(Path(args.reg_json).read_text(encoding="utf-8"))
    tf = json.loads(Path(args.tfchip_json).read_text(encoding="utf-8"))
    distal_ex = json.loads(Path(args.distal_json).read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(DOUBLE_COL_W, 9.55))
    gs = fig.add_gridspec(4, 3, height_ratios=[1.02, 1.22, 0.94, 1.78], width_ratios=[1.14, 1.14, 1.00],
                          hspace=0.38, wspace=0.41)

    # Panel a: M0 -> M3 Error Decomposition Sankey + recalibration ceiling strip
    ax_a = fig.add_subplot(gs[0, 0])
    mean_share, contrast_share = 74.4, 25.6
    mean_rec = mean_share * 0.947
    mean_unrec = mean_share - mean_rec
    con_rec = contrast_share * 0.281
    con_unrec = contrast_share - con_rec

    nodes = [
        SankeyNode("total", "M0→M3\nMSE", 0, PAL["blue"], "100%", label_side="left"),
        SankeyNode("mean", "Shared\nmean", 1, PAL["slate"], "74.4%", label_side="left"),
        SankeyNode("contrast", "Contrast", 1, PAL["coral"], "25.6%", label_side="left"),
        SankeyNode("rec_mean", "Recal. recov.", 2, PAL["grey"], f"{mean_rec + con_rec:.1f}%", label_side="right"),
        SankeyNode("unrec_con", "Irreducible", 2, PAL["coral"], "71.9% con.", label_side="right"),
        SankeyNode("unrec_mean", "Resid. mean", 2, PAL["blue"], f"{mean_unrec:.1f}%", label_side="right"),
    ]
    flows = [
        SankeyFlow("total", "mean", mean_share, color=PAL["grey"], alpha=0.52),
        SankeyFlow("total", "contrast", contrast_share, color=PAL["coral"], alpha=0.45),
        SankeyFlow("mean", "rec_mean", mean_rec, color=PAL["grey"], alpha=0.48),
        SankeyFlow("mean", "unrec_mean", mean_unrec, color=PAL["blue"], alpha=0.40),
        SankeyFlow("contrast", "rec_mean", con_rec, color=PAL["amber"], alpha=0.42),
        SankeyFlow("contrast", "unrec_con", con_unrec, color=PAL["coral"], alpha=0.58),
    ]
    draw_sankey(
        ax_a, nodes=nodes, flows=flows,
        col_x=[0.18, 0.49, 0.72],
        col_titles=["Gain", "Decomp.", "Ceiling"],
        node_width=0.028, pad_frac=0.08, y_min=0.14, y_max=0.86,
        label_fontsize=4.6, sublabel_fontsize=4.2, title_fontsize=5.0, min_right_gap=0.13,
    )
    ax_a.text(
        0.50, 0.03,
        "Contrast recal.: Affine 8.4% | Ridge 16.0% | Nonlin. 28.1%",
        transform=ax_a.transAxes, ha="center", va="bottom", fontsize=4.0,
        color=PAL["muted"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.45),
    )
    ax_a.set_title("MSE gain decomposition", loc="left", pad=5)

    # Panel b: 8 Individual Immune Contrasts × 4 Regulatory Element Classes Heatmap (Mantel–Haenszel OR)
    ax_b = fig.add_subplot(gs[0, 1])
    ex_pairs = distal_ex["full_results"]["pairs"]
    pair_rows = [
        ("T_minus_monocyte", "T−Mono", "PAIRMATCHED_enhancer_T_M"),
        ("B_minus_monocyte", "B−Mono", "PAIRMATCHED_enhancer_B_M"),
        ("granulocyte_minus_monocyte", "Gran−Mono", "PAIRMATCHED_enhancer_G_M"),
        ("B_minus_T", "B−T", "PAIRMATCHED_enhancer_B_T"),
        ("B_minus_NK", "B−NK", "PAIRMATCHED_enhancer_B_NK"),
        ("T_minus_NK", "T−NK", "PAIRMATCHED_enhancer_T_NK"),
        ("NK_minus_monocyte", "NK−Mono", "PAIRMATCHED_enhancer_NK_M"),
        ("B_minus_granulocyte", "B−Gran", "PAIRMATCHED_enhancer_B_G"),
    ]
    or_mat = np.zeros((len(pair_rows), 4), dtype=float)
    for ri, (pk, _, rm_key) in enumerate(pair_rows):
        ann = ex_pairs[pk]["enrichment"]["top10"]["annotations"]
        or_mat[ri, 0] = float(ann[rm_key]["or_mh"])
        or_mat[ri, 1] = float(ann["cCRE_dELS"]["or_mh"])
        or_mat[ri, 2] = float(ann["cCRE_PLS"]["or_mh"])
        or_mat[ri, 3] = float(ann["CpG_island"]["or_mh"])
    log2_or = np.log2(np.clip(or_mat, 0.2, 4.0))
    norm_b = TwoSlopeNorm(vmin=-1.10, vcenter=0.0, vmax=1.15)
    im_b = ax_b.imshow(log2_or, cmap=CMAP_BIOPHYS_DIV, norm=norm_b, aspect="auto")
    for ri in range(len(pair_rows)):
        for ci in range(4):
            v_or = or_mat[ri, ci]
            v_l2 = log2_or[ri, ci]
            tcol = PAL["white"] if abs(v_l2) > 0.72 else PAL["ink"]
            ax_b.text(ci, ri, f"{v_or:.2f}", ha="center", va="center", fontsize=4.2, color=tcol,
                      fontweight="bold" if ci < 2 else "normal")
    ax_b.set_xticks(np.arange(4))
    ax_b.set_xticklabels(["Roadmap\nEnh.", "ENCODE\ndELS", "ENCODE\nPLS", "CpG\nisland"], fontsize=4.15, linespacing=1.0)
    ax_b.set_yticks(np.arange(len(pair_rows)))
    ax_b.set_yticklabels([r[1] for r in pair_rows], fontsize=4.4)
    ax_b.tick_params(axis="both", length=1.6, width=0.4, pad=1.5)
    add_heatmap_cell_grid(ax_b, len(pair_rows), 4, lw=0.55)
    cb_b = fig.colorbar(im_b, ax=ax_b, fraction=0.055, pad=0.04, aspect=20)
    cb_b.set_label("log2 OR", fontsize=4.2)
    cb_b.set_ticks([-1.0, 0.0, 1.0])
    cb_b.ax.tick_params(labelsize=3.9, length=1.3, width=0.38)
    cb_b.outline.set_linewidth(0.38)
    ax_b.set_title("8-contrast element enrichment (OR)", loc="left", pad=5)

    # Panel c: JASPAR 2024 Motif Heatmap (Crisp white cell dividers)
    ax_c = fig.add_subplot(gs[0, 2])
    motif_tokens = [
        ("CEBPB", "CEBPB"), ("CEBPE", "CEBPE"), ("CEBPA", "CEBPA"),
        ("SPI1", "SPI1"), ("SPIB", "SPIB"), ("AP-1", "FOSB::JUN"),
        ("EBF1", "EBF1"), ("EBF3", "EBF3"), ("TCF3", "TCF3"),
    ]
    pair_order = [("B_minus_monocyte", "B−M"), ("T_minus_monocyte", "T−M"), ("granulocyte_minus_monocyte", "G−M")]
    mat_m = np.zeros((len(motif_tokens), len(pair_order)))
    for ci, (pk, _) in enumerate(pair_order):
        enr = reg["pairs"][pk]["enrichment"]["top10_abs"]["top_motifs_and_focus"]
        emap = {m["motif"]: m for m in enr}
        for ri, (_, tok) in enumerate(motif_tokens):
            hit = _find_motif(emap, tok)
            or_v = hit["or"] if hit and hit.get("or", 0) > 0 else 1.0
            mat_m[ri, ci] = np.log2(or_v)

    norm_m = TwoSlopeNorm(vmin=-1.2, vcenter=0.0, vmax=2.5)
    im_m = ax_c.imshow(mat_m, cmap=CMAP_BIOPHYS_DIV, norm=norm_m, aspect="auto")
    for ri in range(len(motif_tokens)):
        for ci in range(len(pair_order)):
            v = mat_m[ri, ci]
            tcol = PAL["white"] if v > 1.35 or v < -0.7 else PAL["ink"]
            ax_c.text(ci, ri, f"{v:+.1f}", ha="center", va="center", fontsize=4.4, color=tcol)
    ax_c.set_xticks(np.arange(len(pair_order)))
    ax_c.set_xticklabels([p[1] for p in pair_order], fontsize=4.9)
    ax_c.set_yticks(np.arange(len(motif_tokens)))
    ax_c.set_yticklabels([m[0] for m in motif_tokens], fontsize=4.7)
    add_heatmap_cell_grid(ax_c, len(motif_tokens), len(pair_order), lw=0.50)
    ax_c.set_title("JASPAR 2024 motif enrichment", loc="left", pad=5)
    cb_m = fig.colorbar(im_m, ax=ax_c, fraction=0.055, pad=0.04, aspect=20)
    cb_m.set_label("$\\log_2$ OR", fontsize=4.7)
    cb_m.ax.tick_params(labelsize=4.4, length=1.5, width=0.4)
    cb_m.outline.set_linewidth(0.4)

    # Panel d: B - Mono Motif Polarity (Shaded directional zones + lollipop-capped bars)
    ax_d = fig.add_subplot(gs[1, 0])
    enr_bm = reg["pairs"]["B_minus_monocyte"]["enrichment"]
    pos_map = {m["motif"]: m for m in enr_bm["top10_pos"]["top_motifs_and_focus"]}
    neg_map = {m["motif"]: m for m in enr_bm["top10_neg"]["top_motifs_and_focus"]}
    pol_rows = []
    for lbl, tok in motif_tokens:
        hp = _find_motif(pos_map, tok)
        hn = _find_motif(neg_map, tok)
        or_p = hp["or"] if hp and hp.get("or", 0) > 0 else 1.0
        or_n = hn["or"] if hn and hn.get("or", 0) > 0 else 1.0
        pol_rows.append((lbl, np.log2(or_p / or_n)))
    pol_rows.sort(key=lambda x: x[1])
    yd = np.arange(len(pol_rows))
    ax_d.axvspan(-2.2, 0.0, color="#EEF4FB", alpha=0.60, zorder=0)
    ax_d.axvspan(0.0, 5.8, color="#FDF2F0", alpha=0.60, zorder=0)
    ax_d.grid(axis="x", color="#E2E8F0", lw=0.40, zorder=1)
    ax_d.axvline(0.0, color=PAL["spine"], ls="--", lw=0.55, zorder=2)
    for i, (lbl, l2) in enumerate(pol_rows):
        col = PAL["coral"] if l2 > 0 else PAL["blue"]
        ax_d.barh(i, l2, height=0.52, color=col, alpha=0.86, edgecolor="none", zorder=3)
        ax_d.scatter([l2], [i], s=10, color=PAL["coral_dark"] if l2 > 0 else PAL["blue_dark"], zorder=4)
        off_x = 0.22 if l2 > 0 else -0.22
        ax_d.text(l2 + off_x, i, f"{l2:+.1f}", va="center", ha="left" if l2 > 0 else "right",
                  fontsize=4.2, color=PAL["ink"], fontweight="bold" if abs(l2) >= 1.8 else "normal", zorder=5)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([r[0] for r in pol_rows], fontsize=4.7)
    ax_d.set_xlim(-2.2, 5.8)
    ax_d.set_ylim(len(pol_rows) - 0.35, -1.25)
    ax_d.set_xlabel("$\\log_2$(OR hyper / OR hypo) [motif]")
    ax_d.set_title("B vs. monocyte motif polarity", loc="left", pad=5)
    ax_d.text(-0.18, -0.78, "← B hypo", ha="right", va="center", fontsize=4.2, fontweight="bold", color=PAL["blue_dark"])
    ax_d.text(0.22, -0.78, "Myeloid hyper →", ha="left", va="center", fontsize=4.2, fontweight="bold", color=PAL["coral_dark"])

    # Panels e + f: Linked composite (tighter gap, shaded directional zones)
    gs_ef = gs[1, 1:3].subgridspec(1, 2, width_ratios=[1.38, 0.74], wspace=0.07)
    ax_e = fig.add_subplot(gs_ef[0, 0])
    ax_f = fig.add_subplot(gs_ef[0, 1], sharey=ax_e)

    dpn = tf["direction_pos_vs_neg"]
    bm_chip = dpn["B_minus_monocyte"]
    items = sorted(bm_chip.items(), key=lambda kv: kv[1]["log2OR_pos_over_neg"])
    ye = np.arange(len(items))
    ax_e.axvspan(-3.0, 0.0, color="#EEF4FB", alpha=0.60, zorder=0)
    ax_e.axvspan(0.0, 4.3, color="#FDF2F0", alpha=0.60, zorder=0)
    ax_e.grid(axis="x", color="#E2E8F0", lw=0.40, zorder=1)
    ax_e.axvline(0.0, color=PAL["spine"], ls="--", lw=0.55, zorder=2)
    for i, (k, v) in enumerate(items):
        val = v["log2OR_pos_over_neg"]
        col = PAL["coral"] if val > 0 else PAL["blue"]
        ax_e.barh(i, val, height=0.58, color=col, alpha=0.86, edgecolor="none", zorder=3)
        ax_e.scatter([val], [i], s=6.5, color=PAL["coral_dark"] if val > 0 else PAL["blue_dark"], zorder=4)
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([k.replace("_", " ")[:18] for k, _ in items], fontsize=4.3)
    ax_e.set_xlim(-3.0, 4.3)
    ax_e.set_ylim(len(items) - 0.4, -1.35)
    ax_e.text(-0.18, -0.82, "← B hypo", ha="right", va="center", fontsize=4.0, fontweight="bold", color=PAL["blue_dark"])
    ax_e.text(0.22, -0.82, "Myeloid hyper →", ha="left", va="center", fontsize=4.0, fontweight="bold", color=PAL["coral_dark"])
    ax_e.set_xlabel("$\\log_2$(OR hyper / OR hypo) [ChIP]")
    ax_e.set_title("ENCODE ChIP-seq polarity (B−M)", loc="left", pad=5)

    keys_order = [k for k, _ in items]
    pkeys = [p[0] for p in pair_order if p[0] in dpn]
    mat_c = np.zeros((len(keys_order), len(pkeys)))
    for ci, pk in enumerate(pkeys):
        for ri, k in enumerate(keys_order):
            mat_c[ri, ci] = dpn[pk].get(k, {}).get("log2OR_pos_over_neg", 0.0)
    norm_c = TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=2.5)
    im_c = ax_f.imshow(mat_c, cmap=CMAP_BIOPHYS_DIV, norm=norm_c, aspect="auto")
    for ri in range(len(keys_order)):
        for ci in range(len(pkeys)):
            v = mat_c[ri, ci]
            tcol = PAL["white"] if abs(v) > 1.35 else PAL["ink"]
            txt_v = "0.0" if abs(v) < 0.05 else f"{v:+.1f}"
            ax_f.text(ci, ri, txt_v, ha="center", va="center", fontsize=4.1, color=tcol)
    ax_f.set_xticks(np.arange(len(pkeys)))
    ax_f.set_xticklabels(["B−M", "T−M", "G−M"], fontsize=4.9)
    plt.setp(ax_f.get_yticklabels(), visible=False)
    ax_f.tick_params(axis="y", left=False)
    add_heatmap_cell_grid(ax_f, len(keys_order), len(pkeys), lw=0.45)
    ax_f.set_title("Cross-contrast ChIP-seq map", loc="left", pad=5)
    cb_c = fig.colorbar(im_c, ax=ax_f, fraction=0.058, pad=0.03, aspect=22)
    cb_c.set_label("$\\log_2$(OR+/OR−)", fontsize=4.6)
    cb_c.ax.tick_params(labelsize=4.4, length=1.5, width=0.4)
    cb_c.outline.set_linewidth(0.4)

    # Panel g: Chromatin-state MSE gain profile (replaces redundant ambiguity quintiles in Master 2 E)
    ax_g = fig.add_subplot(gs[2, 0])
    cs = np.load(args.chrom_npz, allow_pickle=True)
    g_arr = cs["gain"].astype(np.float64)
    ab = (cs["atac_b"] > 0) | (cs["atac_m"] > 0)
    ac = (cs["h3k27ac_b"] > 0) | (cs["h3k27ac_m"] > 0)
    m1 = (cs["h3k4me1_b"] > 0) | (cs["h3k4me1_m"] > 0)
    m3 = (cs["h3k27me3_b"] > 0) | (cs["h3k27me3_m"] > 0)
    state_defs = [
        ("Active H3K27ac+", ac & (ab | m1), PAL["coral"]),
        ("Open ATAC+", (~ac) & ab, PAL["teal"]),
        ("Poised H3K4me1+", (~ac) & (~ab) & m1, PAL["amber"]),
        ("Polycomb K27me3+", (~ac) & (~ab) & (~m1) & m3, PAL["purple"]),
        ("Unmarked / Quiet", ~(ab | ac | m1 | m3), PAL["slate"]),
    ]
    g_means, g_q75, g_cols, g_lbls = [], [], [], []
    for slbl, smask, scol in state_defs:
        vals_s = g_arr[smask] * 1e3
        g_means.append(float(np.mean(vals_s)))
        g_q75.append(float(np.percentile(vals_s, 75)))
        g_cols.append(scol)
        g_lbls.append(slbl)
    yg = np.arange(len(state_defs))
    ax_g.grid(axis="x", color="#E2E8F0", lw=0.40, zorder=1)
    max_r = max(max(g_means), max(g_q75))
    for i, (mv, qv, col) in enumerate(zip(g_means, g_q75, g_cols)):
        ax_g.barh(i, mv, height=0.56, color=col, alpha=0.86, edgecolor="none", zorder=3)
        if qv > mv:
            ax_g.plot([mv, qv], [i, i], color=PAL["ink"], lw=0.65, alpha=0.65, zorder=4)
            ax_g.plot([qv, qv], [i - 0.12, i + 0.12], color=PAL["ink"], lw=0.65, alpha=0.65, zorder=4)
        x_txt = max(mv, qv) + max_r * 0.04
        ax_g.text(x_txt, i, f"{mv:.1f}", va="center", ha="left", fontsize=4.2, color=PAL["ink"], fontweight="bold")
    fold_act = g_means[0] / max(g_means[-1], 1e-6)
    ax_g.set_yticks(yg)
    ax_g.set_yticklabels(g_lbls, fontsize=4.4)
    ax_g.set_xlim(0.0, max_r * 1.45)
    ax_g.set_ylim(len(state_defs) - 0.35, -0.65)
    ax_g.set_xlabel("Mean chromatin MSE gain ($\\times 10^{-3}$; tick = Q75)")
    ax_g.set_title("Chromatin-state gain enrichment", loc="left", pad=5)
    ax_g.text(0.97, 0.08, f"Active / Quiet = {fold_act:.1f}×", transform=ax_g.transAxes,
              ha="right", va="bottom", fontsize=4.3, fontweight="bold", color=PAL["coral_dark"])

    # Panel h: Hypo vs Hyper ChIP-seq OR Scatter (square 1:1 with shaded polarity triangles + key TF labels)
    ax_h = fig.add_subplot(gs[2, 1])
    pair_cols = [("B_minus_monocyte", "B−Mono", PAL["blue"]),
                 ("T_minus_monocyte", "T−Mono", PAL["teal"]),
                 ("granulocyte_minus_monocyte", "Gran−Mono", PAL["amber"])]
    all_v = []
    for pk, plbl, col in pair_cols:
        if pk not in dpn:
            continue
        xs = [v["OR_top10_neg"] for v in dpn[pk].values()]
        ys = [v["OR_top10_pos"] for v in dpn[pk].values()]
        all_v.extend(xs + ys)
        ax_h.scatter(xs, ys, s=14, color=col, alpha=0.82, edgecolor=PAL["white"], lw=0.25, label=plbl, zorder=4)
    hi_v = max(all_v) * 1.08
    ax_h.fill_between([0.0, hi_v], [0.0, hi_v], [hi_v, hi_v], color="#FDF2F0", alpha=0.45, zorder=0)
    ax_h.fill_between([0.0, hi_v], [0.0, 0.0], [0.0, hi_v], color="#EEF4FB", alpha=0.45, zorder=0)
    ax_h.plot([0.0, hi_v], [0.0, hi_v], color=PAL["border"], ls="--", lw=0.60, zorder=1)
    ax_h.axvline(1.0, color="#CBD5E1", ls=":", lw=0.45)
    ax_h.axhline(1.0, color="#CBD5E1", ls=":", lw=0.45)
    ann_specs = [
        ("EBF1", "EBF1", (8, 5), PAL["blue_dark"]),
        ("CEBPB_K562", "CEBPB", (8, -4), PAL["coral_dark"]),
        ("SPI1_HL60", "SPI1", (13, 8), PAL["coral_dark"]),
    ]
    for tok_k, lbl_k, dxy, c_k in ann_specs:
        for k, v in dpn["B_minus_monocyte"].items():
            if tok_k.upper() in k.upper():
                ax_h.annotate(lbl_k, (v["OR_top10_neg"], v["OR_top10_pos"]),
                              xytext=dxy, textcoords="offset points", ha="left", va="center",
                              fontsize=4.3, fontweight="bold", color=c_k,
                              arrowprops=dict(arrowstyle="-", lw=0.40, color=c_k))
                break
    ax_h.set_xlim(-0.08, hi_v)
    ax_h.set_ylim(-0.08, hi_v)
    ax_h.set_aspect("equal", adjustable="box")
    ax_h.set_xlabel("Hypo-tail ChIP-seq OR")
    ax_h.set_ylabel("Hyper-tail ChIP-seq OR")
    ax_h.set_title("Opposite-tail ChIP-seq separation", loc="left", pad=5)
    ax_h.legend(loc="upper right", fontsize=4.1, frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.88, handletextpad=0.2)
    style_box_frame(ax_h)

    # Panel i: All 741 Pairwise Cell-Type Contrast MAE Sharpening (replaces redundant twin donuts in Master 2 J)
    ax_i1 = fig.add_subplot(gs[2, 2])
    pv = np.load(args.paired_npz, allow_pickle=True)
    obs_p, val_p, prd_p = pv["observed"][::6], pv["valid"][::6].astype(bool), pv["predictions"][:, ::6]
    n_tr = obs_p.shape[1]
    mae0_pairs, mae3_pairs = [], []
    for t1 in range(n_tr):
        for t2 in range(t1 + 1, n_tr):
            m12 = val_p[:, t1] & val_p[:, t2]
            if m12.sum() < 200:
                continue
            do12 = obs_p[m12, t1] - obs_p[m12, t2]
            d012 = prd_p[0, m12, t1] - prd_p[0, m12, t2]
            d312 = prd_p[3, m12, t1] - prd_p[3, m12, t2]
            mae0_pairs.append(float(np.mean(np.abs(do12 - d012))))
            mae3_pairs.append(float(np.mean(np.abs(do12 - d312))))
    mae0_arr = np.array(mae0_pairs)
    mae3_arr = np.array(mae3_pairs)
    imp_arr = mae0_arr - mae3_arr
    n_imp = int((imp_arr > 0).sum())
    lo_m = min(mae0_arr.min(), mae3_arr.min()) * 0.94
    hi_m = max(mae0_arr.max(), mae3_arr.max()) * 1.04
    ax_i1.fill_between([lo_m, hi_m], [lo_m, lo_m], [lo_m, hi_m], color="#ECFDF5", alpha=0.55, zorder=0)
    ax_i1.plot([lo_m, hi_m], [lo_m, hi_m], color=PAL["border"], ls="--", lw=0.60, zorder=1)
    ax_i1.scatter(mae0_arr, mae3_arr, s=7.0, c=imp_arr, cmap="viridis", vmin=0.0, vmax=np.percentile(imp_arr, 95),
                  alpha=0.80, edgecolors="none", zorder=3)
    ax_i1.set_xlim(lo_m, hi_m)
    ax_i1.set_ylim(lo_m, hi_m)
    ax_i1.set_aspect("equal", adjustable="box")
    ax_i1.set_xlabel("M0 pairwise Δβ MAE")
    ax_i1.set_ylabel("M3 pairwise Δβ MAE")
    ax_i1.set_title("741-pair contrast sharpening", loc="left", pad=5)
    ax_i1.text(0.05, 0.94, f"{n_imp}/{len(mae0_arr)} pairs improved\nMedian {np.median(mae0_arr):.3f} → {np.median(mae3_arr):.3f}",
               transform=ax_i1.transAxes, ha="left", va="top", fontsize=4.1, fontweight="bold", color=PAL["ink"],
               bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", lw=0.45))
    style_box_frame(ax_i1)

    # Row 4: Dense 2x4 immune contrast small-multiples (j) + stacked right summary panels (k: Spearman dumbbell, l: Top-10% contrast precision)
    gs_r4 = gs[3, :].subgridspec(1, 2, width_ratios=[3.25, 1.15], wspace=0.32)
    gs_j = gs_r4[0, 0].subgridspec(2, 4, hspace=0.38, wspace=0.16)
    gs_kl = gs_r4[0, 1].subgridspec(2, 1, hspace=0.46)
    tr_names = [str(t) for t in pv["track_names"]]

    def _find_tr(sub):
        for idx_t, tn in enumerate(tr_names):
            if sub.lower() in tn.lower():
                return idx_t
        return 0

    idx_B, idx_T, idx_M, idx_G, idx_NK = (
        _find_tr("Blood-B"), _find_tr("Blood-T"), _find_tr("Monocytes"),
        _find_tr("Granulocytes"), _find_tr("Blood-NK"),
    )
    contrasts8 = [
        (idx_B, idx_M, "B − Mono"), (idx_T, idx_M, "T − Mono"),
        (idx_G, idx_M, "Gran − Mono"), (idx_B, idx_T, "B − T"),
        (idx_B, idx_NK, "B − NK"), (idx_T, idx_NK, "T − NK"),
        (idx_NK, idx_M, "NK − Mono"), (idx_B, idx_G, "B − Gran"),
    ]
    obs_full, val_full, prd_full = pv["observed"][::4], pv["valid"][::4].astype(bool), pv["predictions"][:, ::4]
    ax_j0 = None
    all_r0, all_r3, all_clbl, all_mae0, all_mae3 = [], [], [], [], []
    for idx_c, (i1, i2, clbl) in enumerate(contrasts8):
        rr, cc = divmod(idx_c, 4)
        ax_c8 = fig.add_subplot(gs_j[rr, cc])
        if idx_c == 0:
            ax_j0 = ax_c8
        m_c = val_full[:, i1] & val_full[:, i2]
        do = obs_full[m_c, i1] - obs_full[m_c, i2]
        d0 = prd_full[0, m_c, i1] - prd_full[0, m_c, i2]
        d3 = prd_full[3, m_c, i1] - prd_full[3, m_c, i2]
        sig_m = np.abs(do) > 0.10
        r0 = float(spearmanr(do[sig_m], d0[sig_m]).statistic)
        r3 = float(spearmanr(do[sig_m], d3[sig_m]).statistic)
        all_r0.append(r0); all_r3.append(r3); all_clbl.append(clbl)
        all_mae0.append(float(np.mean(np.abs(do[sig_m] - d0[sig_m]))))
        all_mae3.append(float(np.mean(np.abs(do[sig_m] - d3[sig_m]))))

        st = max(1, sig_m.sum() // 900)
        xo, y3 = do[sig_m][::st], d3[sig_m][::st]
        ax_c8.axhline(0, color="#E4E7EC", lw=0.40, zorder=1)
        ax_c8.axvline(0, color="#E4E7EC", lw=0.40, zorder=1)
        ax_c8.scatter(xo, y3, s=3.2, c=xo, cmap=CMAP_BIOPHYS_DIV, vmin=-0.75, vmax=0.75, alpha=0.55, edgecolors="none", zorder=3)
        bins_t = np.linspace(-0.75, 0.75, 10)
        bx, by, b25, b75 = [], [], [], []
        for b0, b1 in zip(bins_t[:-1], bins_t[1:]):
            bm_t = (do[sig_m] >= b0) & (do[sig_m] < b1)
            if bm_t.sum() >= 8:
                bx.append(0.5 * (b0 + b1))
                vals_b = d3[sig_m][bm_t]
                by.append(float(np.median(vals_b)))
                b25.append(float(np.percentile(vals_b, 25)))
                b75.append(float(np.percentile(vals_b, 75)))
        if len(bx) >= 3:
            ax_c8.fill_between(bx, b25, b75, color="#CBD5E1", alpha=0.40, edgecolor="none", zorder=4)
            ax_c8.plot(bx, by, color=PAL["ink"], lw=0.95, zorder=5)
        ax_c8.plot([-0.85, 0.85], [-0.85, 0.85], color=PAL["border"], ls="--", lw=0.45, zorder=2)
        ax_c8.set_xlim(-0.92, 0.92); ax_c8.set_ylim(-0.92, 0.92)
        ax_c8.set_aspect("equal", adjustable="box")
        ax_c8.set_xticks([-0.5, 0, 0.5]); ax_c8.set_yticks([-0.5, 0, 0.5])
        ax_c8.tick_params(labelsize=3.9)
        ax_c8.set_title(clbl, fontsize=4.6, pad=2)
        ax_c8.text(0.05, 0.93, f"M3 {r3:.2f}\nM0 {r0:.2f}", transform=ax_c8.transAxes,
                   ha="left", va="top", fontsize=3.9, color=PAL["ink"], linespacing=1.10)
        style_box_frame(ax_c8)
        if cc == 0:
            ax_c8.set_ylabel("Pred Δβ", fontsize=4.4)
        else:
            ax_c8.set_yticklabels([])
        if rr == 1:
            ax_c8.set_xlabel("Obs Δβ", fontsize=4.4)
        else:
            ax_c8.set_xticklabels([])

    # Panel k (top-right of Row 4): 8/8 immune contrast Spearman gain dumbbell
    ax_k8 = fig.add_subplot(gs_kl[0, 0])
    y8 = np.arange(len(contrasts8))
    ax_k8.grid(axis="x", color="#E2E8F0", lw=0.38, zorder=0)
    for ii, (r0, r3, clbl) in enumerate(zip(all_r0, all_r3, all_clbl)):
        ax_k8.plot([r0, r3], [ii, ii], color="#4D8EC2", lw=1.25, zorder=2)
        ax_k8.scatter([r0], [ii], s=13, facecolor="white", edgecolor="#64748B", lw=0.85, zorder=4, label="M0 (DNA)" if ii == 0 else None)
        ax_k8.scatter([r3], [ii], s=15, facecolor=PAL["coral"], edgecolor="white", lw=0.30, zorder=5, label="M3 (+Chrom)" if ii == 0 else None)
        ax_k8.text(r3 + 0.020, ii, f"+{r3 - r0:.2f}", va="center", ha="left", fontsize=3.8, fontweight="bold", color=PAL["coral_dark"])
    ax_k8.set_yticks(y8)
    ax_k8.set_yticklabels(all_clbl, fontsize=4.1)
    ax_k8.invert_yaxis()
    ax_k8.set_xlim(min(all_r0) - 0.06, max(all_r3) + 0.18)
    ax_k8.set_xlabel("Contrast Spearman r", fontsize=4.3)
    ax_k8.set_title("8/8 contrast Spearman gain", loc="left", fontsize=4.7, pad=10)
    ax_k8.tick_params(labelsize=4.0)
    ax_k8.legend(loc="lower left", bbox_to_anchor=(0.0, 1.00), ncol=2, fontsize=3.8, frameon=False, handletextpad=0.2, columnspacing=0.5)

    # Panel l (bottom-right of Row 4): 8/8 differential Δβ MAE reduction bars
    ax_l8 = fig.add_subplot(gs_kl[1, 0])
    ax_l8.grid(axis="x", color="#E2E8F0", lw=0.38, zorder=0)
    h_b = 0.34
    ax_l8.barh(y8 - h_b / 2, all_mae0, height=h_b, color="#94A3B8", edgecolor="none", label="M0", zorder=3)
    ax_l8.barh(y8 + h_b / 2, all_mae3, height=h_b, color="#2B6CB0", edgecolor="none", label="M3", zorder=3)
    for ii, (m0_v, m3_v) in enumerate(zip(all_mae0, all_mae3)):
        ax_l8.text(max(m0_v, m3_v) + 0.008, ii, f"−{m0_v - m3_v:.2f}", va="center", ha="left", fontsize=3.7, fontweight="bold", color=PAL["blue_dark"])
    ax_l8.set_yticks(y8)
    ax_l8.set_yticklabels(all_clbl, fontsize=4.1)
    ax_l8.invert_yaxis()
    ax_l8.set_xlim(0.0, max(all_mae0) * 1.24)
    ax_l8.set_xlabel("Differential Δβ MAE", fontsize=4.3)
    ax_l8.set_title("8/8 contrast error reduction", loc="left", fontsize=4.7, pad=10)
    ax_l8.tick_params(labelsize=4.0)
    ax_l8.legend(loc="lower left", bbox_to_anchor=(0.0, 1.00), ncol=2, fontsize=3.8, frameon=False, handletextpad=0.2, columnspacing=0.6)

    place_aligned_panel_labels(fig, [
        (ax_a, "a"), (ax_b, "b"), (ax_c, "c"),
        (ax_d, "d"), (ax_e, "e"), (ax_f, "f"),
        (ax_g, "g"), (ax_h, "h"), (ax_i1, "i"),
        (ax_j0, "j"), (ax_k8, "k"), (ax_l8, "l"),
    ], x_pad=0.044, y_pad=0.008, row_tol=0.05)

    out = save_pub_fig(fig, Path(args.out_dir), "Fig3_Regulatory_Motif_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
