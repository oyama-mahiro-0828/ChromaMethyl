"""Main Figure 5 (ExtFig10_Motif_Grammar_NC) — Redesigned Nature-Grade In Silico TF Motif
Insertion Grammar & 39-Cell-Type Regulatory Atlas (Panels A–E, 100% Real Frozen M3 Weights):

  A: Sleek ChromaMethyl-style in silico motif-insertion perturbation schematic
  B: Functional-class-colored Motif strength vs. Motif specificity scatter (72 TFs)
  C: Chromatin-state modulation raincloud/violin + 72-motif jitter distributions (M3)
  D: High-contrast 6-lineage spatial distance profiles (-600..+600 bp, ±50 bp core shaded)
  E: Dual-clustered 39 cell types x 72 TF motifs pure-vector heatmap with 5-lineage sidebar
     and balanced TwoSlopeNorm (-0.30 / 0 / +0.10) eliminating low-level positive saturation
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle_pub import PAL, apply_pub_style, save_pub_fig  # noqa: E402

# High-contrast, colorblind-safe 6-lineage palette for Panel D
CELL6_SPEC = [
    ("Liver-Hepatocytes",   "Liver-Hepatocytes",   "#1B7A58"),  # emerald forest
    ("Pancreas-Beta",       "Pancreas-Beta",       "#C8323F"),  # deep crimson
    ("Blood-Monocytes",     "Blood-Monocytes",     "#1D5FA7"),  # royal steel-blue
    ("Blood-T",             "Blood-T",             "#6B4C9A"),  # plum indigo
    ("Kidney-Tubular",      "Kidney-Tubular",      "#D0891D"),  # rich amber-ochre
    ("Heart-Cardiomyocyte", "Heart-Cardiomyocyte", "#7A6A66"),  # warm taupe-slate
]

# Panel B functional TF category colors
CAT_ENDODERM = "#1B7A58"  # Hepato-pancreatic pioneers
CAT_IMMUNE   = "#1D5FA7"  # Myeloid / hematopoietic regulators
CAT_UNIV     = "#C8323F"  # Universal insulator / stress / hypermethylating
CAT_OTHER    = "#AEB6C2"  # Background 72-TF cloud

ENDODERM_SET = {"HNF1A", "HNF1B", "HNF4A", "HNF4G", "FOXA1", "FOXA2", "FOXK1", "GATA3", "GATA4", "MECOM", "PDX1", "ONECUT1", "CDX2"}
IMMUNE_SET   = {"SPI1", "SPIB", "IRF8", "IRF1", "IRF2", "CEBPB", "CEBPA", "ETS1", "ELF1", "AP-1/JUN", "BATF", "FOS", "EBF1", "RUNX1"}
UNIV_SET     = {"CTCF", "TP53", "YY1", "YY2", "REST/NRSF", "CUX1", "E2F1"}

# Panel E 5-lineage biological annotation strip colors
LINEAGE_PAL = {
    "Blood / Immune":       "#1D5FA7",
    "Hepato-Pancreatic/GI": "#1B7A58",
    "Epithelial":           "#5BA0A8",
    "Mesenchymal / Muscle": "#D0891D",
    "Endothelial / Neural": "#7E57A0",
}

# Refined balanced diverging blue -> white -> warm terracotta colormap for Panel E
HEAT_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "chromamethyl_grammar_bwr",
    ["#0C4A82", "#2873B0", "#76AED8", "#DCEAF5", "#FFFFFF", "#F8DFD9", "#DD8777", "#B5362D"],
)


def _lineage_of(track_name: str) -> str:
    t = track_name.lower()
    if any(k in t for k in ("blood", "marrow", "erythr")):
        return "Blood / Immune"
    if any(k in t for k in ("liver", "pancreas", "gallbladder", "gastric", "colon-right", "small-int")):
        return "Hepato-Pancreatic/GI"
    if any(k in t for k in ("endothel", "neuron", "oligodendro")):
        return "Endothelial / Neural"
    if any(k in t for k in ("fibroblast", "muscle", "cardiomyocyte", "adipocyte", "osteoblast")):
        return "Mesenchymal / Muscle"
    return "Epithelial"


def _despine_axes(ax: plt.Axes, lw: float = 0.62) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#3C424A")
    ax.spines["bottom"].set_color("#3C424A")
    ax.spines["left"].set_linewidth(lw)
    ax.spines["bottom"].set_linewidth(lw)
    ax.tick_params(axis="both", labelsize=6.0, length=2.4, width=0.55, colors="#1F2429", pad=2.0)


def _draw_panel_a_schematic(ax: plt.Axes) -> None:
    """Sleek ChromaMethyl-grade vector workflow schematic (replacing clunky rounded PowerPoint pills)."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Borderless subtle neutral zone framing the protocol
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.02, 0.03), 0.96, 0.94, boxstyle="round,pad=0.0,rounding_size=0.035",
        facecolor="#F6F7F9", edgecolor="none", zorder=0,
    ))

    # Step 1: 72 Canonical JASPAR / Vierstra TF Motifs capsule
    ax.text(0.50, 0.915, "72 JASPAR / Vierstra TF Motifs", fontsize=6.2, fontweight="bold",
            color="#1E2329", ha="center", va="center", zorder=3)
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.08, 0.745), 0.84, 0.125, boxstyle="round,pad=0.0,rounding_size=0.025",
        facecolor="#FFFFFF", edgecolor="#48505A", lw=0.60, ls="--", zorder=2,
    ))
    mot_samples = [
        ("HNF1A", "GGTTAATNATTAAC", "#1B7A58"),
        ("SPI1",  "AAAAGAGGAAGTGG", "#1D5FA7"),
        ("CTCF",  "CCACCAGGGGGCGC", "#C8323F"),
    ]
    base_col = {"A": "#2E8B57", "C": "#2A5CA8", "G": "#D68A1C", "T": "#C8323F", "N": "#7A828C"}
    for ri, (mlbl, mseq, mcol) in enumerate(mot_samples):
        yy = 0.842 - ri * 0.036
        ax.text(0.115, yy, mlbl, fontsize=5.1, fontweight="bold", color=mcol, ha="left", va="center", zorder=3)
        xx = 0.345
        for ch in mseq:
            ax.text(xx, yy, ch, fontsize=4.8, fontweight="bold", color=base_col[ch],
                    ha="center", va="center", family="monospace", zorder=3)
            xx += 0.039

    # Orthogonal arrow into Step 2 (10-kb DNA + Chromatin insertion)
    ax.annotate("", xy=(0.50, 0.678), xytext=(0.50, 0.745),
                arrowprops=dict(arrowstyle="-|>", color="#2C3238", lw=0.72, mutation_scale=6))
    ax.text(0.525, 0.712, r"Insert motif $i$ at pos. $j$", fontsize=5.2, color="#3C424A",
            ha="left", va="center", zorder=3)

    # Step 2: Original vs Variant 10-kb genomic window bars
    def _window_strip(y0: float, lbl: str, has_motif: bool) -> None:
        h_b = 0.056
        ax.text(0.08, y0 + h_b + 0.015, lbl, fontsize=5.3, fontweight="bold",
                color="#1E2329", ha="left", va="bottom", zorder=3)
        # Flanking 10-kb DNA + 4-mark chromatin
        ax.add_patch(mpatches.Rectangle((0.08, y0), 0.84, h_b, facecolor="#E8ECF2",
                                        edgecolor="#5A626B", lw=0.55, zorder=2))
        # Central ±50 bp focal evaluation block
        ax.add_patch(mpatches.Rectangle((0.40, y0), 0.20, h_b, facecolor="#B9D5EC",
                                        edgecolor="#2E6599", lw=0.60, zorder=3))
        if has_motif:
            ax.add_patch(mpatches.Rectangle((0.47, y0 + 0.006), 0.06, h_b - 0.012,
                                            facecolor="#D95D52", edgecolor="#8F2820", lw=0.50, zorder=4))
            ax.text(0.50, y0 + h_b / 2.0, "i", fontsize=5.1, fontweight="bold",
                    color="#FFFFFF", ha="center", va="center", zorder=5)
        else:
            ax.text(0.50, y0 + h_b / 2.0, "±150 bp", fontsize=4.5, color="#1D4B75",
                    ha="center", va="center", zorder=4)

    _window_strip(0.580, "Original 10-kb window (DNA / 5-state)", False)
    _window_strip(0.452, "Variant window (motif inserted)", True)

    # Arrows into Step 3: Frozen ChromaMethyl (M0 / M3) module
    ax.annotate("", xy=(0.50, 0.378), xytext=(0.50, 0.448),
                arrowprops=dict(arrowstyle="-|>", color="#2C3238", lw=0.72, mutation_scale=6))
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.14, 0.265), 0.72, 0.110, boxstyle="round,pad=0.0,rounding_size=0.025",
        facecolor="#D4E3F0", edgecolor="#2C3238", lw=0.70, zorder=3,
    ))
    ax.text(0.50, 0.335, "Frozen ChromaMethyl (M0 / M3)", fontsize=5.55, fontweight="bold",
            color="#1E2329", ha="center", va="center", zorder=4)
    ax.text(0.50, 0.292, "14 chr8/9/10 loci · M0 (B,D,E) · M3 states (C)", fontsize=4.35,
            color="#46505A", ha="center", va="center", zorder=4)

    # Arrow into Step 4: Clean effect formula card
    ax.annotate("", xy=(0.50, 0.198), xytext=(0.50, 0.265),
                arrowprops=dict(arrowstyle="-|>", color="#2C3238", lw=0.72, mutation_scale=6))
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.10, 0.068), 0.80, 0.125, boxstyle="round,pad=0.0,rounding_size=0.025",
        facecolor="#FCF7E8", edgecolor="#5A626B", lw=0.60, zorder=3,
    ))
    ax.text(0.50, 0.150, r"$\Delta\beta(i, j) = \hat{\beta}_{\mathrm{variant}} - \hat{\beta}_{\mathrm{original}}$",
            fontsize=6.2, fontweight="bold", color="#1E2329", ha="center", va="center", zorder=4)
    ax.text(0.50, 0.098, "39 cell types × 53 spatial bins (±650 bp)", fontsize=4.8,
            color="#505862", ha="center", va="center", zorder=4)


def main() -> None:
    apply_pub_style()
    d = np.load(r"e:\antigravity\melody\out\motif_insertion_39x72.npz", allow_pickle=True)
    mnames = [str(x) for x in d["motif_names"]]
    tracks = [str(x) for x in d["tracks_clean"]]
    sc = d["spatial_curves"].astype(np.float32)  # (72, 53, 39)
    bc = d["bin_centers"].astype(np.int32)       # 53 (-650..+650)
    states5 = [str(x) for x in d["states5"]]
    se = d["state_eff"].astype(np.float32)       # (5, 72)

    # Core ±50 bp central block directly around motif insertion
    core_mask = (bc >= -50) & (bc <= 50)
    eff_core = sc[:, core_mask, :].mean(axis=1)  # (72, 39)
    strength = np.max(np.abs(eff_core), axis=1)
    specificity = np.std(eff_core, axis=1)

    fig = plt.figure(figsize=(10.4, 11.75), facecolor=PAL["white"])

    # =========================================================================
    # PANEL A — Top-left sleek ChromaMethyl-style protocol schematic
    # =========================================================================
    ax_a = fig.add_axes([0.028, 0.728, 0.252, 0.240])
    _draw_panel_a_schematic(ax_a)
    fig.text(0.012, 0.976, "A", fontsize=11.0, fontweight="bold", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL B — Top-middle: Functional-class Motif Strength vs. Specificity
    # =========================================================================
    ax_b = fig.add_axes([0.340, 0.752, 0.220, 0.204])
    _despine_axes(ax_b)
    ax_b.grid(True, lw=0.35, color="#ECEFF3", zorder=0)

    # Draw background TFs first, then highlighted functional families with crisp white halos
    cat_of = []
    for m in mnames:
        if m in ENDODERM_SET:
            cat_of.append(("endoderm", CAT_ENDODERM))
        elif m in IMMUNE_SET:
            cat_of.append(("immune", CAT_IMMUNE))
        elif m in UNIV_SET:
            cat_of.append(("univ", CAT_UNIV))
        else:
            cat_of.append(("other", CAT_OTHER))

    bg_idx = [i for i, (c, _) in enumerate(cat_of) if c == "other"]
    ax_b.scatter(strength[bg_idx], specificity[bg_idx], s=14.0, color=CAT_OTHER,
                 alpha=0.72, edgecolors="#FFFFFF", linewidths=0.35, zorder=2)

    for cname, ccol, clbl in [
        ("endoderm", CAT_ENDODERM, "Hepato-pancreatic"),
        ("immune",   CAT_IMMUNE,   "Myeloid / immune"),
        ("univ",     CAT_UNIV,     "Insulator / stress"),
    ]:
        idxs = [i for i, (c, _) in enumerate(cat_of) if c == cname]
        ax_b.scatter(strength[idxs], specificity[idxs], s=26.0, color=ccol,
                     alpha=0.94, edgecolors="#FFFFFF", linewidths=0.45, zorder=3.5, label=clbl)

    # Curated non-overlapping labels cleanly inside y <= 0.232
    label_specs = {
        "HNF1A":    (-0.040, +0.008, "right",  "center", CAT_ENDODERM),
        "HNF1B":    (-0.045, -0.002, "right",  "center", CAT_ENDODERM),
        "SPI1":     (+0.032, -0.003, "left",   "center", CAT_IMMUNE),
        "CTCF":     (-0.025, +0.016, "right",  "bottom", CAT_UNIV),
        "TP53":     (-0.036, +0.010, "right",  "bottom", CAT_UNIV),
        "MECOM":    (+0.036, +0.010, "left",   "bottom", CAT_ENDODERM),
        "HNF4A":    (+0.048, -0.006, "left",   "top",    CAT_ENDODERM),
        "GATA3":    (-0.032, +0.018, "right",  "bottom", CAT_ENDODERM),
        "AP-1/JUN": (+0.046, -0.004, "left",   "center", CAT_IMMUNE),
        "CEBPB":    (+0.056, -0.024, "left",   "top",    CAT_IMMUNE),
        "IRF8":     (+0.010, -0.040, "center", "top",    CAT_IMMUNE),
        "FOXA2":    (-0.032, +0.018, "right",  "bottom", CAT_ENDODERM),
    }
    for m_lbl, (dx, dy, ha, va, lcol) in label_specs.items():
        if m_lbl in mnames:
            mi = mnames.index(m_lbl)
            xv, yv = float(strength[mi]), float(specificity[mi])
            ax_b.annotate(
                m_lbl, xy=(xv, yv), xytext=(xv + dx, yv + dy),
                fontsize=5.3, fontweight="bold", color=lcol, ha=ha, va=va,
                arrowprops=dict(arrowstyle="-", color="#9CA4B0", lw=0.45, shrinkA=0, shrinkB=2.4),
                zorder=5,
            )

    ax_b.set_xlim(-0.03, 0.72)
    ax_b.set_ylim(-0.012, 0.232)
    ax_b.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax_b.set_yticks([0.00, 0.05, 0.10, 0.15, 0.20])
    ax_b.set_xlabel("Motif strength (max |Δβ|)", fontsize=6.6, labelpad=2.5, color="#1A1D21")
    ax_b.set_ylabel("Motif specificity (s.d. across 39 tracks)", fontsize=6.5, labelpad=2.2, color="#1A1D21")
    ax_b.legend(loc="upper left", frameon=False, fontsize=5.0, handletextpad=0.15,
                labelspacing=0.30, borderpad=0.2, markerscale=0.85)
    fig.text(0.292, 0.976, "B", fontsize=11.0, fontweight="bold", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL C — Top-right: Cohesive Chromatin-State Violin + 72-Motif Jitter
    # =========================================================================
    ax_c = fig.add_axes([0.625, 0.780, 0.358, 0.176])
    _despine_axes(ax_c)
    ax_c.yaxis.grid(True, lw=0.35, color="#ECEFF3", zorder=0)

    pairs = [
        ("Enhancer", "Promoter",        "Enh − Prom"),
        ("Enhancer", "Transcribed",     "Enh − Trans"),
        ("Enhancer", "Repressed",       "Enh − Repr"),
        ("Enhancer", "Heterochromatin", "Enh − Het"),
        ("Promoter", "Transcribed",     "Prom − Trans"),
        ("Promoter", "Repressed",       "Prom − Repr"),
        ("Promoter", "Heterochromatin", "Prom − Het"),
        ("Repressed", "Heterochromatin", "Repr − Het"),
    ]
    v_data = [se[states5.index(a)] - se[states5.index(b)] for a, b, _ in pairs]
    v_labels = [lbl for _, _, lbl in pairs]
    xs_c = np.arange(len(pairs))

    ax_c.axhline(0.0, color="#9AA3AE", lw=0.60, ls="--", zorder=1)
    vp = ax_c.violinplot(v_data, positions=xs_c, widths=0.68, showmeans=False, showextrema=False, showmedians=False)
    rng_j = np.random.default_rng(11)
    for xi, (body, arr) in enumerate(zip(vp["bodies"], v_data)):
        med = float(np.median(arr))
        col_v = "#D88976" if med >= 0.0 else "#6A9EC9"
        body.set_facecolor(col_v)
        body.set_edgecolor("#4C5560")
        body.set_linewidth(0.45)
        body.set_alpha(0.45)
        body.set_zorder(2)

        # Jittered 72 individual TF points showing real density
        jx = xi + rng_j.uniform(-0.14, 0.14, size=len(arr))
        ax_c.scatter(jx, arr, s=3.0, color=col_v, alpha=0.55, edgecolors="none", zorder=2.6)

        # Crisp dark IQR bar + whisker + white-centered median dot
        q25, q75 = np.percentile(arr, [25, 75])
        iqr = q75 - q25
        wlo = max(float(arr.min()), q25 - 1.5 * iqr)
        whi = min(float(arr.max()), q75 + 1.5 * iqr)
        ax_c.plot([xi, xi], [wlo, whi], color="#2C3238", lw=0.65, zorder=3.5)
        ax_c.plot([xi, xi], [q25, q75], color="#2C3238", lw=2.3, solid_capstyle="round", zorder=4)
        ax_c.scatter([xi], [med], s=14.0, color="#FFFFFF", edgecolors="#1A1D21", linewidths=0.75, zorder=5)

    ax_c.set_xticks(xs_c)
    ax_c.set_xticklabels(v_labels, fontsize=5.7, rotation=30, ha="right", rotation_mode="anchor")
    ax_c.set_xlim(-0.58, len(pairs) - 0.42)
    ax_c.set_ylim(-0.066, 0.118)
    ax_c.set_yticks([-0.05, 0.00, 0.05, 0.10])
    ax_c.set_ylabel("Effect difference (Δβ)", fontsize=6.5, labelpad=2.2, color="#1A1D21")
    ax_c.set_title("Chromatin-state modulation across 72 TF motifs (M3)", fontsize=7.0,
                   fontweight="bold", pad=4.0, color="#1A1D21")
    fig.text(0.578, 0.976, "C", fontsize=11.0, fontweight="bold", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL D — Middle: 5 Iconic Motifs × 6 High-Contrast Lineages (more gap + y headroom!)
    # =========================================================================
    d_motifs = [
        ("YY1",   (-0.010, 0.108), [0.00, 0.05, 0.10]),
        ("HNF1A", (-0.66,  0.08),  [0.0, -0.3, -0.6]),
        ("SPI1",  (-0.68,  0.06),  [0.0, -0.3, -0.6]),
        ("IRF8",  (-0.36,  0.05),  [0.0, -0.15, -0.30]),
        ("CTCF",  (-0.74,  0.08),  [0.0, -0.3, -0.6]),
    ]
    idx6 = [next(i for i, t in enumerate(tracks) if key in t) for key, _, _ in CELL6_SPEC]

    d_left0 = 0.064
    d_w = 0.112
    d_gap = 0.044
    d_y0 = 0.520
    d_h = 0.148

    for di, (m_key, ylim_d, yticks_d) in enumerate(d_motifs):
        ax_d = fig.add_axes([d_left0 + di * (d_w + d_gap), d_y0, d_w, d_h])
        _despine_axes(ax_d)
        mi = mnames.index(m_key)
        ax_d.axvspan(-50, 50, facecolor="#EEF2F6", edgecolor="none", zorder=0)
        ax_d.axhline(0.0, color="#B8C0CA", lw=0.55, zorder=1)
        ax_d.axvline(0, color="#3A4048", ls="--", lw=0.68, zorder=2)
        for (_, disp_lbl, col), tr_i in zip(CELL6_SPEC, idx6):
            ax_d.plot(bc, sc[mi, :, tr_i], color=col, lw=1.12, alpha=0.92, zorder=3)
        ax_d.set_xlim(-640, 640)
        ax_d.set_xticks([-600, 0, 600])
        ax_d.set_ylim(*ylim_d)
        ax_d.set_yticks(yticks_d)
        ax_d.set_title(m_key, fontsize=7.0, fontweight="bold", pad=3.5, color="#1A1D21")
        ax_d.set_xlabel("Position (bp)", fontsize=6.2, labelpad=2.0, color="#1A1D21")
        if di == 0:
            ax_d.set_ylabel("Effect (Δβ)", fontsize=6.6, labelpad=2.5, color="#1A1D21")

    leg_d = [
        plt.Line2D([0], [0], color=col, lw=1.55, label=disp_lbl)
        for _, disp_lbl, col in CELL6_SPEC
    ]
    fig.legend(
        handles=leg_d, loc="center left",
        bbox_to_anchor=(0.822, d_y0 + d_h * 0.50),
        title="Focal cell types", title_fontsize=6.0,
        frameon=False, fontsize=5.9, handlelength=1.4, labelspacing=0.52,
    )
    fig.text(0.012, 0.686, "D", fontsize=11.0, fontweight="bold", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL E — Bottom: Dual-Clustered 39 × 72 Heatmap + 5-Lineage Sidebar
    # =========================================================================
    tr_clean_map = {
        "Bone_marrow-Erythrocyte_progenitors": "Bone-Marrow-Erythroid",
        "Gastric-fundus-Epithelial":           "Gastric-Fundus-Epithelial",
        "Small-int-Epithelial":                "Small-Int-Epithelial",
    }
    tracks_disp = [tr_clean_map.get(t, t) for t in tracks]

    # Filter to top 40 active TF motifs (by max |Δβ|) so dead near-zero columns do not dilute the heatmap
    mat_full = eff_core.T.copy()  # (39, 72)
    top40_idx = np.argsort(np.max(np.abs(mat_full), axis=0))[::-1][:40]
    mat = mat_full[:, top40_idx]
    mnames_top = [mnames[i] for i in top40_idx]
    Z_rows = linkage(mat, method="ward")
    Z_cols = linkage(mat.T, method="ward")
    row_ord = leaves_list(Z_rows)
    col_ord = leaves_list(Z_cols)
    mat_ord = mat[np.ix_(row_ord, col_ord)]
    tr_ord = [tracks_disp[i] for i in row_ord]
    mn_ord = [mnames_top[i] for i in col_ord]
    lin_ord = [_lineage_of(t) for t in tr_ord]

    hm_left, hm_bot, hm_w, hm_h = 0.066, 0.092, 0.778, 0.324

    # Top dendrogram (72 TF motifs)
    ax_dt = fig.add_axes([hm_left, hm_bot + hm_h + 0.003, hm_w, 0.048])
    dendrogram(Z_cols, ax=ax_dt, orientation="top", no_labels=True, color_threshold=0,
               above_threshold_color="#626A73")
    for coll in ax_dt.collections:
        coll.set_linewidth(0.55)
    for ln in ax_dt.lines:
        ln.set_linewidth(0.55)
    ax_dt.axis("off")

    # Left dendrogram (39 human cell types)
    ax_dl = fig.add_axes([0.018, hm_bot, 0.036, hm_h])
    dendrogram(Z_rows, ax=ax_dl, orientation="left", no_labels=True, color_threshold=0,
               above_threshold_color="#626A73")
    for coll in ax_dl.collections:
        coll.set_linewidth(0.55)
    for ln in ax_dl.lines:
        ln.set_linewidth(0.55)
    ax_dl.invert_yaxis()
    ax_dl.axis("off")

    # Crisp 5-lineage biological annotation bar between left dendrogram and heatmap
    ax_lin = fig.add_axes([0.056, hm_bot, 0.0075, hm_h])
    ax_lin.set_xlim(0.0, 1.0)
    ax_lin.set_ylim(len(tr_ord), 0.0)
    for ri, lnm in enumerate(lin_ord):
        ax_lin.add_patch(mpatches.Rectangle(
            (0.0, ri), 1.0, 1.0, facecolor=LINEAGE_PAL[lnm], edgecolor="#FFFFFF", lw=0.20,
        ))
    ax_lin.axis("off")

    # Main 39 × 40 active-motif pure-vector pcolormesh heatmap with sharp TwoSlopeNorm (-0.26 / 0 / +0.08)
    ax_hm = fig.add_axes([hm_left, hm_bot, hm_w, hm_h])
    norm_e = mcolors.TwoSlopeNorm(vmin=-0.26, vcenter=0.0, vmax=0.08)
    x_e = np.arange(len(mn_ord) + 1) - 0.5
    y_e = np.arange(len(tr_ord) + 1) - 0.5
    pcm = ax_hm.pcolormesh(x_e, y_e, mat_ord, cmap=HEAT_CMAP, norm=norm_e, shading="flat", edgecolors="none")
    ax_hm.set_xlim(-0.5, len(mn_ord) - 0.5)
    ax_hm.set_ylim(len(tr_ord) - 0.5, -0.5)
    ax_hm.set_yticks(np.arange(len(tr_ord)))
    ax_hm.yaxis.tick_right()
    ax_hm.set_yticklabels(tr_ord, fontsize=4.85, color="#1F2429")
    ax_hm.set_xticks(np.arange(len(mn_ord)))
    ax_hm.set_xticklabels(mn_ord, fontsize=5.35, rotation=90, ha="center", va="top", color="#1F2429")
    ax_hm.tick_params(axis="both", length=1.8, width=0.45, pad=1.8)
    for sp in ("top", "right", "bottom", "left"):
        ax_hm.spines[sp].set_color("#8A929B")
        ax_hm.spines[sp].set_linewidth(0.48)

    # Compact horizontal colorbar cleanly lifted above row labels
    cax_e = fig.add_axes([0.858, 0.456, 0.112, 0.011])
    cb_e = fig.colorbar(pcm, cax=cax_e, orientation="horizontal")
    cb_e.set_ticks([-0.26, -0.13, 0.0, 0.08])
    cb_e.ax.set_xticklabels(["−0.26", "−0.13", "0", "+0.08"], fontsize=5.0)
    cb_e.ax.tick_params(length=1.8, width=0.45, pad=1.2, colors="#1F2429")
    cb_e.set_label("Mean Δβ (±150 bp)", fontsize=5.6, labelpad=2.0, color="#1A1D21")
    cb_e.outline.set_edgecolor("#5A6068")
    cb_e.outline.set_linewidth(0.45)

    # Compact 5-lineage color key placed cleanly in open bottom-left beneath row dendrogram (zero crowding!)
    leg_lin = [
        mpatches.Patch(facecolor=col, edgecolor="none", label=lnm)
        for lnm, col in LINEAGE_PAL.items()
    ]
    fig.legend(
        handles=leg_lin, loc="lower left", bbox_to_anchor=(0.068, 0.482),
        ncol=5, frameon=False, fontsize=4.5, handlelength=0.85, handleheight=0.65,
        handletextpad=0.25, columnspacing=0.65,
    )

    fig.text(0.012, 0.474, "E", fontsize=11.0, fontweight="bold", color="#1A1D21", va="top")

    # Rescale Panels A-E cleanly into top 8.85 / 11.75 band (0% aspect distortion)
    y_scale = 8.85 / 11.75
    y_off = 1.0 - y_scale
    for ax_old in fig.axes:
        pos = ax_old.get_position()
        ax_old.set_position([pos.x0, y_off + pos.y0 * y_scale, pos.width, pos.height * y_scale])
    for txt_old in fig.texts:
        tx, ty = txt_old.get_position()
        txt_old.set_position((tx, y_off + ty * y_scale))
        if txt_old.get_text() in list("ABCDE"):
            txt_old.set_text(txt_old.get_text().lower())
            txt_old.set_fontsize(10.5)
            txt_old.set_fontweight("bold")
    for leg_old in fig.legends:
        bb = leg_old.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
        leg_old.set_bbox_to_anchor((bb.x0, y_off + bb.y0 * y_scale, bb.width, bb.height * y_scale), transform=fig.transFigure)

    # =========================================================================
    # PANELS F & G — Side-by-Side Melody-Style Endogenous SNP IG Attribution Logos
    # =========================================================================
    import json
    from fig_ext11_variant_logo import _clean_axes as _vclean, _draw_dna_logo

    v_meta = json.loads(Path(r"e:\antigravity\melody\out\ext11_meta.json").read_text(encoding="utf-8"))
    v_arrs = np.load(r"e:\antigravity\melody\out\ext11_arrays.npz")

    def _draw_compact_variant(x0: float, w: float, top_y: float, mc: dict,
                              cpg_pos, p_ref, p_alt, seq_ref, seq_alt, attr_ref, attr_alt,
                              box_on_alt: bool, panel_lbl: str) -> None:
        tr_h, tr_gap = 0.036, 0.005
        view_lo, view_hi = mc["view_start"], mc["view_end"]
        blk_lo, blk_hi = mc["block_start"], mc["block_end"]
        snp_pos = mc["snp_pos"]

        y_bot_tr = top_y - 2 * tr_h - tr_gap
        h_tot_tr = 2 * tr_h + tr_gap
        x_blk0 = x0 + w * (blk_lo - view_lo) / (view_hi - view_lo)
        w_blk = w * (blk_hi - blk_lo) / (view_hi - view_lo)
        fig.patches.append(
            mpatches.Rectangle((x_blk0, y_bot_tr), max(w_blk, 0.008), h_tot_tr,
                               transform=fig.transFigure, facecolor="#8AB6D6", alpha=0.38, edgecolor="none", zorder=0)
        )
        for ri, (rlbl, vals) in enumerate([("Ref allele", p_ref), ("Alt allele", p_alt)]):
            yy = top_y - (ri + 1) * tr_h - ri * tr_gap
            ax_v = fig.add_axes([x0, yy, w, tr_h])
            ax_v.patch.set_alpha(0.0)
            ax_v.axvline(snp_pos, color="#E05252", lw=0.72, ls="--", zorder=2)
            ax_v.vlines(cpg_pos, 0.0, vals, colors="#4B8BB8", linewidth=0.88, zorder=3)
            ax_v.set_xlim(view_lo, view_hi)
            ax_v.set_ylim(0.0, 1.24)
            ax_v.set_yticks([0.0, 1.0])
            ax_v.set_yticklabels(["0", "1"], fontsize=5.2)
            ax_v.set_xticks([])
            _vclean(ax_v, lw=0.50)
            ax_v.text(view_lo + 25, 1.20, rlbl, fontsize=5.4, va="top", ha="left", color="#1A1D21",
                      bbox=dict(facecolor="#FFFFFF", alpha=0.86, edgecolor="none", pad=0.3), zorder=6)

        y_cap = y_bot_tr - 0.006
        cell_b = mc["cell_label"].replace("-", r"\text{-}")
        fig.text(
            x0, y_cap,
            f"$\\mathbf{{{cell_b}}}$  {mc['chrom']}:{snp_pos:,} ({mc['ref_base']}→{mc['alt_base']}, Δβ={mc['delta_block']:+.2f})",
            fontsize=5.6, color="#1A1D21", va="top",
        )

        # Zoom IG logos to +/-25 bp (51 bp total) so individual nucleotide letters are crisp and legible!
        snp_full = len(seq_ref) // 2
        z_half = 25
        sl_lo, sl_hi = snp_full - z_half, snp_full + z_half + 1
        seq_ref_z, seq_alt_z = seq_ref[sl_lo:sl_hi], seq_alt[sl_lo:sl_hi]
        attr_ref_z, attr_alt_z = attr_ref[sl_lo:sl_hi], attr_alt[sl_lo:sl_hi]
        snp_i = z_half

        logo_h, logo_gap = 0.056, 0.005
        y_logo_top = y_cap - 0.015
        vals_ref = attr_ref_z[np.arange(len(seq_ref_z)), seq_ref_z]
        vals_alt = attr_alt_z[np.arange(len(seq_alt_z)), seq_alt_z]
        y_neg = max(float(-min(vals_ref.min(), vals_alt.min(), 0.0)), 0.08) * 1.10
        y_pos = max(float(max(vals_ref.max(), vals_alt.max(), 0.0)), 0.08) * 1.18

        for li, (rlbl, seq_l, att_l, is_boxed) in enumerate([
            ("Ref IG (±25 bp)", seq_ref_z, attr_ref_z, not box_on_alt),
            ("Alt IG (±25 bp)", seq_alt_z, attr_alt_z, box_on_alt),
        ]):
            yl = y_logo_top - (li + 1) * logo_h - li * logo_gap
            ax_l = fig.add_axes([x0, yl, w, logo_h])
            y_top_row = y_pos * 1.32 if li == 0 else y_pos
            _draw_dna_logo(ax_l, seq_l, att_l, y_neg, y_top_row, snp_i)
            if li == 0:
                ax_l.text(snp_i + 1.4, y_pos * 1.03, f"{mc['ref_base']} → {mc['alt_base']}",
                          fontsize=5.7, fontweight="bold", color="#D13838", va="bottom", ha="left", zorder=6)
            ax_l.text(1.0, y_top_row * 0.96, rlbl, fontsize=5.3, va="top", ha="left", color="#1A1D21")
            if is_boxed:
                bx0 = snp_i + float(mc.get("motif_rel_lo", -7.5)) - (0.7 if not box_on_alt else 0.0)
                bx1 = snp_i + float(mc.get("motif_rel_hi", 8.5))
                bw = bx1 - bx0
                ax_l.add_patch(mpatches.Rectangle(
                    (bx0, -y_neg * 0.95), bw, y_neg * 0.95 + y_pos * 0.92,
                    facecolor="none", edgecolor="#22262A", lw=0.72, zorder=5,
                ))
                ax_l.text(bx1 + 1.6, -y_neg * 0.54, mc["motif_label"],
                          fontsize=5.6, fontweight="bold", color="#1A1D21", va="center", ha="left")
        fig.text(x0 - 0.036, top_y + 0.008, panel_lbl, fontsize=10.5, fontweight="bold", color="#1A1D21", va="top")

    _draw_compact_variant(
        0.048, 0.436, 0.228, v_meta["a"],
        v_arrs["a_cpg_pos"], v_arrs["a_p_ref"], v_arrs["a_p_alt"],
        v_arrs["a_seq_ref"], v_arrs["a_seq_alt"], v_arrs["a_attr_ref"], v_arrs["a_attr_alt"],
        box_on_alt=True, panel_lbl="f",
    )
    _draw_compact_variant(
        0.540, 0.436, 0.228, v_meta["b"],
        v_arrs["b_cpg_pos"], v_arrs["b_p_ref"], v_arrs["b_p_alt"],
        v_arrs["b_seq_ref"], v_arrs["b_seq_alt"], v_arrs["b_attr_ref"], v_arrs["b_attr_alt"],
        box_on_alt=False, panel_lbl="g",
    )

    out = save_pub_fig(fig, Path(r"e:\antigravity\melody\figures_pub\out"), "ExtFig10_Motif_Grammar_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
