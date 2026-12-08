"""Assemble ALL 8 v33.0 High-Density Solid-Rectangular-Brick 180 mm Pure-Vector Main Figures.

Upgrades over v32.0:
  - Replaces ALL 4 user-flagged weak/sparse panels:
      * Fig. 2h/2i (lollipop + muddy MSE) -> New_F2_Shuffle_Heatmap + F2_06 4-state radars + F2_13 ROC + F2_09 Pareto
      * Fig. 5a (pale 19-row dumbbell)    -> New_F5_ENTEx19_RichMatrix (4-metric heatmap + Δρ bars)
      * Fig. 5d (6-dot Q_int scatter)     -> SI_BLUEPRINT_Concord_b + ExtNormal 7/7 + ErrorRegimes + ENCODE WGBS
      * Fig. 6f (barren 4-row OLS forest) -> Nested 4-side flush mosaic: 23-cancer Butterfly | Purity/FGA/WinRate + 2x3 6-cancer Purity Grid + 7x7 Bubble
  - Substantially boosts small-panel density across Figs. 2, 3, 5, 6, 7 (9-13 dense panels, 200+ total sub-facets)
  - Preserves v29 Fig. 1 verbatim and User's Image 2 (ExtFig9_Melody_Mirror_NC.pdf) intact in Fig. 3
  - Hard geometric flush assertion [4.2 mm, 178.2 mm] on EVERY row and EVERY nested mosaic!
"""
from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import fitz
import numpy as np

ROOT = Path(r"e:\antigravity\melody")
KIT = ROOT / "bioRxiv_v4_AI" / "v27" / "ChromaMethyl_AI_Panels_Kit"
V29_FIGS = ROOT / "bioRxiv_v4_AI" / "v27" / "v27_build" / "figs_v290"
V31_NEW = ROOT / "bioRxiv_v4_AI" / "v31_nc8" / "new_panels"
V33 = ROOT / "bioRxiv_v4_AI" / "v33_dense8"
CROPS = V33 / "crops"
TRIM_CACHE = V33 / "trimmed_cache"
OUT_PDF = V33 / "figures"
OUT_QA = V33 / "qa_png"
for d in (TRIM_CACHE, OUT_PDF, OUT_QA):
    d.mkdir(parents=True, exist_ok=True)

ARIAL_BOLD = Path(r"C:\Windows\Fonts\arialbd.ttf")
MM2PT = 72.0 / 25.4
CANVAS_W_MM = 180.0
X_LEFT = 4.2
X_RIGHT = 178.2
FULL_W = X_RIGHT - X_LEFT  # 174.0 mm exact


@dataclass
class PanelPlacement:
    label: str
    pdf_path: Path
    x_mm: float
    y_mm: float
    w_mm: float
    h_mm: float
    label_x_mm: float
    label_y_mm: float


def resolve_raw_pdf(spec: str) -> Path:
    if spec.startswith("NEW:"):
        return V31_NEW / spec[4:]
    if spec.startswith("CROP:"):
        return CROPS / spec[5:]
    return KIT / spec


def get_ink_trimmed_pdf(spec: str, pad_pt: float = 1.1) -> Path:
    """Losslessly clip any pure-vector PDF to its exact tight non-white ink bbox."""
    raw_p = resolve_raw_pdf(spec)
    assert raw_p.exists(), f"Missing panel PDF: {raw_p}"
    key = hashlib.md5(f"{raw_p.resolve()}_{raw_p.stat().st_mtime_ns}_{pad_pt}".encode()).hexdigest()[:12]
    cached = TRIM_CACHE / f"{raw_p.stem}_{key}.pdf"
    if cached.exists():
        return cached

    doc = fitz.open(str(raw_p))
    pg = doc[0]
    pix = pg.get_pixmap(dpi=150, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    ink = np.any(arr < 248, axis=2)
    ys, xs = np.where(ink)
    if len(ys) > 0:
        sx = pg.rect.width / pix.width
        sy = pg.rect.height / pix.height
        tight = fitz.Rect(
            max(0.0, xs.min() * sx - pad_pt),
            max(0.0, ys.min() * sy - pad_pt),
            min(pg.rect.width, (xs.max() + 1) * sx + pad_pt),
            min(pg.rect.height, (ys.max() + 1) * sy + pad_pt),
        )
    else:
        tight = pg.rect

    out = fitz.open()
    pg2 = out.new_page(width=tight.width, height=tight.height)
    pg2.show_pdf_page(pg2.rect, doc, 0, clip=tight)
    out.save(str(cached), deflate=True, garbage=3)
    out.close()
    doc.close()
    return cached


def get_ar(spec: str) -> Tuple[Path, float]:
    p = get_ink_trimmed_pdf(spec)
    d = fitz.open(str(p))
    r = d[0].rect
    d.close()
    return p, r.width / r.height


def fit_row_flush(
    items: List[Tuple[str, str]],
    y_mm: float,
    x_left: float = X_LEFT,
    x_right: float = X_RIGHT,
    gutter: float = 3.6,
) -> Tuple[List[PanelPlacement], float]:
    resolved = [(lbl, *get_ar(spec)) for lbl, spec in items]
    sum_ar = sum(ar for _, _, ar in resolved)
    avail_w = (x_right - x_left) - gutter * (len(items) - 1)
    h_row = avail_w / sum_ar

    pls: List[PanelPlacement] = []
    xc = x_left
    for idx, (lbl, pdf_p, ar) in enumerate(resolved):
        wp = h_row * ar
        lx = (x_left - 2.6) if (idx == 0 and abs(x_left - X_LEFT) < 0.2) else (xc - 2.1)
        pls.append(PanelPlacement(lbl, pdf_p, xc, y_mm, wp, h_row, lx, y_mm + 2.5))
        xc += wp + gutter

    assert abs(pls[0].x_mm - x_left) < 0.05, f"Left drift: {pls[0].x_mm}"
    assert abs((pls[-1].x_mm + pls[-1].w_mm) - x_right) < 0.05, f"Right drift: {pls[-1].x_mm + pls[-1].w_mm}"
    return pls, y_mm + h_row


def fit_mosaic_left_vs_rows(
    left_item: Tuple[str, str],
    right_rows: List[Tuple[List[Tuple[str, str]], float]],
    y_mm: float,
    x_left: float = X_LEFT,
    x_right: float = X_RIGHT,
    gutter_x: float = 3.8,
    gutter_y: float = 3.0,
) -> Tuple[List[PanelPlacement], float]:
    """Exact closed-form 4-side flush mosaic: 1 tall Left panel alongside M Right sub-rows."""
    l_lbl, l_spec = left_item
    l_pdf, ar_L = get_ar(l_spec)

    # Resolve right rows
    res_rows = []
    A = 0.0
    B = gutter_y * (len(right_rows) - 1)
    for row_items, row_gx in right_rows:
        rr = [(lbl, *get_ar(spec)) for lbl, spec in row_items]
        S_k = sum(ar for _, _, ar in rr)
        A += 1.0 / S_k
        B -= row_gx * (len(rr) - 1) / S_k
        res_rows.append((rr, row_gx, S_k))

    avail_w = (x_right - x_left) - gutter_x
    wL = (A * avail_w + B) / (1.0 / ar_L + A)
    wR = avail_w - wL
    h_tot = wL / ar_L

    pls = [PanelPlacement(l_lbl, l_pdf, x_left, y_mm, wL, h_tot, x_left - 2.6, y_mm + 2.5)]
    xr = x_left + wL + gutter_x
    yc = y_mm
    for rr, row_gx, S_k in res_rows:
        hk = (wR - row_gx * (len(rr) - 1)) / S_k
        xc = xr
        for lbl, pdf_p, ar in rr:
            wp = hk * ar
            pls.append(PanelPlacement(lbl, pdf_p, xc, yc, wp, hk, xc - 2.1, yc + 2.5))
            xc += wp + row_gx
        assert abs((xc - row_gx) - x_right) < 0.06, f"Mosaic row right drift: {xc - row_gx}"
        yc += hk + gutter_y

    assert abs((yc - gutter_y) - (y_mm + h_tot)) < 0.12, f"Mosaic height drift: {yc - gutter_y} vs {y_mm + h_tot}"
    return pls, y_mm + h_tot


def render_brick(stem: str, h_mm: float, placements: List[PanelPlacement]) -> None:
    doc = fitz.open()
    pg = doc.new_page(width=CANVAS_W_MM * MM2PT, height=h_mm * MM2PT)
    pg.draw_rect(pg.rect, color=(1, 1, 1), fill=(1, 1, 1))
    pg.insert_font(fontname="arbd", fontfile=str(ARIAL_BOLD))

    for pl in placements:
        rect = fitz.Rect(
            pl.x_mm * MM2PT, pl.y_mm * MM2PT,
            (pl.x_mm + pl.w_mm) * MM2PT, (pl.y_mm + pl.h_mm) * MM2PT,
        )
        src = fitz.open(str(pl.pdf_path))
        pg.show_pdf_page(rect, src, 0, keep_proportion=True)
        src.close()
        if pl.label:
            pg.insert_text(
                fitz.Point(max(0.9, pl.label_x_mm) * MM2PT, max(2.7, pl.label_y_mm) * MM2PT),
                pl.label, fontsize=8.4, fontname="arbd", color=(0.08, 0.10, 0.13),
            )

    pdf_out = OUT_PDF / f"{stem}.pdf"
    png_out = OUT_QA / f"{stem}.png"
    doc.save(str(pdf_out), deflate=True, garbage=3)
    pg.get_pixmap(dpi=200, alpha=False).save(str(png_out))
    doc.close()
    print(f"BRICK {pdf_out.name:48s} 180.0 x {h_mm:5.1f} mm ({len(placements):2d} blocks, {pdf_out.stat().st_size/1024:6.1f} KB)", flush=True)


def main() -> None:
    # Fig. 1: Preserve updated v34.3 PPTX-exported Fig1_v33_Architecture_Workflow.pdf
    f1_dst = OUT_PDF / "Fig1_v33_Architecture_Workflow.pdf"
    if not f1_dst.exists():
        shutil.copy2(V29_FIGS / "Fig1_Architecture_Workflow_180mm.pdf", f1_dst)
    d1 = fitz.open(str(f1_dst))
    d1[0].get_pixmap(dpi=180, alpha=False).save(str(OUT_QA / "Fig1_v33_Architecture_Workflow.png"))
    d1.close()
    print(f"PRESERVED v34.3 Fig. 1 -> {f1_dst.name}")

    # =========================================================================
    # Fig. 2 (a-l, 12 ultra-dense panels, 5 flush rows):
    # Wreath NG'26 + Melody + 2D Lineage PCA + 4-Lineage & 4-State Radars + Ablation/Shuffle Heatmaps + ROC/Pareto
    # =========================================================================
    f2, y = [], 2.2
    r, y = fit_row_flush([("a", "NEW:New_F2_Wreath_38Track_Parity.pdf"),
                          ("b", "NEW:New_F2_Wreath_Contrast_Bars.pdf"),
                          ("c", "NEW:New_F2_Wreath_Residual_2D.pdf")], y_mm=y, gutter=3.6)
    f2.extend(r); y += 2.6
    r, y = fit_row_flush([("d", "CROP:New_F2_8Model_chr89_MacroBars.pdf"),
                          ("e", "CROP:New_F2_4Holdout_Boxplot_Wreath.pdf"),
                          ("f", "CROP:SI_Fig2_LineagePCA_d.pdf")], y_mm=y, gutter=3.6)
    f2.extend(r); y += 2.6
    r, y = fit_row_flush([("g", "CROP:New_F2_8Model_4Lineage_Radars.pdf")], y_mm=y)
    f2.extend(r); y += 2.4
    r, y = fit_row_flush([("h", "CROP:New_F2_ChromStates_5Arm_Radars_Wreath.pdf")], y_mm=y)
    f2.extend(r); y += 2.6
    r, y = fit_row_flush([("i", "CROP:SI_MarkAblation_a.pdf"),
                          ("j", "CROP:New_F2_Shuffle_Heatmap.pdf"),
                          ("k", "CROP:New_F2_ROC_Zoomed_Inset_Wreath.pdf"),
                          ("l", "CROP:New_F2_Pareto_Efficiency_Wreath.pdf")], y_mm=y, gutter=3.4)
    f2.extend(r)
    render_brick("Fig2_v33_Wreath_NormalBenchmark", y + 2.0, f2)

    # =========================================================================
    # Fig. 3 (a-h USER IMAGE 2 + i-m Cis-Grammar, 13 dense panels, 100% flush!):
    # =========================================================================
    f3, y = [], 2.2
    r, y = fit_row_flush([("", "CROP:New_USER_IMG2_MelodyMirror_WithWreath.pdf")], y_mm=y)
    f3.extend(r); y += 3.0
    r, y = fit_row_flush([("i", "03_Fig3_Regulatory_Grammar/F3_01_Orthogonal_MSE_Sankey.pdf"),
                          ("j", "03_Fig3_Regulatory_Grammar/F3_02_8Contrast_Element_DotMatrix.pdf"),
                          ("k", "CROP:New_F3_TSS_Distance_Clean.pdf"),
                          ("l", "CROP:New_F3_ImmuneDeltaBeta_MacroBars_Wreath.pdf")], y_mm=y, gutter=3.4)
    f3.extend(r); y += 2.8
    r, y = fit_row_flush([("m", "03_Fig3_Regulatory_Grammar/F3_04_39x36_TF_Motif_Heatmap.pdf")], y_mm=y)
    f3.extend(r)
    render_brick("Fig3_v33_MelodyMirror_CisGrammar", y + 2.0, f3)

    # =========================================================================
    # Fig. 4 (a-i, 9 dense panels / 16+ sub-facets): meQTL + ASCA + 4 TF-PDB + 72-TF Gating + 8 Immune Contrasts
    # =========================================================================
    f4, y = [], 2.2
    r, y = fit_row_flush([("a", "NEW:New_F4_GTEx_1331_Buffering.pdf"),
                          ("b", "NEW:New_F4_chr8_ASCA_Bench.pdf"),
                          ("c", "NEW:New_F4_chr8_ASCA_Scatter.pdf")], y_mm=y, gutter=3.6)
    f4.extend(r); y += 3.0
    r, y = fit_row_flush([("", "CROP:New_F4_4TF_IG_PDB_Wide.pdf")], y_mm=y)
    f4.extend(r); y += 3.0
    r, y = fit_row_flush([("h", "CROP:New_F4_72TF_StateGating.pdf"),
                          ("i", "03_Fig3_Regulatory_Grammar/F3_08_8ImmuneContrasts_ScatterGrid.pdf")], y_mm=y, gutter=3.6)
    f4.extend(r)
    render_brick("Fig4_v33_meQTL_4TF_PDB", y + 2.0, f4)

    # =========================================================================
    # Fig. 5 (a-k, 11 100%-unified high-density panels, 4 flush rows):
    # Redesigned 19-organ & 20-pair Matrices | Swap Matrix + BLUEPRINT Z-heat + CATlas |
    # Unified External Normal (7/7) + Unified Cancer WGBS (AML+ENCODE) + Error-Regime Matrix |
    # Reliability Matrix + 39x39 Heatmap + 39-Track Panel-Scaling Swarm
    # =========================================================================
    f5, y = [], 2.2
    r, y = fit_row_flush([("a", "CROP:New_F5_ENTEx19_RichMatrix.pdf"),
                          ("b", "CROP:New_F5_WithinDonor_20Pair_RichMatrix.pdf")], y_mm=y, gutter=3.8)
    f5.extend(r); y += 2.8
    r, y = fit_row_flush([("c", "CROP:New_F5_CrossDonor_Swap_Matrix.pdf"),
                          ("d", "CROP:SI_BLUEPRINT_Zheat_d.pdf"),
                          ("e", "02_Fig2_Normal_Benchmark/F2_12_CATlas_MatchedTransfer_Paired.pdf")], y_mm=y, gutter=3.6)
    f5.extend(r); y += 2.8
    r, y = fit_row_flush([("f", "CROP:New_F5_External_Normal7_Clean.pdf"),
                          ("g", "CROP:New_F5_External_CancerWGBS_Editorial.pdf"),
                          ("h", "CROP:New_F5_ErrorRegimes_Heatmap.pdf")], y_mm=y, gutter=3.4)
    f5.extend(r); y += 2.8
    r, y = fit_row_flush([("i", "CROP:SI_Reliability_c.pdf"),
                          ("j", "02_Fig2_Normal_Benchmark/F2_11_39x39_Clustered_Heatmap.pdf"),
                          ("k", "CROP:New_F5_PanelScaling_39Swarm.pdf")], y_mm=y, gutter=3.6)
    f5.extend(r)
    render_brick("Fig5_v33_CrossDonor_Organs_Reliability", y + 2.0, f5)

    # =========================================================================
    # Fig. 6 (a-j, 10 ultra-dense panels / 38+ sub-facets):
    # Circos + PCA + Rich LOCO 6-Cancer Matrix | Nested Mosaic | 3x8 OOF Grid
    # =========================================================================
    f6, y = [], 2.2
    r, y = fit_row_flush([("a", "04_Fig4_PanCancer_Atlas/F4_01_23Cancer_404Donor_Circos.pdf"),
                          ("b", "04_Fig4_PanCancer_Atlas/F4_02_404Donor_Organ_PCA.pdf"),
                          ("c", "CROP:New_F6_LOCO_6Cancer_RichMatrix.pdf")], y_mm=y, gutter=3.6)
    f6.extend(r); y += 2.8
    r, y = fit_mosaic_left_vs_rows(
        ("d", "04_Fig4_PanCancer_Atlas/F4_10_23Cancer_Mirrored_Butterfly.pdf"),
        [
            ([("e", "04_Fig4_PanCancer_Atlas/F4_05_TumourPurity_Tertiles.pdf"),
              ("f", "04_Fig4_PanCancer_Atlas/F4_06_CopyNumber_GISTIC_FGA_Tertiles.pdf"),
              ("g", "CROP:SI_Fig5_WinRate_i.pdf")], 3.2),
            ([("h", "CROP:SI_Fig5_Purity6Facet_g.pdf"),
              ("i", "04_Fig4_PanCancer_Atlas/F4_08_CrossCancer_7x7_BubbleMatrix.pdf")], 3.4),
        ],
        y_mm=y, gutter_x=3.8, gutter_y=2.8,
    )
    f6.extend(r); y += 2.8
    r, y = fit_row_flush([("j", "04_Fig4_PanCancer_Atlas/F4_13_All23Cohorts_OOF_DensityGrid_3x8.pdf")], y_mm=y)
    f6.extend(r)
    render_brick("Fig6_v33_PanCancer_OOF_Atlas", y + 2.0, f6)

    # =========================================================================
    # Fig. 7 (a-j, 10 cohesive ultra-dense panels / 25+ sub-facets, 5 flush rows):
    # FOXA1 tracks/scatter + 8-driver heatmap | 2x4 8-driver grid | 5-driver cis strip |
    # 18-cohort DMC Rich Matrix + 39-type Deconvolution Waterfall |
    # CUP 5x5 Confusion+Posterior + Orthogonal RNA-seq Paired Repression + Stacked Neg-Gene Share
    # =========================================================================
    f7, y = [], 2.2
    r, y = fit_row_flush([("a", "04_Fig4_PanCancer_Atlas/F4_03_FOXA1_Subtype_Overlay_Wide.pdf"),
                          ("b", "CROP:SI_Fig7_FOXA1_Scatter_b.pdf"),
                          ("c", "04_Fig4_PanCancer_Atlas/F4_04_8Driver_Mirror_Heatmap.pdf")], y_mm=y, gutter=3.4)
    f7.extend(r); y += 2.6
    r, y = fit_row_flush([("d", "CROP:SI_Fig7_8Driver_Grid_i.pdf")], y_mm=y)
    f7.extend(r); y += 2.6
    r, y = fit_row_flush([("e", "CROP:SI_LongRange_5Drivers_ae.pdf")], y_mm=y)
    f7.extend(r); y += 2.8
    r, y = fit_row_flush([("f", "CROP:New_F7_18Cohort_DMC_RichMatrix.pdf"),
                          ("g", "CROP:New_F7_Deconv39_RichWaterfall.pdf")], y_mm=y, gutter=3.8)
    f7.extend(r); y += 2.8
    r, y = fit_row_flush([("h", "CROP:New_F7_CUP_Confusion_Raincloud_Editorial.pdf"),
                          ("i", "CROP:New_F7_RNAseq_SlopeArrow_Editorial.pdf"),
                          ("j", "CROP:New_F7_RNAseq_DonutGrid_Editorial.pdf")], y_mm=y, gutter=3.4)
    f7.extend(r)
    render_brick("Fig7_v33_Oncology_Loci_Downstream_RNAseq", y + 2.0, f7)

    # =========================================================================
    # Fig. 8 (a-h, 8 ultra-dense panels / 62+ sub-facets): Latent Rewiring + Coupling + 8-Ctx Dinuc Atlas
    # =========================================================================
    f8, y = [], 2.2
    r, y = fit_row_flush([("a", "05_Fig5_Latent_Coupling/F5_01_40Panel_UMAP_Shockwave.pdf")], y_mm=y)
    f8.extend(r); y += 2.8
    r, y = fit_row_flush([("b", "05_Fig5_Latent_Coupling/F5_02_Dinuc_Polarity_Summary_DotMatrix.pdf"),
                          ("c", "05_Fig5_Latent_Coupling/F5_03_HNF4A_Paired_ATAC_KO.pdf"),
                          ("d", "CROP:SI_HNF4A_Attn_d.pdf"),
                          ("e", "05_Fig5_Latent_Coupling/F5_04_Layer2_Attention_Decay.pdf")], y_mm=y, gutter=3.2)
    f8.extend(r); y += 2.8
    r, y = fit_mosaic_left_vs_rows(
        ("f", "06_Fig6_Steady_vs_Acute/F6_A_Compact8Ctx_DinucAtlas.pdf"),
        [
            ([("g", "06_Fig6_Steady_vs_Acute/F6_11_SteadyState_4Contrast_Grid.pdf")], 0.0),
            ([("h", "03_Fig3_Regulatory_Grammar/F3_06_ImmuneDeltaBeta_4Radars.pdf")], 0.0),
        ],
        y_mm=y, gutter_x=3.8, gutter_y=2.8,
    )
    f8.extend(r)
    render_brick("Fig8_v33_LatentRewiring_Coupling", y + 2.0, f8)

    print("\nALL 8 v33.0 HIGH-DENSITY SOLID-BRICK MAIN FIGURES ASSEMBLED!")


if __name__ == "__main__":
    main()
