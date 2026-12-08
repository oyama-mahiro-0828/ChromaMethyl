"""Assemble all 6 publication-ready 180 mm Main Figures (Fig. 1 - Fig. 6) from the verified
ChromaMethyl_AI_Panels_Kit standalone vector panels:
  - Pure-vector PDF (PyMuPDF show_pdf_page, keep_proportion=True, embedded Arial Bold panel letters)
  - Pure-vector multi-layer Illustrator SVG (named <g id="Panel_a_..."> + <g id="Panel_Labels">,
    prefixed internal defs/clipPath IDs so zero collisions)
  - 300-DPI preview PNG for independent visual QA
  - Exact layout_manifest_180mm.json + Adobe Illustrator CC 2018 ExtendScript (.jsx) generator

All coordinates are in exact millimeters on a 180.0 mm wide Nature Communications double-column canvas.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import fitz

ROOT = Path(r"e:\antigravity\melody")
KIT = ROOT / "bioRxiv_v4_AI" / "v27" / "ChromaMethyl_AI_Panels_Kit"
OUT = ROOT / "bioRxiv_v4_AI" / "v27" / "Assembled_Main_Figures_180mm"
ARIAL_BOLD = Path(r"C:\Windows\Fonts\arialbd.ttf")

MM2PT = 72.0 / 25.4
PT2MM = 25.4 / 72.0
CANVAS_W_MM = 180.0


@dataclass
class PanelPlacement:
    label: str           # e.g. "a", "b", "" (no label stamped if already baked in)
    rel_pdf: str         # relative to KIT
    x_mm: float
    y_mm: float
    w_mm: float
    h_mm: float
    label_dx_mm: float = -2.2
    label_dy_mm: float = 2.8


def get_natural_mm(rel_pdf: str) -> Tuple[float, float]:
    doc = fitz.open(KIT / rel_pdf)
    r = doc[0].rect
    doc.close()
    return r.width * PT2MM, r.height * PT2MM


def fit_row(
    items: List[Tuple[str, str]],
    y_mm: float,
    x_left_mm: float = 3.5,
    x_right_mm: float = 177.5,
    gutter_mm: float = 5.0,
    max_h_mm: Optional[float] = None,
    center_if_capped: bool = True,
) -> Tuple[List[PanelPlacement], float]:
    """Place a row of (label, rel_pdf) at identical height preserving exact natural aspect ratios."""
    ars = []
    for _, rel in items:
        w0, h0 = get_natural_mm(rel)
        ars.append(w0 / h0)
    n = len(items)
    avail_w = (x_right_mm - x_left_mm) - gutter_mm * (n - 1)
    h_row = avail_w / sum(ars)
    if max_h_mm is not None and h_row > max_h_mm:
        h_row = max_h_mm

    widths = [h_row * ar for ar in ars]
    total_w = sum(widths) + gutter_mm * (n - 1)
    x_cur = x_left_mm + ((x_right_mm - x_left_mm) - total_w) / 2.0 if center_if_capped else x_left_mm

    placements = []
    for (lbl, rel), w_p in zip(items, widths):
        placements.append(PanelPlacement(label=lbl, rel_pdf=rel, x_mm=x_cur, y_mm=y_mm, w_mm=w_p, h_mm=h_row))
        x_cur += w_p + gutter_mm
    return placements, y_mm + h_row


def fit_single_centered(
    label: str,
    rel_pdf: str,
    y_mm: float,
    target_w_mm: float,
    x_center_mm: float = 90.5,
    label_x_mm: Optional[float] = None,
) -> Tuple[PanelPlacement, float]:
    w0, h0 = get_natural_mm(rel_pdf)
    h_p = target_w_mm * (h0 / w0)
    x_p = x_center_mm - target_w_mm / 2.0
    dx = (label_x_mm - x_p) if label_x_mm is not None else -2.2
    p = PanelPlacement(label=label, rel_pdf=rel_pdf, x_mm=x_p, y_mm=y_mm, w_mm=target_w_mm, h_mm=h_p, label_dx_mm=dx)
    return p, y_mm + h_p


def build_specs() -> dict[str, Tuple[float, List[PanelPlacement]]]:
    specs: dict[str, Tuple[float, List[PanelPlacement]]] = {}

    # =========================================================================
    # Fig. 1: Architecture & Study Workflow (already contains crisp a/b labels)
    # =========================================================================
    p1, y1 = fit_single_centered("", "01_Fig1_Architecture/F1_00_Full_Architecture_and_Workflow.pdf", y_mm=1.0, target_w_mm=178.0, x_center_mm=90.0)
    specs["Fig1_Architecture_Workflow_180mm"] = (round(y1 + 1.0, 2), [p1])

    # =========================================================================
    # Fig. 2: 7-Model ChromaMethyl Normal Benchmark + 4-Holdout + MSE + Locus (a-e)
    # =========================================================================
    f2_list: List[PanelPlacement] = []
    y = 2.8
    # Row 1: a (7-Model ChromaMethyl Macro Bars) + b (4-Holdout Grouped Boxplot incl. chr5 clean)
    r1, y = fit_row(
        [("a", "02_Fig2_Normal_Benchmark/F2_15_7Model_chr89_ChromaMethyl_MacroBars.pdf"),
         ("b", "02_Fig2_Normal_Benchmark/F2_07_4Holdout_Grouped_Boxplot.pdf")],
        y_mm=y, x_left_mm=4.2, x_right_mm=178.0, gutter_mm=5.5,
    )
    f2_list.extend(r1)
    y += 4.2
    # Row 2: c (7-Model x 4-Lineage ChromaMethyl Polar Radars, full width 1:1!)
    p2c, y = fit_single_centered(
        "c", "02_Fig2_Normal_Benchmark/F2_16_7Model_chr89_ChromaMethyl_4Lineage_Radars.pdf",
        y_mm=y, target_w_mm=173.0, x_center_mm=91.0, label_x_mm=2.0,
    )
    f2_list.append(p2c)
    y += 4.2
    # Row 3: d (CATlas 19-pair internal matched transfer + negative controls!) + e (Wide Aorta-Endothel Locus)
    r3, y = fit_row(
        [("d", "02_Fig2_Normal_Benchmark/F2_12_CATlas_MatchedTransfer_Paired.pdf"),
         ("e", "02_Fig2_Normal_Benchmark/F2_10_AortaEndothel_Locus_Wide.pdf")],
        y_mm=y, x_left_mm=4.2, x_right_mm=178.0, gutter_mm=5.0,
    )
    f2_list.extend(r3)
    specs["Fig2_Normal_Atlas_180mm"] = (round(y + 2.5, 2), f2_list)

    # =========================================================================
    # Fig. 3: Regulatory Grammar, 72-TF Motifs & 8-Immune-Contrast Small-Multiples (a-e)
    # =========================================================================
    f3_list: List[PanelPlacement] = []
    y = 2.6
    r3_1, y = fit_row(
        [("a", "03_Fig3_Regulatory_Grammar/F3_01_Orthogonal_MSE_Sankey.pdf"),
         ("b", "03_Fig3_Regulatory_Grammar/F3_02_8Contrast_Element_DotMatrix.pdf")],
        y_mm=y, x_left_mm=4.2, x_right_mm=178.0, gutter_mm=5.5, max_h_mm=51.5,
    )
    f3_list.extend(r3_1)
    y += 3.2
    p3c, y = fit_single_centered(
        "c", "03_Fig3_Regulatory_Grammar/F3_03_5TF_Spatial_DistanceDecay.pdf",
        y_mm=y, target_w_mm=170.0, x_center_mm=91.0, label_x_mm=2.0,
    )
    f3_list.append(p3c)
    y += 3.2
    p3d, y = fit_single_centered(
        "d", "03_Fig3_Regulatory_Grammar/F3_04_39x36_TF_Motif_Heatmap.pdf",
        y_mm=y, target_w_mm=166.0, x_center_mm=91.0, label_x_mm=2.0,
    )
    f3_list.append(p3d)
    y += 3.4
    p3e, y = fit_single_centered(
        "e", "03_Fig3_Regulatory_Grammar/F3_08_8ImmuneContrasts_ScatterGrid.pdf",
        y_mm=y, target_w_mm=173.0, x_center_mm=91.0, label_x_mm=2.0,
    )
    f3_list.append(p3e)
    specs["Fig3_Regulatory_Grammar_180mm"] = (round(y + 2.4, 2), f3_list)

    # =========================================================================
    # Fig. 4: 404-Donor Pan-Cancer Atlas + Purity/CNV + 7x7 + All-23-Cohort OOF Grid (a-h)
    # =========================================================================
    f4_list: List[PanelPlacement] = []
    y = 2.6
    r4_1, y = fit_row(
        [("a", "04_Fig4_PanCancer_Atlas/F4_01_23Cancer_404Donor_Circos.pdf"),
         ("b", "04_Fig4_PanCancer_Atlas/F4_02_404Donor_Organ_PCA.pdf")],
        y_mm=y, x_left_mm=4.2, x_right_mm=178.0, gutter_mm=5.0, max_h_mm=71.0,
    )
    f4_list.extend(r4_1)
    y += 2.8
    r4_2, y = fit_row(
        [("c", "04_Fig4_PanCancer_Atlas/F4_03_FOXA1_Subtype_Overlay_Wide.pdf"),
         ("d", "04_Fig4_PanCancer_Atlas/F4_04_8Driver_Mirror_Heatmap.pdf")],
        y_mm=y, x_left_mm=4.2, x_right_mm=178.0, gutter_mm=4.8, max_h_mm=49.5,
    )
    f4_list.extend(r4_2)
    y += 3.0
    r4_3, y = fit_row(
        [("e", "04_Fig4_PanCancer_Atlas/F4_05_TumourPurity_Tertiles.pdf"),
         ("f", "04_Fig4_PanCancer_Atlas/F4_06_CopyNumber_GISTIC_FGA_Tertiles.pdf"),
         ("g", "04_Fig4_PanCancer_Atlas/F4_08_CrossCancer_7x7_BubbleMatrix.pdf")],
        y_mm=y, x_left_mm=4.2, x_right_mm=178.0, gutter_mm=4.5, max_h_mm=43.0,
    )
    f4_list.extend(r4_3)
    y += 3.0
    p4h, y = fit_single_centered(
        "h", "04_Fig4_PanCancer_Atlas/F4_13_All23Cohorts_OOF_DensityGrid_3x8.pdf",
        y_mm=y, target_w_mm=173.5, x_center_mm=91.0, label_x_mm=2.0,
    )
    f4_list.append(p4h)
    specs["Fig4_PanCancer_Atlas_180mm"] = (round(y + 2.4, 2), f4_list)

    # =========================================================================
    # Fig. 5: Clean 2-Row Layout (a-d):
    #   Row 1 (TOP):    a = 40-Panel Hierarchical UMAP Shockwave (old c!)
    #   Row 2 (BOTTOM): b + c + d = 3-across in exact requested order (old a -> old d -> old f):
    #                   8x8 Polarity Dot-Matrix | Paired HNF4A ATAC KO | Layer-2 Attention Decay
    #                   (dropped old b z(0) relaxation & old e sliding-band KO!)
    # =========================================================================
    f5_list: List[PanelPlacement] = []
    y = 2.6
    p5a, y = fit_single_centered(
        "a", "05_Fig5_Latent_Coupling/F5_01_40Panel_UMAP_Shockwave.pdf",
        y_mm=y, target_w_mm=170.0, x_center_mm=91.0, label_x_mm=2.0,
    )
    f5_list.append(p5a)
    y += 3.6
    r5_2, y = fit_row(
        [("b", "05_Fig5_Latent_Coupling/F5_02_Dinuc_Polarity_Summary_DotMatrix.pdf"),
         ("c", "05_Fig5_Latent_Coupling/F5_03_HNF4A_Paired_ATAC_KO.pdf"),
         ("d", "05_Fig5_Latent_Coupling/F5_04_Layer2_Attention_Decay.pdf")],
        y_mm=y, x_left_mm=4.2, x_right_mm=178.0, gutter_mm=4.8,
    )
    f5_list.extend(r5_2)
    specs["Fig5_Latent_Coupling_180mm"] = (round(y + 2.4, 2), f5_list)

    # =========================================================================
    # Fig. 6: MERGED ChromaMethyl-Style Mechanism & Boundary Composite (a-g, 180 x 198 mm)
    #   Drops old 7a (AML swap); replaces top-left with 8-context 2-bp occlusion atlas!
    #   Band 1 (Top asymmetric mosaic, ChromaMethyl Fig. 5 style, h = 95 mm):
    #     Left  (a, 105 x 95 mm): All 8 contexts 2-bp Dinucleotide Occlusion Atlas
    #     Right (65 x 95 mm):     b (2x2 steady-state contrast scatter, 65 x 53 mm) stacked above
    #                             f (PyMOL CTCF 5T0U) + g (PyMOL SPI1 1PUE) side-by-side (65 x 38 mm)
    #   Band 2 (Middle full-width, c, 172 x 54 mm): Fixed 24-h CTCF-AID 3-panel audit
    #   Band 3 (Bottom full-width, d + e, 84.5 x 41 mm each): CTCF (+0.71) & SPI1 (-0.53) variants
    # =========================================================================
    f6_list: List[PanelPlacement] = []
    y_top = 2.4
    # Band 1 Left: a (105 x 95 mm)
    p6a = PanelPlacement(
        label="a",
        rel_pdf="06_Fig6_Steady_vs_Acute/F6_A_Compact8Ctx_DinucAtlas.pdf",
        x_mm=3.8, y_mm=y_top, w_mm=105.0, h_mm=95.0,
        label_dx_mm=-2.4, label_dy_mm=2.8,
    )
    f6_list.append(p6a)

    # Band 1 Right-Top: b (2x2 steady-state 4-contrast grid, 65.5 x 53.2 mm)
    wb0, hb0 = get_natural_mm("06_Fig6_Steady_vs_Acute/F6_11_SteadyState_4Contrast_Grid.pdf")
    w6b = 65.5
    h6b = w6b * (hb0 / wb0)
    x_right_col = 112.5
    p6b = PanelPlacement(
        label="b",
        rel_pdf="06_Fig6_Steady_vs_Acute/F6_11_SteadyState_4Contrast_Grid.pdf",
        x_mm=x_right_col, y_mm=y_top, w_mm=w6b, h_mm=h6b,
        label_dx_mm=-2.2, label_dy_mm=2.8,
    )
    f6_list.append(p6b)

    # Band 1 Right-Bottom: f + g (PyMOL CTCF 5T0U & SPI1 1PUE anchored cleanly flush with Panel a bottom!)
    y_fg = y_top + h6b + 3.2
    h_fg_avail = (y_top + 95.0) - y_fg
    r6_fg, y_fg_end = fit_row(
        [("f", "06_Fig6_Steady_vs_Acute/F6_07_PyMOL_CTCF_5T0U.pdf"),
         ("g", "06_Fig6_Steady_vs_Acute/F6_08_PyMOL_SPI1_1PUE.pdf")],
        y_mm=y_fg, x_left_mm=x_right_col, x_right_mm=178.0, gutter_mm=3.0, max_h_mm=h_fg_avail,
    )
    dy_fg = max(0.0, (y_top + 92.6) - y_fg_end)
    for pl_fg in r6_fg:
        pl_fg.y_mm += dy_fg
        pl_fg.label_dx_mm = -1.8
        pl_fg.label_dy_mm = 2.6
    f6_list.extend(r6_fg)

    # Band 2 (Middle full-width): c (Experimental ENCODE TF ChIP-seq validation, 172 x 57 mm)
    y = y_top + 95.0 + 3.0
    p6c, y = fit_single_centered(
        "c", "06_Fig6_Steady_vs_Acute/F6_02_ENCODE_TFChIP_Validation_Compact.pdf",
        y_mm=y, target_w_mm=172.0, x_center_mm=91.0, label_x_mm=2.0,
    )
    f6_list.append(p6c)

    # Band 3 (Bottom full-width): d + e (CTCF + SPI1 compact smooth variants + IG logos side-by-side)
    y += 2.8
    r6_de, y = fit_row(
        [("d", "06_Fig6_Steady_vs_Acute/F6_03_CTCF_Variant_Compact.pdf"),
         ("e", "06_Fig6_Steady_vs_Acute/F6_04_SPI1_Variant_Compact.pdf")],
        y_mm=y, x_left_mm=4.2, x_right_mm=178.0, gutter_mm=4.8,
    )
    f6_list.extend(r6_de)
    specs["Fig6_Mechanism_Boundary_180mm"] = (round(y + 2.2, 2), f6_list)

    return specs


def assemble_pdf(stem: str, h_mm: float, placements: List[PanelPlacement]) -> None:
    doc = fitz.open()
    page = doc.new_page(width=CANVAS_W_MM * MM2PT, height=h_mm * MM2PT)

    # White background rect
    page.draw_rect(page.rect, color=None, fill=(1, 1, 1))

    # Embed Arial Bold TrueType for live editable panel labels
    has_arial = ARIAL_BOLD.exists()
    if has_arial:
        page.insert_font(fontname="ArialBold", fontfile=str(ARIAL_BOLD))

    for pl in placements:
        src = fitz.open(KIT / pl.rel_pdf)
        rect = fitz.Rect(
            pl.x_mm * MM2PT,
            pl.y_mm * MM2PT,
            (pl.x_mm + pl.w_mm) * MM2PT,
            (pl.y_mm + pl.h_mm) * MM2PT,
        )
        page.show_pdf_page(rect, src, 0, keep_proportion=True)
        src.close()

        if pl.label:
            lx = max(1.2, pl.x_mm + pl.label_dx_mm) * MM2PT
            ly = (pl.y_mm + pl.label_dy_mm) * MM2PT
            page.insert_text(
                fitz.Point(lx, ly),
                pl.label,
                fontsize=9.5,
                fontname="ArialBold" if has_arial else "hebo",
                color=(0.06, 0.09, 0.16),
            )

    pdf_path = OUT / f"{stem}.pdf"
    doc.save(pdf_path, garbage=4, deflate=True)
    # 300-DPI preview PNG
    png_dir = OUT / "_preview_png"
    png_dir.mkdir(parents=True, exist_ok=True)
    pix = page.get_pixmap(dpi=300)
    pix.save(str(png_dir / f"{stem}_preview.png"))
    doc.close()


def _prefix_svg_ids(svg_body: str, prefix: str) -> str:
    """Namespace all id='...' and url(#...) / xlink:href='#...' references inside an embedded SVG."""
    ids = set(re.findall(r'\bid="([^"]+)"', svg_body))
    if not ids:
        return svg_body
    # Sort longest first to prevent partial prefix collisions
    for oid in sorted(ids, key=len, reverse=True):
        nid = f"{prefix}_{oid}"
        svg_body = svg_body.replace(f'id="{oid}"', f'id="{nid}"')
        svg_body = svg_body.replace(f"url(#{oid})", f"url(#{nid})")
        svg_body = svg_body.replace(f'href="#{oid}"', f'href="#{nid}"')
    return svg_body


def assemble_layered_svg(stem: str, h_mm: float, placements: List[PanelPlacement]) -> None:
    """Create a pure-vector multi-layer Illustrator-friendly SVG with named <g id='Panel_...'> groups."""
    w_pt = CANVAS_W_MM * MM2PT
    h_pt = h_mm * MM2PT
    parts = [
        '<?xml version="1.0" encoding="utf-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{CANVAS_W_MM:.2f}mm" height="{h_mm:.2f}mm" viewBox="0 0 {w_pt:.2f} {h_pt:.2f}">',
        f'  <rect id="Canvas_Background" x="0" y="0" width="{w_pt:.2f}" height="{h_pt:.2f}" fill="#FFFFFF"/>',
    ]

    for idx, pl in enumerate(placements):
        svg_src = (KIT / pl.rel_pdf).with_suffix(".svg")
        raw = svg_src.read_text(encoding="utf-8", errors="replace")
        # Strip XML header and DOCTYPE
        raw = re.sub(r"<\?xml[^>]*\?>", "", raw)
        raw = re.sub(r"<!DOCTYPE[^>]*>", "", raw, flags=re.S).strip()

        # Extract inner viewBox or width/height of source SVG
        m_tag = re.search(r"<svg([^>]*)>", raw, flags=re.S)
        attrs = m_tag.group(1) if m_tag else ""
        m_vb = re.search(r'viewBox="([^"]+)"', attrs)
        if m_vb:
            vb = m_vb.group(1)
        else:
            w0, h0 = get_natural_mm(pl.rel_pdf)
            vb = f"0 0 {w0 * MM2PT:.2f} {h0 * MM2PT:.2f}"

        inner = raw[m_tag.end():] if m_tag else raw
        end_idx = inner.rfind("</svg>")
        if end_idx != -1:
            inner = inner[:end_idx]

        prefix = f"p{idx}_{pl.label or 'full'}"
        inner = _prefix_svg_ids(inner, prefix)

        grp_id = f"Panel_{pl.label}_{Path(pl.rel_pdf).stem}" if pl.label else f"Panel_Full_{Path(pl.rel_pdf).stem}"
        x_pt, y_pt = pl.x_mm * MM2PT, pl.y_mm * MM2PT
        wp_pt, hp_pt = pl.w_mm * MM2PT, pl.h_mm * MM2PT
        parts.append(f'  <g id="{grp_id}">')
        parts.append(f'    <svg x="{x_pt:.2f}" y="{y_pt:.2f}" width="{wp_pt:.2f}" height="{hp_pt:.2f}" viewBox="{vb}" overflow="visible">')
        parts.append(inner)
        parts.append("    </svg>")
        parts.append("  </g>")

    # Dedicated top layer for editable panel letters a, b, c...
    labeled = [pl for pl in placements if pl.label]
    if labeled:
        parts.append('  <g id="Layer_Panel_Labels">')
        for pl in labeled:
            lx = max(1.2, pl.x_mm + pl.label_dx_mm) * MM2PT
            ly = (pl.y_mm + pl.label_dy_mm) * MM2PT
            parts.append(
                f'    <text x="{lx:.2f}" y="{ly:.2f}" font-family="Arial" font-weight="bold" '
                f'font-size="9.5" fill="#0F172A">{pl.label}</text>'
            )
        parts.append("  </g>")

    parts.append("</svg>")
    (OUT / f"{stem}.svg").write_text("\n".join(parts), encoding="utf-8")


def write_illustrator_jsx(manifest: dict) -> None:
    """Write an Adobe Illustrator CC 2018+ ExtendScript that builds native multi-layer .ai files."""
    jsx = r'''// ChromaMethyl 6 Main Figures (180 mm) - Native Multi-Layer Adobe Illustrator Builder
// Compatible with Adobe Illustrator CC 2018+
#target illustrator

(function () {
    var prevLevel = app.userInteractionLevel;
    app.userInteractionLevel = UserInteractionLevel.DONTDISPLAYALERTS;
    try {
        var MM2PT = 72.0 / 25.4;
        var outDir = File($.fileName).parent;
        var aiDir = new Folder(outDir.fsName + "/Native_AI");
        if (!aiDir.exists) aiDir.create();

        var manifestFile = new File(outDir.fsName + "/layout_manifest_180mm.json");
        manifestFile.encoding = "UTF-8";
        manifestFile.open("r");
        var raw = manifestFile.read();
        manifestFile.close();
        var data = eval("(" + raw + ")");

        // Auto-resolve sibling ChromaMethyl_AI_Panels_Kit if run from Desktop, else fallback to workspace kit_root
        var siblingKit = new Folder(outDir.parent.fsName + "/ChromaMethyl_AI_Panels_Kit");
        var kitRoot = siblingKit.exists ? siblingKit.fsName.replace(/\\/g, "/") : data.kit_root;
        var figures = data.figures;

        for (var fi = 0; fi < figures.length; fi++) {
            var fg = figures[fi];
            var wPt = fg.width_mm * MM2PT;
            var hPt = fg.height_mm * MM2PT;

            var preset = new DocumentPreset();
            preset.units = RulerUnits.Millimeters;
            preset.width = wPt;
            preset.height = hPt;
            preset.colorMode = DocumentColorSpace.RGB;
            var doc = app.documents.addDocument(DocumentColorSpace.RGB, preset);
            doc.artboards[0].artboardRect = [0, hPt, wPt, 0];

            // Default layer -> Background
            var bgLayer = doc.layers[0];
            bgLayer.name = "Background";
            var bgRect = bgLayer.pathItems.rectangle(hPt, 0, wPt, hPt);
            bgRect.stroked = false;
            var whiteCol = new RGBColor();
            whiteCol.red = 255; whiteCol.green = 255; whiteCol.blue = 255;
            bgRect.fillColor = whiteCol;

            // Place each standalone panel PDF onto its own named layer
            for (var pi = 0; pi < fg.panels.length; pi++) {
                var pl = fg.panels[pi];
                var lyr = doc.layers.add();
                lyr.name = (pl.label ? ("Panel_" + pl.label + "_") : "Panel_") + pl.stem;
                var pdfFile = new File(kitRoot + "/" + pl.rel_pdf);
                var item = lyr.placedItems.add();
                item.file = pdfFile;
                // Maintain exact aspect & target bounding box (Illustrator Y goes up from bottom 0..hPt)
                item.width = pl.w_mm * MM2PT;
                item.height = pl.h_mm * MM2PT;
                item.position = [pl.x_mm * MM2PT, hPt - pl.y_mm * MM2PT];
                try { item.embed(); } catch (eEmbed) {}
            }

            // Dedicated top layer for native editable Arial Bold 9.5pt panel labels
            var lblLayer = doc.layers.add();
            lblLayer.name = "Panel_Labels_abc";
            var inkCol = new RGBColor();
            inkCol.red = 15; inkCol.green = 23; inkCol.blue = 42;
            var boldFont = null;
            try { boldFont = app.textFonts.getByName("Arial-BoldMT"); } catch (eF) {}

            for (var pi2 = 0; pi2 < fg.panels.length; pi2++) {
                var pl2 = fg.panels[pi2];
                if (!pl2.label) continue;
                var tf = lblLayer.textFrames.add();
                tf.contents = pl2.label;
                var lx = Math.max(1.2, pl2.x_mm + pl2.label_dx_mm) * MM2PT;
                var ly = hPt - (pl2.y_mm - 0.2) * MM2PT;
                tf.position = [lx, ly];
                var ca = tf.textRange.characterAttributes;
                ca.size = 9.5;
                ca.fillColor = inkCol;
                if (boldFont) ca.textFont = boldFont;
            }

            var aiFile = new File(aiDir.fsName + "/" + fg.name + ".ai");
            var opts = new IllustratorSaveOptions();
            opts.compatibility = Compatibility.ILLUSTRATOR17;
            opts.pdfCompatible = true;
            opts.embedICCProfile = true;
            opts.compressed = true;
            doc.saveAs(aiFile, opts);
            doc.close(SaveOptions.DONOTSAVECHANGES);
        }

        var doneFile = new File(aiDir.fsName + "/_JSX_DONE.txt");
        doneFile.open("w");
        doneFile.write("OK " + figures.length + " native .ai files saved.\n");
        doneFile.close();
    } catch (err) {
        var errFile = new File("e:/antigravity/melody/bioRxiv_v4_AI/v27/Assembled_Main_Figures_180mm/_JSX_ERROR.txt");
        errFile.open("w");
        errFile.write("ERROR: " + err.toString() + " (line " + err.line + ")\n");
        errFile.close();
    } finally {
        app.userInteractionLevel = prevLevel;
    }
})();
'''
    (OUT / "build_native_ai_files.jsx").write_text(jsx, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    specs = build_specs()
    manifest = {
        "canvas_width_mm": CANVAS_W_MM,
        "kit_root": str(KIT).replace("\\", "/"),
        "figures": [],
    }
    print("=== Assembling All 6 Pure-Vector 180 mm Main Figures ===")
    for stem, (h_mm, placements) in specs.items():
        assemble_pdf(stem, h_mm, placements)
        assemble_layered_svg(stem, h_mm, placements)
        fig_entry = {
            "name": stem,
            "width_mm": CANVAS_W_MM,
            "height_mm": h_mm,
            "panels": [],
        }
        scales = []
        for pl in placements:
            w0, _ = get_natural_mm(pl.rel_pdf)
            sc = pl.w_mm / w0
            scales.append(f"{pl.label or 'full'}:{sc:.2f}x")
            fig_entry["panels"].append({
                "label": pl.label,
                "stem": Path(pl.rel_pdf).stem,
                "rel_pdf": pl.rel_pdf,
                "x_mm": round(pl.x_mm, 2),
                "y_mm": round(pl.y_mm, 2),
                "w_mm": round(pl.w_mm, 2),
                "h_mm": round(pl.h_mm, 2),
                "label_dx_mm": pl.label_dx_mm,
                "label_dy_mm": pl.label_dy_mm,
                "scale": round(sc, 3),
            })
        manifest["figures"].append(fig_entry)
        print(f"  [OK] {stem:34s} | {CANVAS_W_MM:.0f} x {h_mm:5.1f} mm | {len(placements)} panels | scales: {', '.join(scales)}")

    (OUT / "layout_manifest_180mm.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_illustrator_jsx(manifest)
    print(f"=== DONE -> {OUT} ===")


if __name__ == "__main__":
    main()
