#!/usr/bin/env python3
"""Export every individual subpanel of all 8 Main Figures as a clean, standalone,
tightly cropped, 100% editable vector PDF (Type0 TrueType text, pure-vector heatmaps,
zero neighbor bleed, zero hidden clipped objects in Adobe Illustrator).

Output directory:
  e:\\antigravity\\melody\\figures_pub\\main_panels_pdf\\
    Fig01\\  (3 PDFs: a, b, c)
    Fig02\\  (4 full-row PDFs A-D + subpanels/ 20 individual macro & radar PDFs)
    Fig03\\  (10 PDFs: A-J)
    Fig04\\  (10 PDFs: a-j)
    Fig05\\  (5 PDFs: A-E)
    Fig06\\  (10 PDFs: a-j)
    Fig07\\  (8 per-cohort 5-stage PDFs + 5 per-stage 8-cohort PDFs)
    Fig08\\  (11 PDFs: a-k)
"""
from __future__ import annotations

import importlib
import sys
import warnings
from pathlib import Path

import fitz
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np

sys.path.insert(0, r"e:\antigravity\melody\figures_pub")
import figstyle_pub  # noqa: E402

OUT_ROOT = Path(r"e:\antigravity\melody\figures_pub\main_panels_pdf")


def _union_tight_bbox_in(fig: plt.Figure, artists: list, pad_in: float = 0.065) -> Bbox:
    """Compute exact tight ink bounding box (in inches) strictly across the given visible artists."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.dpi_scale_trans.inverted()
    boxes = []
    for art in artists:
        if art is None or not art.get_visible():
            continue
        try:
            bb = art.get_tightbbox(renderer)
        except Exception:
            bb = None
        if bb is not None and np.all(np.isfinite([bb.x0, bb.y0, bb.x1, bb.y1])) and bb.width > 0 and bb.height > 0:
            boxes.append(bb.transformed(inv))
    assert boxes, "No visible artists produced a finite tight bbox!"
    u = Bbox.union(boxes)
    return Bbox.from_extents(u.x0 - pad_in, u.y0 - pad_in, u.x1 + pad_in, u.y1 + pad_in)


def _export_isolated(
    fig: plt.Figure,
    out_pdf: Path,
    keep_axes: list[int],
    keep_texts: list[int] | None = None,
    keep_legs: list[int] | None = None,
    extra_visible_artists: list | None = None,
    pad_in: float = 0.075,
) -> Path:
    """Hide every artist not belonging to this subpanel, compute exact tight bbox, and export pure-vector PDF."""
    keep_ax_set = set(keep_axes)
    keep_txt_set = set(keep_texts or [])
    keep_leg_set = set(keep_legs or [])
    extras = list(extra_visible_artists or [])

    # Snapshot original visibility
    orig_ax = [a.get_visible() for a in fig.axes]
    orig_txt = [t.get_visible() for t in fig.texts]
    orig_leg = [l.get_visible() for l in fig.legends]
    orig_pat = [p.get_visible() for p in fig.patches]

    try:
        vis_artists = []
        for i, a in enumerate(fig.axes):
            v = i in keep_ax_set
            a.set_visible(v)
            if v:
                vis_artists.append(a)
        for i, t in enumerate(fig.texts):
            v = i in keep_txt_set
            t.set_visible(v)
            if v:
                vis_artists.append(t)
        for i, l in enumerate(fig.legends):
            v = i in keep_leg_set
            l.set_visible(v)
            if v:
                vis_artists.append(l)
        for p in fig.patches:
            p.set_visible(False)
        for e in extras:
            e.set_visible(True)
            vis_artists.append(e)

        bbox = _union_tight_bbox_in(fig, vis_artists, pad_in=pad_in)
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            out_pdf,
            format="pdf",
            bbox_inches=bbox,
            facecolor="white",
            edgecolor="none",
        )
        return out_pdf
    finally:
        for a, v in zip(fig.axes, orig_ax):
            a.set_visible(v)
        for t, v in zip(fig.texts, orig_txt):
            t.set_visible(v)
        for l, v in zip(fig.legends, orig_leg):
            l.set_visible(v)
        for p, v in zip(fig.patches, orig_pat):
            p.set_visible(v)


def _clone_legend_handles(leg) -> tuple[list, list[str]]:
    handles = list(getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", []))
    labels = [t.get_text() for t in leg.get_texts()]
    return handles, labels


def _export_fig01(fig: plt.Figure, out_dir: Path) -> list[Path]:
    """Fig. 1 draws panels a, b, c on full-page data canvas ax[0] (0..16 x 0..10.4) + ax[1] (PyMOL 1KX5).
    Filter child artists inside ax[0] strictly by data-space bounding box so each exported PDF has
    ZERO hidden neighbor geometry in Adobe Illustrator.
    """
    ax = fig.axes[0]
    ax_nuc = fig.axes[1] if len(fig.axes) > 1 else None
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_data = ax.transData.inverted()

    # Collect all direct drawable children inside ax[0]
    children = list(ax.patches) + list(ax.lines) + list(ax.collections) + list(ax.texts)
    child_boxes = []
    for ch in children:
        try:
            # For scatter PathCollections, read exact data bounds from offsets directly
            if hasattr(ch, "get_offsets"):
                offs = np.asarray(ch.get_offsets(), dtype=float)
                if offs.ndim == 2 and len(offs) > 0 and np.all(np.isfinite(offs)):
                    child_boxes.append((float(offs[:, 0].min()), float(offs[:, 1].min()),
                                        float(offs[:, 0].max()), float(offs[:, 1].max())))
                    continue
            bb_px = ch.get_window_extent(renderer)
            if bb_px is None or bb_px.width < 0 or bb_px.height < 0:
                child_boxes.append(None)
                continue
            bb_d = bb_px.transformed(inv_data)
            child_boxes.append((bb_d.x0, bb_d.y0, bb_d.x1, bb_d.y1))
        except Exception:
            child_boxes.append(None)

    orig_vis = [ch.get_visible() for ch in children]
    written: list[Path] = []

    def _export_box(fname: str, x_lo: float, x_hi: float, y_lo: float, y_hi: float, show_nuc: bool, add_b_legend: bool = False):
        temp_artists = []
        moved_texts = []
        try:
            kept = []
            for ch, bb in zip(children, child_boxes):
                if bb is None:
                    ch.set_visible(False)
                    continue
                cx = 0.5 * (bb[0] + bb[2])
                cy = 0.5 * (bb[1] + bb[3])
                in_box = (x_lo <= cx <= x_hi) and (y_lo <= cy <= y_hi)
                # Exclude horizontal cross-column arrows bridging Panel b -> Panel c (Panel b zones end at 11.22)
                if fname.startswith("Fig01_b") and bb[2] > 11.25:
                    in_box = False
                if fname.startswith("Fig01_c") and bb[0] < 11.35:
                    in_box = False
                # Strip Panel b's Trainable/Frozen legend sitting above Panel c (retain 'c' label at x=11.46)
                if fname.startswith("Fig01_c") and cy > 4.20 and cx > 11.90:
                    in_box = False
                ch.set_visible(in_box)
                if in_box:
                    kept.append(ch)
                    # Left-align Panel b tier title cleanly so Trainable/Frozen badges fit at top-right with zero overlap
                    if add_b_legend and hasattr(ch, "get_text") and "Unified Normal-to-Cancer" in ch.get_text():
                        moved_texts.append((ch, ch.get_position(), ch.get_ha()))
                        ch.set_position((0.72, ch.get_position()[1]))
                        ch.set_ha("left")
            if ax_nuc is not None:
                ax_nuc.set_visible(show_nuc)

            # For Panel b standalone, add a compact Trainable / Frozen legend at top-right of Panel b
            if add_b_legend:
                from matplotlib.patches import Ellipse
                kx = ((16.0 - 0.0) / fig.get_figwidth()) / ((10.4 - 0.0) / fig.get_figheight())
                for bx, lbl, kind in [(8.75, "Trainable", "train"), (10.15, "Frozen", "frozen")]:
                    ry = 0.086
                    rx = ry * kx
                    if kind == "train":
                        e1 = ax.add_patch(Ellipse((bx, 4.35), 2.15 * rx, 2.15 * ry, fc="#FDEAE8", ec="#D94136", lw=0.62, zorder=8))
                        e2 = ax.add_patch(Ellipse((bx, 4.35), 1.05 * rx, 1.05 * ry, fc="#D94136", ec="none", zorder=8.2))
                        temp_artists.extend([e1, e2])
                    else:
                        e1 = ax.add_patch(Ellipse((bx, 4.35), 2.15 * rx, 2.15 * ry, fc="#E8F3FC", ec="#2F7EC2", lw=0.62, zorder=8))
                        temp_artists.append(e1)
                        for deg in (0, 60, 120):
                            rad = np.deg2rad(deg)
                            dx, dy = np.cos(rad) * rx * 0.72, np.sin(rad) * ry * 0.72
                            ln, = ax.plot([bx - dx, bx + dx], [4.35 - dy, 4.35 + dy], color="#2F7EC2", lw=0.68, zorder=8.2)
                            temp_artists.append(ln)
                    tt = ax.text(bx + 0.18, 4.35, lbl, fontsize=4.9, color="#1E2329", va="center", ha="left", zorder=8.2)
                    temp_artists.append(tt)

            fig.canvas.draw()
            r = fig.canvas.get_renderer()
            inv_in = fig.dpi_scale_trans.inverted()
            # Compute tight bbox directly over kept visible children (+ ax_nuc if shown)
            boxes = []
            for ch in kept + temp_artists:
                try:
                    bb_p = ch.get_window_extent(r)
                    if bb_p is not None and bb_p.width > 0 and bb_p.height > 0:
                        boxes.append(bb_p.transformed(inv_in))
                except Exception:
                    pass
            if show_nuc and ax_nuc is not None:
                bb_n = ax_nuc.get_tightbbox(r)
                if bb_n is not None:
                    boxes.append(bb_n.transformed(inv_in))
            u = Bbox.union(boxes)
            pad = 0.08
            crop_bb = Bbox.from_extents(u.x0 - pad, u.y0 - pad, u.x1 + pad, u.y1 + pad)
            out_p = out_dir / fname
            out_p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_p, format="pdf", bbox_inches=crop_bb, facecolor="white", edgecolor="none")
            written.append(out_p)
        finally:
            for ch, pos, ha in moved_texts:
                ch.set_position(pos)
                ch.set_ha(ha)
            for ta in temp_artists:
                ta.remove()
            for ch, v in zip(children, orig_vis):
                ch.set_visible(v)
            if ax_nuc is not None:
                ax_nuc.set_visible(True)

    _export_box("Fig01_a_Architecture.pdf", 0.0, 16.0, 4.58, 10.40, show_nuc=True, add_b_legend=False)
    _export_box("Fig01_b_Transfer_Deployment.pdf", 0.0, 11.42, 0.0, 4.58, show_nuc=False, add_b_legend=True)
    _export_box("Fig01_c_Mechanistic_Readouts.pdf", 11.35, 16.0, 0.0, 4.58, show_nuc=False, add_b_legend=False)
    return written


def _export_fig02(fig: plt.Figure, out_dir: Path) -> list[Path]:
    """Fig. 2 (20-panel benchmark suite): export 4 complete row PDFs (A-D) AND 20 individual subplot PDFs."""
    written: list[Path] = []
    rows_meta = [
        ("A", "chr89_SOTA",       0, [0, 1], 0, ["Macro", "Blood_Immune", "Epithelial", "Endothelial", "Mesenchymal_Neural"]),
        ("B", "chr10_Ablation",   5, [2, 3], 1, ["Macro", "Blood_Immune", "Epithelial", "Endothelial", "Mesenchymal_Neural"]),
        ("C", "Chromatin_States", 10, [4, 5], 2, ["Macro", "ActiveEnh_K27ac", "Open_ATAC", "Poised_K4me1", "Polycomb_K27me3"]),
        ("D", "Immune_Contrasts", 15, [6, 7], 3, ["Macro", "B_vs_Mono", "T_vs_Mono", "Gran_vs_Mono", "NK_vs_Mono"]),
    ]
    sub_dir = out_dir / "subpanels"
    for rlet, rtag, ax0, txts, leg_i, sub_names in rows_meta:
        # 1. Full row PDF (macro + 4 radars + row label + legend)
        written.append(_export_isolated(
            fig, out_dir / f"Fig02_{rlet}_{rtag}_row.pdf",
            keep_axes=list(range(ax0, ax0 + 5)), keep_texts=txts, keep_legs=[leg_i], pad_in=0.075,
        ))
        # 2. Individual 5 subplot PDFs (each carrying a compact top legend positioned cleanly above that subplot!)
        handles, labels = _clone_legend_handles(fig.legends[leg_i])
        for si, sname in enumerate(sub_names):
            ai = ax0 + si
            bb = fig.axes[ai].get_position()
            # Place a clean compact legend centered above the single subplot
            tleg = fig.legend(
                handles=handles, labels=labels, loc="lower center",
                bbox_to_anchor=(bb.x0 + bb.width * 0.50, bb.y1 + (0.028 if si > 0 else 0.022)),
                ncol=2 if len(labels) == 4 else len(labels),
                frameon=False, fontsize=5.2, handlelength=1.1, columnspacing=0.65, handletextpad=0.25,
            )
            try:
                written.append(_export_isolated(
                    fig, sub_dir / f"Fig02_{rlet}{si+1}_{sname}.pdf",
                    keep_axes=[ai], keep_texts=[], keep_legs=[], extra_visible_artists=[tleg], pad_in=0.075,
                ))
            finally:
                tleg.remove()
    return written


def _export_fig03(fig: plt.Figure, out_dir: Path) -> list[Path]:
    """Fig. 3 (10-panel Multi-Hierarchy Benchmark, A-J)."""
    written: list[Path] = []
    handles0, labels0 = _clone_legend_handles(fig.legends[0])
    # Panels A and B each get a compact top-centered legend so there is zero wide blank gap
    for tag, ai, ti in [("A_AUC_Swarms", 0, 0), ("B_Spearman_Swarms", 1, 1)]:
        bb = fig.axes[ai].get_position()
        tleg = fig.legend(
            handles=handles0, labels=labels0, loc="lower center",
            bbox_to_anchor=(bb.x0 + bb.width * 0.50, bb.y1 + 0.012),
            ncol=3, frameon=False, fontsize=5.4, handlelength=1.1, columnspacing=0.75, handletextpad=0.30,
        )
        try:
            written.append(_export_isolated(
                fig, out_dir / f"Fig03_{tag}.pdf",
                keep_axes=[ai], keep_texts=[ti], keep_legs=[], extra_visible_artists=[tleg], pad_in=0.075,
            ))
        finally:
            tleg.remove()

    # Panel C: mirrored 23-cancer butterfly (ax 2, 3 + 23 cohort texts txt[2..24] + 'C' txt[25] + leg[1])
    written.append(_export_isolated(
        fig, out_dir / "Fig03_C_23Cancers_Butterfly.pdf",
        keep_axes=[2, 3], keep_texts=list(range(2, 26)), keep_legs=[1], pad_in=0.075,
    ))
    specs = [
        ("D_ROC_Curve",               [4],      [26]),
        ("E_PR_Curve",                [5],      [27]),
        ("F_MethylationState_MSE",    [6],      [28]),
        ("G_CellType_AUC_Trajectory", [7, 8],   [29]),
        ("H_Mark_Ablation_MAE",       [9],      [30]),
        ("I_Panel_Breadth_MAE",       [10],     [31]),
        ("J_ChromatinState_MAE",      [11, 12], [32]),
    ]
    for tag, axs, txts in specs:
        written.append(_export_isolated(fig, out_dir / f"Fig03_{tag}.pdf", keep_axes=axs, keep_texts=txts, pad_in=0.075))
    return written


def _export_fig04(fig: plt.Figure, out_dir: Path) -> list[Path]:
    """Fig. 4 (10-panel Regulatory Motif & ENCODE ChIP-seq Attribution, a-j)."""
    specs = [
        ("a_MSE_Sankey",              [0],                    [0]),
        ("b_8x4_Enhancer_OR_Matrix",  [1, 2],                 [1]),
        ("c_JASPAR_Motif_Heatmap",    [3, 4],                 [2]),
        ("d_BMono_Motif_Polarity",    [5],                    [3]),
        ("e_ENCODE_ChIP_BMono",       [6],                    [4]),
        ("f_ENCODE_ChIP_Heatmap",     [7, 8],                 [5]),
        ("g_Ambiguity_Rescue_Harm",   [9],                    [6]),
        ("h_ChIP_Hypo_vs_Hyper_OR",   [10],                   [7]),
        ("i_ChromatinState_Rings",    [11, 12],               [8]),
        ("j_8Contrasts_DeltaBeta",    list(range(13, 21)),    [9]),
    ]
    return [_export_isolated(fig, out_dir / f"Fig04_{tag}.pdf", keep_axes=axs, keep_texts=txts, pad_in=0.075)
            for tag, axs, txts in specs]


def _export_fig05(fig: plt.Figure, out_dir: Path) -> list[Path]:
    """Fig. 5 (5-panel In Silico TF Motif Grammar Atlas, A-E)."""
    specs = [
        ("A_Protocol_Schematic",      [0],              [0], []),
        ("B_Strength_vs_Specificity", [1],              [1], []),
        ("C_ChromatinState_Violins",  [2],              [2], []),
        ("D_Spatial_Distance_Curves", [3, 4, 5, 6, 7],  [3], [0]),
        ("E_39x72_Grammar_Heatmap",   [8, 9, 10, 11, 12], [4], [1]),
    ]
    return [_export_isolated(fig, out_dir / f"Fig05_{tag}.pdf", keep_axes=axs, keep_texts=txts, keep_legs=legs, pad_in=0.075)
            for tag, axs, txts, legs in specs]


def _export_fig06(fig: plt.Figure, out_dir: Path) -> list[Path]:
    """Fig. 6 (10-panel Pan-Cancer 23-Cohort Completion, a-j)."""
    specs = [
        ("a_23Cancers_Parity",         [0],                  [0]),
        ("b_54Patients_Slopegraph",    [1],                  [1]),
        ("c_ChromatinClass_DeltaMSE",  [2],                  [2]),
        ("d_169Patients_Joint_KDE",    [3, 4, 5],            [3]),
        ("e_Strict_5Fold_OOF",         [6],                  [4]),
        ("f_Common_vs_Rare_Cohorts",   [7],                  [5]),
        ("g_Ranked_23Cancers_DeltaSp", [8],                  [6]),
        ("h_Chromatin_MSE_vs_WinRate", [9],                  [7]),
        ("i_6Cohorts_Sina_Swarms",     [10],                 [8]),
        ("j_23Cancers_OOF_Density",    list(range(11, 35)),  [9]),
    ]
    return [_export_isolated(fig, out_dir / f"Fig06_{tag}.pdf", keep_axes=axs, keep_texts=txts, pad_in=0.075)
            for tag, axs, txts in specs]


def _export_fig07(fig: plt.Figure, out_dir: Path) -> list[Path]:
    """Fig. 7 (5x8 Representation Geometry Wall): export 8 per-cohort 5-stage strips AND 5 per-stage 8-cohort rows."""
    written: list[Path] = []
    cohorts = ["LIHC", "LGG", "GBM", "KIRC", "LUSC", "ESCA", "THCA", "BLCA"]
    stage_tags = [
        ("Stage1_PureNoise",    "Pure noise"),
        ("Stage2_ConvStem",     "Conv stem (1 bp)"),
        ("Stage3_MultiConvDNA", "+ Multi-scale\nConv (DNA)"),
        ("Stage4_TumourATAC",   "+ Tumour ATAC\n(5ch fusion)"),
        ("Stage5_Transformer",  "+ Transformer &\nBase Decoder"),
    ]
    cohort_titles = [fig.axes[ci].get_title() for ci in range(8)]
    row_ylabels = [fig.axes[ri * 8].get_ylabel() for ri in range(5)]
    handles, labels = _clone_legend_handles(fig.legends[0])
    short_labels = ["Hyper (β ≥ 0.70)", "Hypo (β ≤ 0.30)"]

    # 1. 8 Per-cohort 5-stage vertical strips (each self-contained with stage labels + top color key)
    col_dir = out_dir / "by_cohort"
    for ci, coh in enumerate(cohorts):
        col_axs = [ri * 8 + ci for ri in range(5)]
        orig_yls = [fig.axes[ai].get_ylabel() for ai in col_axs]
        for ri, ai in enumerate(col_axs):
            fig.axes[ai].set_ylabel(row_ylabels[ri], fontsize=5.05, color="#1F2429", labelpad=3.8, linespacing=1.12)
        bb_top = fig.axes[col_axs[0]].get_position()
        tleg = fig.legend(
            handles=handles, labels=short_labels, loc="lower center",
            bbox_to_anchor=(bb_top.x0 + bb_top.width * 0.45, bb_top.y1 + 0.036),
            ncol=1, frameon=False, fontsize=4.9, handletextpad=0.25, labelspacing=0.25,
        )
        try:
            written.append(_export_isolated(
                fig, col_dir / f"Fig07_col{ci+1}_{coh}.pdf",
                keep_axes=col_axs, keep_texts=[], keep_legs=[], extra_visible_artists=[tleg], pad_in=0.075,
            ))
        finally:
            tleg.remove()
            for ai, oy in zip(col_axs, orig_yls):
                fig.axes[ai].set_ylabel(oy)

    # 2. 5 Per-stage 8-cohort horizontal rows (each self-contained with cohort headers + top legend)
    row_dir = out_dir / "by_stage"
    for ri, (stag, _) in enumerate(stage_tags):
        row_axs = [ri * 8 + ci for ci in range(8)]
        orig_tits = [fig.axes[ai].get_title() for ai in row_axs]
        for ci, ai in enumerate(row_axs):
            fig.axes[ai].set_title(cohort_titles[ci], fontsize=5.5, pad=3.8, color="#1F2429")
        bb_l = fig.axes[row_axs[0]].get_position()
        bb_r = fig.axes[row_axs[-1]].get_position()
        tleg = fig.legend(
            handles=handles, labels=labels, loc="lower center",
            bbox_to_anchor=(0.5 * (bb_l.x0 + bb_r.x1), bb_l.y1 + 0.038),
            ncol=2, frameon=False, fontsize=5.2, handletextpad=0.30, columnspacing=1.50,
        )
        try:
            written.append(_export_isolated(
                fig, row_dir / f"Fig07_row{ri+1}_{stag}.pdf",
                keep_axes=row_axs, keep_texts=[], keep_legs=[], extra_visible_artists=[tleg], pad_in=0.075,
            ))
        finally:
            tleg.remove()
            for ai, ot in zip(row_axs, orig_tits):
                fig.axes[ai].set_title(ot, fontsize=5.5, pad=3.8, color="#1F2429")
    return written


def _export_fig08(fig: plt.Figure, out_dir: Path) -> list[Path]:
    """Fig. 8 (11-panel 404-Donor Pan-Cancer Atlas Resource, a-k)."""
    assert len(fig.axes) == 25, f"Expected 25 axes in Fig08, got {len(fig.axes)}"
    specs = [
        ("a_404Donors_Sankey",          [0],                  [0]),
        ("b_23Cancers_Composition",     [1],                  [1]),
        ("c_Top12_Perf_Coverage",       [2, 3],               [2]),
        ("d_Downstream_Biology_OOF",    [4],                  [3]),
        ("e_RNAseq_PredictedOnly",      [5],                  [4]),
        ("f_4ch_vs_5ch_RNAseq_Control", [6],                  [5]),
        ("g_404Donors_tSNE_Manifold",   [7],                  [6]),
        ("h_23x23_Centroid_Similarity", [8, 9, 10, 11],       [7]),
        ("i_Top10_Donor_OOF_Strips",    [12],                 [8]),
        ("j_3x3_Driver_Manifold",       list(range(13, 23)),  [9]),
        ("k_5x5_Calibration_Matrix",    [23, 24],             [10]),
    ]
    return [_export_isolated(fig, out_dir / f"Fig08_{tag}.pdf", keep_axes=axs, keep_texts=txts, pad_in=0.075)
            for tag, axs, txts in specs]


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42

    # Clean output root for deterministic manifest
    if OUT_ROOT.exists():
        import shutil
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    captured: dict[str, plt.Figure] = {}

    def hook_save(fig: plt.Figure, out_dir, stem: str, **kw):
        # Apply identical pure-vector heatmap/colorbar conversion used by main PDFs
        figstyle_pub._vectorize_figure_for_pdf(fig)
        captured[stem] = fig
        return {"pdf": Path("hook.pdf"), "svg": Path("hook.svg"), "png": Path("hook.png")}

    figstyle_pub.save_pub_fig = hook_save

    pipeline = [
        ("Fig01", "fig_framework_merged",      _export_fig01),
        ("Fig02", "fig_melody_benchmark_suite", _export_fig02),
        ("Fig03", "fig_ext12_multihierarchy",   _export_fig03),
        ("Fig04", "fig_regulatory_motif_chip",  _export_fig04),
        ("Fig05", "fig_ext10_motif_grammar",    _export_fig05),
        ("Fig06", "fig_pancancer_23cancers",    _export_fig06),
        ("Fig07", "fig_ext8_repr_geometry",     _export_fig07),
        ("Fig08", "fig_atlas_sankey",           _export_fig08),
    ]

    all_written: list[Path] = []
    for ftag, mod_name, exporter in pipeline:
        captured.clear()
        sys.argv = [mod_name + ".py"]
        mod = importlib.import_module(mod_name)
        mod.save_pub_fig = hook_save
        mod.main()
        assert len(captured) == 1, f"Expected 1 figure from {mod_name}, got {list(captured.keys())}"
        stem, fig = next(iter(captured.items()))
        sub_out = OUT_ROOT / ftag
        files = exporter(fig, sub_out)
        plt.close(fig)
        all_written.extend(files)
        print(f"{ftag} ({stem}): exported {len(files)} standalone editable vector PDFs -> {sub_out}")

    # Full automated audit across every exported PDF
    zero_raster = 0
    raster_list = []
    bad_dims = []
    for p in all_written:
        d = fitz.open(p)
        assert len(d) == 1, f"Expected 1 page in {p}"
        pg = d[0]
        w_in, h_in = pg.rect.width / 72.0, pg.rect.height / 72.0
        n_img = len(pg.get_images(full=True))
        n_paths = len(pg.get_drawings())
        if w_in < 0.6 or h_in < 0.5 or w_in > 12.0 or h_in > 12.0:
            bad_dims.append((p.name, round(w_in, 2), round(h_in, 2)))
        if n_img == 0:
            zero_raster += 1
        else:
            raster_list.append((p.name, n_img))
        d.close()

    print(f"\nAUDIT SUMMARY: total_subpanel_pdfs={len(all_written)}, zero_raster={zero_raster}/{len(all_written)}, bad_dims={bad_dims}")
    print(f"PDFs with expected sub-rasters (PyMOL 3D / Fig07 UMAP clouds): {len(raster_list)}")


if __name__ == "__main__":
    main()
