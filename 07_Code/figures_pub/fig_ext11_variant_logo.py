"""Extended Data Figure 11 — 1-to-1 Mirror of Melody's Variant Attribution Logo & Cross-Tissue Figure (A-I)
with ZERO chunky bar walls (Panel C uses crisp paired dumbbells/lollipops):

  A: Real endogenous SPI1/PU.1 locus SNP (Ref vs Alt single-CpG track + real PyTorch autograd DNA logo)
  B: Real endogenous CTCF locus SNP (Ref vs Alt single-CpG track + real PyTorch autograd DNA logo)
  C: Paired dumbbell comparison across 11 TCGA cohorts (5ch vs 4ch) and 11 normal cell types (M3 vs M0)
  D: Diagonal parity scatter across 23 TCGA cohorts + 6 LOCO unseen cancers (3 study groups)
  E: Multi-distance genomic TSS-bin comparison (chr8/9 & chr10 M3 vs M0)
  F-G: Split-axis observed vs. predicted immune contrast effect scatters (B - Monocyte & T - Monocyte)
  H: 7x7 Cross-cancer OOF vs. Observed 450K methylome centroid validation bubble matrix
  I: Reference panel-size scaling trajectory (Mean solid black vs. Median dashed steel-blue)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle_pub import PAL, apply_pub_style, save_pub_fig  # noqa: E402

BASE_COLORS = {
    0: "#2E8B57",  # A: emerald green
    1: "#2A5CA8",  # C: royal blue
    2: "#E39B22",  # G: golden amber
    3: "#CF3A3A",  # T: crimson red
}
BASE_CHARS = {0: "A", 1: "C", 2: "G", 3: "T"}
LOGO_FP = FontProperties(family="DejaVu Sans", weight="bold")


def _clean_axes(ax: plt.Axes, lw: float = 0.60) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#3C424A")
    ax.spines["bottom"].set_color("#3C424A")
    ax.spines["left"].set_linewidth(lw)
    ax.spines["bottom"].set_linewidth(lw)
    ax.tick_params(axis="both", labelsize=6.0, length=2.4, width=0.55, colors="#1F2429", pad=1.8)


def _draw_dna_logo(
    ax: plt.Axes, seq_idx: np.ndarray, attr_4: np.ndarray, y_neg: float, y_pos: float, snp_i: int,
) -> None:
    """Render dense 151-bp pure-vector A/C/G/T contribution logo scaled by exact Integrated Gradients."""
    n_pos = len(seq_idx)
    y_span = y_neg + y_pos
    ax.axhline(0.0, color="#8C939C", lw=0.42, zorder=1)
    ax.axvline(snp_i + 0.5, color="#E05252", lw=0.72, ls="--", alpha=0.82, zorder=2)

    for i in range(n_pos):
        b = int(seq_idx[i])
        val = float(attr_4[i, b])
        if abs(val) < y_span * 0.005:
            continue
        ch = BASE_CHARS[b]
        col = BASE_COLORS[b]
        tp = TextPath((0, 0), ch, size=1.0, prop=LOGO_FP)
        bb = tp.get_extents()
        if bb.width <= 0 or bb.height <= 0:
            continue
        sx = 0.94 / bb.width
        sy = abs(val) / bb.height
        if val >= 0:
            tr = (
                Affine2D()
                .translate(-bb.x0, -bb.y0)
                .scale(sx, sy)
                .translate(i + 0.03, 0.0)
            )
        else:
            tr = (
                Affine2D()
                .translate(-bb.x0, -bb.y0)
                .scale(sx, -sy)
                .translate(i + 0.03, 0.0)
            )
        patch = mpatches.PathPatch(tr.transform_path(tp), facecolor=col, edgecolor="none", zorder=4)
        ax.add_patch(patch)

    ax.set_xlim(0, n_pos)
    ax.set_ylim(-y_neg, y_pos)
    ax.axis("off")


def _draw_variant_block(
    fig: plt.Figure,
    top_y: float,
    meta_c: dict,
    cpg_pos: np.ndarray,
    p_ref: np.ndarray,
    p_alt: np.ndarray,
    seq_ref: np.ndarray,
    seq_alt: np.ndarray,
    attr_ref: np.ndarray,
    attr_alt: np.ndarray,
    box_on_alt: bool,
) -> None:
    """Draw paired high-density Ref/Alt 3.6-kb CpG stem tracks + dense 151-bp vector IG DNA logos."""
    x0, w = 0.056, 0.592
    tr_h, tr_gap = 0.052, 0.006
    view_lo, view_hi = meta_c["view_start"], meta_c["view_end"]
    blk_lo, blk_hi = meta_c["block_start"], meta_c["block_end"]
    snp_pos = meta_c["snp_pos"]

    # Continuous translucent sky-blue shading across BOTH Ref and Alt stem tracks
    y_bot_tr = top_y - 2 * tr_h - tr_gap
    h_tot_tr = 2 * tr_h + tr_gap
    x_blk0 = x0 + w * (blk_lo - view_lo) / (view_hi - view_lo)
    w_blk = w * (blk_hi - blk_lo) / (view_hi - view_lo)
    fig.patches.append(
        mpatches.Rectangle((x_blk0, y_bot_tr), max(w_blk, 0.008), h_tot_tr,
                           transform=fig.transFigure, facecolor="#8AB6D6", alpha=0.38, edgecolor="none", zorder=0)
    )

    for ri, (rlbl, vals) in enumerate([("Reference allele", p_ref), ("Alternate allele", p_alt)]):
        yy = top_y - (ri + 1) * tr_h - ri * tr_gap
        ax = fig.add_axes([x0, yy, w, tr_h])
        ax.patch.set_alpha(0.0)
        ax.axvline(snp_pos, color="#E05252", lw=0.78, ls="--", zorder=2)
        ax.vlines(cpg_pos, 0.0, vals, colors="#4B8BB8", linewidth=0.92, zorder=3)
        ax.set_xlim(view_lo, view_hi)
        ax.set_ylim(0.0, 1.24)
        ax.set_yticks([0.0, 1.0])
        ax.set_yticklabels(["0", "1"], fontsize=5.8)
        ax.set_xticks([])
        _clean_axes(ax, lw=0.55)
        ax.text(
            view_lo + 28, 1.20, rlbl, fontsize=6.1, va="top", ha="left", color="#1A1D21",
            bbox=dict(facecolor="#FFFFFF", alpha=0.86, edgecolor="none", pad=0.4), zorder=6,
        )

    # Bold locus coordinate & SNP caption (exact Melody format)
    y_cap = y_bot_tr - 0.009
    cell_bold = meta_c["cell_label"].replace("-", r"\text{-}")
    fig.text(
        x0, y_cap,
        f"$\\mathbf{{{cell_bold}}}$  "
        f"{meta_c['chrom']}:{view_lo}-{view_hi} "
        f"(SNP {meta_c['chrom']}:{snp_pos} {meta_c['ref_base']}→{meta_c['alt_base']}, "
        f"block {blk_lo}-{blk_hi}, Δβ={meta_c['delta_block']:+.2f})",
        fontsize=6.2, color="#1A1D21", va="top",
    )

    # Paired dense 151-bp Ref/Alt vector IG logos on a SHARED tight asymmetric linear scale (zero wasted air!)
    logo_h = 0.080
    logo_gap = 0.006
    y_logo_top = y_cap - 0.017
    snp_i = len(seq_ref) // 2

    vals_ref = attr_ref[np.arange(len(seq_ref)), seq_ref]
    vals_alt = attr_alt[np.arange(len(seq_alt)), seq_alt]
    y_neg = max(float(-min(vals_ref.min(), vals_alt.min(), 0.0)), 0.08) * 1.10
    y_pos = max(float(max(vals_ref.max(), vals_alt.max(), 0.0)), 0.08) * 1.18

    for li, (rlbl, seq_l, att_l, is_boxed) in enumerate([
        ("Reference allele", seq_ref, attr_ref, not box_on_alt),
        ("Alternate allele", seq_alt, attr_alt, box_on_alt),
    ]):
        yl = y_logo_top - (li + 1) * logo_h - li * logo_gap
        ax_l = fig.add_axes([x0, yl, w, logo_h])
        y_top_row = y_pos * 1.32 if li == 0 else y_pos
        _draw_dna_logo(ax_l, seq_l, att_l, y_neg, y_top_row, snp_i)
        if li == 0:
            ax_l.text(snp_i + 1.4, y_pos * 1.03, f"{meta_c['ref_base']} → {meta_c['alt_base']}",
                      fontsize=6.4, fontweight="bold", color="#D13838", va="bottom", ha="left", zorder=6)
        ax_l.text(1.0, y_top_row * 0.96, rlbl, fontsize=6.0, va="top", ha="left", color="#1A1D21")
        if is_boxed:
            bx0 = snp_i + float(meta_c.get("motif_rel_lo", -7.5)) - (0.7 if not box_on_alt else 0.0)
            bx1 = snp_i + float(meta_c.get("motif_rel_hi", 8.5))
            bw = bx1 - bx0
            ax_l.add_patch(mpatches.Rectangle(
                (bx0, -y_neg * 0.95), bw, y_neg * 0.95 + y_pos * 0.92,
                facecolor="none", edgecolor="#22262A", lw=0.78, zorder=5,
            ))
            ax_l.text(bx1 + 1.6, -y_neg * 0.56, meta_c["motif_label"],
                      fontsize=6.4, fontweight="bold", color="#1A1D21", va="center", ha="left")


def _draw_split_effect_scatter(ax: plt.Axes, obs_x: np.ndarray, pred_y: np.ndarray, title: str, r_val: float, n_val: int) -> None:
    _clean_axes(ax)
    ax.axhline(0.0, color="#C8CFD6", lw=0.55, ls="--", zorder=1)
    ax.axvline(0.0, color="#C8CFD6", lw=0.55, ls="--", zorder=1)
    ax.scatter(obs_x, pred_y, s=4.8, color="#3C76AD", alpha=0.42, edgecolors="none", zorder=3)
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-0.55, 0.85)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_yticks([-0.4, 0.0, 0.4, 0.8])
    ax.set_title(f"{title} (r = {r_val:.3f}, n = {n_val})", fontsize=6.7, pad=3.5, color="#1A1D21")
    ax.set_xlabel("Observed effect (Δβ)", fontsize=6.5, labelpad=2.2, color="#1A1D21")
    ax.set_ylabel("Predicted effect (Δβ)", fontsize=6.5, labelpad=2.2, color="#1A1D21")


def main() -> None:
    apply_pub_style()
    meta = json.loads(Path(r"e:\antigravity\melody\out\ext11_meta.json").read_text(encoding="utf-8"))
    arrs = np.load(r"e:\antigravity\melody\out\ext11_arrays.npz")

    fig = plt.figure(figsize=(10.5, 8.80), facecolor=PAL["white"])

    # =========================================================================
    # PANELS A & B — High-Density Endogenous SNP Tracks + 151-bp IG DNA Logos
    # =========================================================================
    _draw_variant_block(
        fig, top_y=0.962, meta_c=meta["a"],
        cpg_pos=arrs["a_cpg_pos"], p_ref=arrs["a_p_ref"], p_alt=arrs["a_p_alt"],
        seq_ref=arrs["a_seq_ref"], seq_alt=arrs["a_seq_alt"],
        attr_ref=arrs["a_attr_ref"], attr_alt=arrs["a_attr_alt"],
        box_on_alt=True,
    )
    fig.text(0.015, 0.974, "a", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    _draw_variant_block(
        fig, top_y=0.610, meta_c=meta["b"],
        cpg_pos=arrs["b_cpg_pos"], p_ref=arrs["b_p_ref"], p_alt=arrs["b_p_alt"],
        seq_ref=arrs["b_seq_ref"], seq_alt=arrs["b_seq_alt"],
        attr_ref=arrs["b_attr_ref"], attr_alt=arrs["b_attr_alt"],
        box_on_alt=False,
    )
    fig.text(0.015, 0.622, "b", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL C — Top-right: Paired Dumbbell Comparison (ZERO chunky bars!)
    # =========================================================================
    c_tcga = meta["c_tcga"]
    c_norm = meta["c_norm"]
    ax_c1 = fig.add_axes([0.728, 0.880, 0.252, 0.066])
    ax_c2 = fig.add_axes([0.728, 0.766, 0.252, 0.066])
    norm_disp = {"Right": "Colon-Right"}

    for ax_c, items, k_hi, k_lo, ylbl, ylm, ytk in [
        (ax_c1, c_tcga, "sp5", "sp4", "Pan-cancer\nSpearman", (0.71, 0.88), [0.75, 0.80, 0.85]),
        (ax_c2, c_norm, "sp3", "sp0", "Normal 39-tr.\nSpearman", (0.575, 0.865), [0.60, 0.70, 0.80]),
    ]:
        _clean_axes(ax_c, lw=0.55)
        xs = np.arange(len(items))
        hi_v = [it[k_hi] for it in items]
        lo_v = [it[k_lo] for it in items]
        for xi, h_val, l_val in zip(xs, hi_v, lo_v):
            ax_c.plot([xi, xi], [l_val, h_val], color="#9AA3AE", lw=1.15, zorder=2)
        ax_c.scatter(xs, hi_v, s=22, color="#6EAED4", edgecolors="#2C5D7D", linewidths=0.45, zorder=4, label="ChromaMethyl")
        ax_c.scatter(xs, lo_v, s=20, color="#A9A2CC", edgecolors="#534D75", linewidths=0.45, zorder=3, label="DNA-only")
        ax_c.set_xticks(xs)
        ax_c.set_xticklabels([norm_disp.get(it["name"], it["name"]) for it in items],
                             fontsize=5.1, rotation=38, ha="right", rotation_mode="anchor")
        ax_c.set_xlim(-0.6, len(items) - 0.4)
        ax_c.set_ylim(*ylm)
        ax_c.set_yticks(ytk)
        ax_c.set_ylabel(ylbl, fontsize=5.8, labelpad=2.0, linespacing=1.05, color="#1A1D21")
        ax_c.yaxis.grid(True, lw=0.35, color="#ECEFF3", zorder=0)

    ax_c1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.04), ncol=2, frameon=False,
                 fontsize=5.8, handletextpad=0.25, columnspacing=1.0)
    fig.text(0.675, 0.968, "c", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL D — Upper-mid-right: Diagonal Parity Scatter (29 tumour cohorts)
    # =========================================================================
    ax_d = fig.add_axes([0.728, 0.535, 0.242, 0.160])
    _clean_axes(ax_d)
    grp_cols = {
        "TCGA Common (n≥10)": "#84B9D9",
        "TCGA Rare (<10)":    "#E5A3AF",
        "Unseen LOCO (6)":    "#EAD695",
    }
    ax_d.plot([0.72, 0.88], [0.72, 0.88], color="#B5BCC4", lw=0.80, ls="--", zorder=1)
    for gname, gcol in grp_cols.items():
        pts = [p for p in meta["d_points"] if p["group"] == gname]
        ax_d.scatter([p["x4"] for p in pts], [p["y5"] for p in pts],
                     s=22, color=gcol, edgecolors="#464E57", linewidths=0.35, alpha=0.92, zorder=3, label=gname)
    ax_d.set_xlim(0.73, 0.875)
    ax_d.set_ylim(0.75, 0.885)
    ax_d.set_xticks([0.75, 0.80, 0.85])
    ax_d.set_yticks([0.76, 0.80, 0.84, 0.88])
    ax_d.set_xlabel("DNA-only (4ch) Spearman", fontsize=6.4, labelpad=2.2)
    ax_d.set_ylabel("ChromaMethyl (5ch) Spearman", fontsize=6.4, labelpad=2.2)
    ax_d.legend(loc="lower right", frameon=False, fontsize=5.4, handletextpad=0.25, labelspacing=0.35)
    fig.text(0.675, 0.712, "d", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL E — Lower-mid-right: TSS-Distance Stratified Performance Strip
    # =========================================================================
    ax_e = fig.add_axes([0.728, 0.345, 0.246, 0.125])
    _clean_axes(ax_e)
    e89 = meta["e_tss_chr89"]
    e10 = meta["e_tss_chr10"]
    lvls = [r["level"] for r in e89]
    xs_e = np.arange(len(lvls))
    # Plot crisp grouped dot-markers + vertical gain arrows across TSS distance regimes (zero chunky bars!)
    specs_e = [
        ("chr8/9 M3", [r["M3"]["Spearman"] for r in e89], "#77B3D6", "s", -0.18),
        ("chr8/9 M0", [r["M0"]["Spearman"] for r in e89], "#A5CF9D", "o", -0.06),
        ("chr10 M3",  [r["M3"]["Spearman"] for r in e10], "#9E97C2", "D", +0.06),
        ("chr10 M0",  [r["M0"]["Spearman"] for r in e10], "#E5A0AE", "^", +0.18),
    ]
    for slbl, svals, scol, smk, soff in specs_e:
        ax_e.plot(xs_e + soff, svals, color=scol, lw=0.85, alpha=0.65, zorder=2)
        ax_e.scatter(xs_e + soff, svals, s=20, color=scol, marker=smk, edgecolors="#3C424A", linewidths=0.35, zorder=4, label=slbl)
    tss_clean = {"<=2kb": "≤2 kb", "2-10kb": "2–10 kb", "10-50kb": "10–50 kb", ">50kb": ">50 kb"}
    ax_e.set_xticks(xs_e)
    ax_e.set_xticklabels([tss_clean.get(s, s) for s in lvls], fontsize=5.6, rotation=0, ha="center")
    ax_e.set_xlim(-0.55, len(lvls) - 0.45)
    ax_e.set_ylim(0.54, 0.885)
    ax_e.set_yticks([0.55, 0.65, 0.75, 0.85])
    ax_e.set_ylabel("Spearman", fontsize=6.3, labelpad=2.2)
    ax_e.set_xlabel("TSS distance bin", fontsize=6.3, labelpad=2.2)
    ax_e.yaxis.grid(True, lw=0.35, color="#ECEFF3", zorder=0)
    ax_e.legend(loc="lower left", ncol=2, frameon=False, fontsize=5.1, handletextpad=0.2, columnspacing=0.6)
    fig.text(0.675, 0.486, "e", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # =========================================================================
    # PANELS F & G — Bottom-left: Observed vs Predicted Immune Contrast Scatters
    # =========================================================================
    ax_f = fig.add_axes([0.064, 0.068, 0.168, 0.168])
    _draw_split_effect_scatter(ax_f, arrs["f_obs"], arrs["f_pred"], meta["f_stats"]["title"], meta["f_stats"]["r"], meta["f_stats"]["n"])
    fig.text(0.015, 0.258, "f", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    ax_g = fig.add_axes([0.296, 0.068, 0.168, 0.168])
    _draw_split_effect_scatter(ax_g, arrs["g_obs"], arrs["g_pred"], meta["g_stats"]["title"], meta["g_stats"]["r"], meta["g_stats"]["n"])
    fig.text(0.248, 0.258, "g", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL H — Bottom-mid-right: 7x7 Cross-Cancer Bubble Matrix + Blues Colorbar
    # =========================================================================
    ax_h = fig.add_axes([0.556, 0.072, 0.165, 0.165])
    bub = arrs["h_bub_mat"]
    cohs7 = meta["h_cohorts"]
    norm_h = mcolors.Normalize(vmin=-0.35, vmax=0.75)
    cmap_h = plt.get_cmap("Blues")
    for r in range(7):
        for c_i in range(7):
            v = float(bub[r, c_i])
            sz = 14.0 + 125.0 * max(0.0, (v + 0.35) / 1.10) ** 1.4
            col = cmap_h(norm_h(v))
            ax_h.scatter(c_i, 6 - r, s=sz, color=col, edgecolors="#263A52", linewidths=0.45, zorder=3)
    ax_h.set_xticks(range(7))
    ax_h.set_xticklabels(cohs7, fontsize=5.6, rotation=45, ha="right", rotation_mode="anchor")
    ax_h.set_yticks(range(7))
    ax_h.set_yticklabels(cohs7[::-1], fontsize=5.6)
    ax_h.set_xlim(-0.6, 6.6)
    ax_h.set_ylim(-0.6, 6.6)
    ax_h.set_title("Cross-cancer validation", fontsize=6.7, pad=3.5, color="#1A1D21")
    ax_h.set_xlabel("Observed 450K centroid", fontsize=6.2, labelpad=2.0)
    ax_h.set_ylabel("OOF 5ch centroid", fontsize=6.2, labelpad=2.0)
    for sp in ("top", "right", "bottom", "left"):
        ax_h.spines[sp].set_color("#464C54")
        ax_h.spines[sp].set_linewidth(0.55)
    ax_h.tick_params(length=2.0, width=0.5, pad=1.8)

    cax_h = fig.add_axes([0.730, 0.072, 0.010, 0.165])
    sm_h = plt.cm.ScalarMappable(cmap=cmap_h, norm=norm_h)
    sm_h.set_array([])
    cb_h = fig.colorbar(sm_h, cax=cax_h, orientation="vertical")
    cb_h.set_ticks([-0.3, 0.0, 0.35, 0.7])
    cb_h.ax.tick_params(labelsize=5.5, length=2.0, width=0.45, pad=1.5)
    cb_h.set_label("Pearson r", fontsize=6.1, labelpad=2.5)
    cb_h.outline.set_edgecolor("#464C54")
    cb_h.outline.set_linewidth(0.5)
    fig.text(0.494, 0.258, "h", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # =========================================================================
    # PANEL I — Bottom-far-right: Mean vs Median Reference-Panel Trajectory
    # =========================================================================
    ax_i = fig.add_axes([0.835, 0.072, 0.145, 0.165])
    _clean_axes(ax_i)
    trj = meta["i_traj"]
    xs_i = np.arange(len(trj["ns"]))
    ax_i.plot(xs_i, trj["mean"], color="#1F2429", lw=1.25, label="Mean", zorder=3)
    ax_i.plot(xs_i, trj["median"], color="#457AA6", lw=1.25, ls="--", label="Median", zorder=4)
    ax_i.set_xticks(xs_i)
    ax_i.set_xticklabels([str(n) for n in trj["ns"]], fontsize=5.8)
    ax_i.set_ylim(0.44, 0.80)
    ax_i.set_yticks([0.45, 0.55, 0.65, 0.75])
    ax_i.set_xlabel("Reference panel size (N)", fontsize=6.3, labelpad=2.2)
    ax_i.set_ylabel("Spearman", fontsize=6.4, labelpad=2.2)
    ax_i.legend(loc="lower right", frameon=False, fontsize=5.9, handlelength=1.8)
    fig.text(0.785, 0.258, "i", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    out = save_pub_fig(fig, Path(r"e:\antigravity\melody\figures_pub\out"), "ExtFig11_Variant_Logo_CrossTissue_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
