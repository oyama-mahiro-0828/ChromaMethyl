"""Build wide, uncompressed 4-row full-width Fig. 4d-g (CTCF, SPI1/PU.1, CEBPB+5mC, EBF1)
with tight RGB+alpha cropped 1800x960 horizontal PyMOL renders occupying a huge ~72x27 mm slot
per TF alongside crisp 3.6-kb Ref/Alt CpG tracks and wide ±24-bp 16-step IG sequence logos.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
import numpy as np

ROOT = Path(r"e:\antigravity\melody")
V33 = ROOT / "bioRxiv_v4_AI" / "v33_dense8"
CROPS = V33 / "crops"
PDB_DIR = ROOT / "figures_pub" / "pdb_renders_fig4_v33"
CROPS.mkdir(parents=True, exist_ok=True)

PAL = {
    "blue": "#3B6CB7",
    "blue_lt": "#D9E6F7",
    "teal": "#2E8B7A",
    "teal_dk": "#176354",
    "coral": "#C95246",
    "amber": "#D98A2B",
    "ink": "#1B2028",
    "muted": "#586270",
    "divider": "#DCE3EC",
}
BASE_CHARS = ["A", "C", "G", "T"]
BASE_COLORS = ["#2E8B57", "#3B6CB7", "#D98A2B", "#C95246"]
LOGO_FP = FontProperties(family="DejaVu Sans", weight="bold")


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.55)
    ax.spines["bottom"].set_linewidth(0.55)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")
    ax.tick_params(length=2.0, width=0.5, pad=1.6, colors=PAL["ink"])


def _tight_crop_pymol(png_path: Path, pad: int = 8) -> np.ndarray:
    """Tight-crop PyMOL PNG on BOTH alpha channel (if RGBA) AND RGB non-white ink."""
    img = mpimg.imread(str(png_path))
    if img.dtype != np.float32 and img.dtype != np.float64:
        img = img.astype(np.float32) / 255.0
    if img.ndim == 3 and img.shape[2] == 4:
        # Composite onto white background so PDF rendering is crisp & predictable
        alpha = img[:, :, 3:4]
        rgb = img[:, :, :3] * alpha + (1.0 - alpha)
        ink = (img[:, :, 3] > 0.03) & np.any(rgb < 0.985, axis=2)
    else:
        rgb = img[:, :, :3]
        ink = np.any(rgb < 0.975, axis=2)
    ys, xs = np.where(ink)
    if len(ys) > 0:
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(rgb.shape[0], int(ys.max()) + pad + 1)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(rgb.shape[1], int(xs.max()) + pad + 1)
        return rgb[y0:y1, x0:x1, :]
    return rgb


def _draw_logo_zoom(ax: plt.Axes, seq_full: np.ndarray, attr_full: np.ndarray, y_neg: float, y_pos: float, half_win: int = 24) -> int:
    mid = len(seq_full) // 2
    seq = seq_full[mid - half_win : mid + half_win + 1]
    attr = attr_full[mid - half_win : mid + half_win + 1]
    n_pos = len(seq)
    y_span = y_neg + y_pos
    ax.axhline(0.0, color="#8C939C", lw=0.42, zorder=1)
    ax.axvline(half_win + 0.5, color=PAL["coral"], lw=0.72, ls="--", alpha=0.85, zorder=2)
    for i in range(n_pos):
        b = int(seq[i])
        val = float(attr[i, b])
        if abs(val) < y_span * 0.008:
            continue
        tp = TextPath((0, 0), BASE_CHARS[b], size=1.0, prop=LOGO_FP)
        bb = tp.get_extents()
        if bb.width <= 0 or bb.height <= 0:
            continue
        tr = (
            Affine2D()
            .translate(-bb.x0, -bb.y0)
            .scale(0.90 / bb.width, (abs(val) / bb.height) * (1 if val >= 0 else -1))
            .translate(i + 0.05, 0.0)
        )
        ax.add_patch(mpatches.PathPatch(tr.transform_path(tp), facecolor=BASE_COLORS[b], edgecolor="none", zorder=4))
    ax.set_xlim(0, n_pos)
    ax.set_ylim(-y_neg, y_pos)
    ax.axis("off")
    return half_win


def main() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    tf_meta = json.loads((ROOT / "out" / "fig4_4tf_snp_ig_cases.json").read_text(encoding="utf-8"))
    tf_arr = np.load(ROOT / "out" / "fig4_4tf_snp_ig_cases.npz")

    # Full-width 4-row showcase: 7.05 x 5.20 in (~179 x 132 mm), giving EACH PyMOL render ~72 x 26 mm!
    fig = plt.figure(figsize=(7.05, 5.20), facecolor="white")
    bg = fig.add_axes([0, 0, 1, 1], zorder=-10)
    bg.axis("off"); bg.set_xlim(0, 1); bg.set_ylim(0, 1)

    specs = [
        ("d", "ctcf",  PDB_DIR / "ctcf_dna_5t0u.png",  "C2H2-ZF · motif loss"),
        ("e", "spi1",  PDB_DIR / "spi1_dna_1pue.png",  "ETS · motif gain"),
        ("f", "cebpb", PDB_DIR / "cebpb_5mc_6mg1.png", "bZIP + 5mC · motif loss"),
        ("g", "ebf1",  PDB_DIR / "ebf1_dna_3mlp.png",  "COE · motif loss"),
    ]

    top_y = 0.992
    bot_y = 0.032
    row_gap = 0.014
    row_h = (top_y - bot_y - 3 * row_gap) / 4.0  # ~0.2295 per TF row

    for idx, (let, key, pdb_png, pdb_sub) in enumerate(specs):
        ry_top = top_y - idx * (row_h + row_gap)
        ry_bot = ry_top - row_h
        if idx > 0:
            y_div = ry_top + row_gap * 0.50
            bg.plot([0.005, 0.995], [y_div, y_div], color=PAL["divider"], lw=0.58)

        m = tf_meta[key]
        db = float(m["delta_block"])
        sign_col = PAL["coral"] if db > 0 else PAL["teal_dk"]

        # Header line across left track+logo column (0.004 -> 0.565)
        fig.text(0.003, ry_top - 0.004, let, fontsize=8.8, fontweight="bold", color=PAL["ink"], va="top", ha="left")
        fig.text(0.024, ry_top - 0.006, f"{m['motif_label']}  |  {m['cell_label']}  ({m['chrom']}:{m['snp_pos']:,} {m['ref_base']}→{m['alt_base']})",
                 fontsize=6.15, fontweight="bold", color=PAL["ink"], va="top", ha="left")
        fig.text(0.562, ry_top - 0.006, f"Δβ = {db:+.2f} ({m['n_cpg_block']} CpGs)",
                 fontsize=5.95, fontweight="bold", color=sign_col, va="top", ha="right")

        # Left column: 2 crisp CpG tracks (Ref, Alt) + 2 wide zoomed ±24-bp IG logos (Ref IG, Alt IG)
        lx0 = 0.032
        lw = 0.530
        tr_h = row_h * 0.195
        tr_gap = row_h * 0.030
        y_tr_top = ry_top - row_h * 0.135

        view_lo, view_hi = m["view_start"], m["view_end"]
        blk_lo, blk_hi = m["block_start"], m["block_end"]
        cpg_pos = tf_arr[f"{key}_cpg_pos"]
        p_ref, p_alt = tf_arr[f"{key}_p_ref"], tf_arr[f"{key}_p_alt"]

        for ri, (rlbl, vals, cs) in enumerate([("Ref", p_ref, PAL["blue"]), ("Alt", p_alt, PAL["coral"] if db > 0 else PAL["teal"])]):
            yy = y_tr_top - (ri + 1) * tr_h - ri * tr_gap
            ax = fig.add_axes([lx0, yy, lw, tr_h])
            ax.axvspan(blk_lo, blk_hi, color=PAL["blue_lt"], alpha=0.48, zorder=1)
            ax.axvline(m["snp_pos"], color=PAL["coral"], lw=0.68, ls="--", zorder=2)
            ax.vlines(cpg_pos, 0.0, vals, colors=cs, linewidth=0.82, zorder=3)
            ax.set_xlim(view_lo, view_hi)
            ax.set_ylim(0.0, 1.18)
            ax.set_yticks([0.0, 1.0])
            ax.set_yticklabels(["0", "1"], fontsize=4.8)
            ax.set_xticks([])
            _clean_ax(ax)
            ax.text(view_lo + 30, 1.12, rlbl, fontsize=5.1, fontweight="bold", va="top", ha="left",
                    bbox=dict(facecolor="white", alpha=0.84, edgecolor="none", pad=0.20))

        # Zoomed ±24-bp IG logos (WIDE & crisp!)
        seq_r, seq_a = tf_arr[f"{key}_seq_ref"], tf_arr[f"{key}_seq_alt"]
        att_r, att_a = tf_arr[f"{key}_attr_ref"], tf_arr[f"{key}_attr_alt"]
        mid, hw = len(seq_r) // 2, 24
        vr = att_r[mid - hw : mid + hw + 1][np.arange(2 * hw + 1), seq_r[mid - hw : mid + hw + 1]]
        va = att_a[mid - hw : mid + hw + 1][np.arange(2 * hw + 1), seq_a[mid - hw : mid + hw + 1]]
        y_neg = max(float(-min(vr.min(), va.min(), 0.0)), 0.04) * 1.10
        y_pos = max(float(max(vr.max(), va.max(), 0.0)), 0.04) * 1.18
        logo_h = row_h * 0.215
        logo_gap = row_h * 0.025
        y_ltop = (y_tr_top - 2 * tr_h - tr_gap) - row_h * 0.045
        box_alt = bool(m.get("box_on_alt", False))

        motif_fig_x, motif_fig_y = lx0 + lw, ry_bot + row_h * 0.28
        for li, (rlbl, sl, al, is_b) in enumerate([("Ref IG", seq_r, att_r, not box_alt), ("Alt IG", seq_a, att_a, box_alt)]):
            yl = y_ltop - (li + 1) * logo_h - li * logo_gap
            ax_l = fig.add_axes([lx0, yl, lw, logo_h])
            snp_i = _draw_logo_zoom(ax_l, sl, al, y_neg, y_pos * (1.14 if li == 0 else 1.0), hw)
            ax_l.text(0.3, y_pos * (1.08 if li == 0 else 0.94), rlbl, fontsize=5.0, fontweight="bold", color=PAL["muted"], va="top", ha="left")
            if is_b:
                bx0, bx1 = snp_i + float(m["motif_rel_lo"]), snp_i + float(m["motif_rel_hi"])
                ax_l.add_patch(mpatches.Rectangle((bx0, -y_neg * 0.92), bx1 - bx0, y_neg * 0.92 + y_pos * 0.88,
                                                  facecolor="none", edgecolor=PAL["ink"], lw=0.78, zorder=5))
                motif_fig_x = lx0 + lw * (bx1 / (2 * hw + 1))
                motif_fig_y = yl + logo_h * 0.50

        # Right column: HUGE tight-cropped horizontal 3D PyMOL render (41% width = ~73 mm wide!)
        px = 0.585
        pw = 0.410
        py = ry_bot + row_h * 0.045
        ph = row_h * 0.825
        ax_p = fig.add_axes([px, py, pw, ph])
        rgb = _tight_crop_pymol(pdb_png, pad=6)
        ax_p.imshow(rgb, interpolation="lanczos")
        ax_p.axis("off")

        # Crisp top-right PDB badge header above PyMOL structure
        fig.text(px + pw * 0.50, ry_top - 0.006, f"PDB: {m['pdb_id']}  ({pdb_sub})",
                 fontsize=5.95, fontweight="bold", color=PAL["ink"], ha="center", va="top")

        # Subtle dashed connector from IG motif box to PyMOL crystal panel
        bg.plot([motif_fig_x + 0.005, px - 0.004], [motif_fig_y, py + ph * 0.48],
                color="#94A3B8", lw=0.65, ls="--", zorder=2)

    fig.text(0.006, 0.006,
             "3D TF–DNA crystal complexes provide non-causal structural context (PDB: 5T0U, 1PUE, 6MG1 [coral spheres: co-crystallized 5mC], 3MLP); ±24-bp 16-step IG logos computed on frozen M0.",
             fontsize=5.0, color=PAL["muted"], ha="left", va="bottom")

    out = CROPS / "New_F4_4TF_IG_PDB_Wide.pdf"
    fig.savefig(out, format="pdf", dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print(f"EXPORTED {out.name} ({out.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
