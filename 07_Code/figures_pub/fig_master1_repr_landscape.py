r"""ChromaMethyl Master Figure 1 (HieraFuncPhos Fig. 6 Template — Panels A–F):
All 6 panels computed strictly from real ChromaMethyl data caches on disk:
  - Panel A: Stagewise 2D UMAP organization of LIHC CpG representations (4ch h2 -> 5ch h2 -> 5ch dec)
             with exact Balanced Silhouette Scores from repr_geom_40panels.npz.
  - Panel B: 3x3 Local k-NN (k=20) methylation-state neighborhood enrichment (log2 ratio) across
             3 TCGA cohorts (LIHC, LGG, KIRC) x 3 progressive stages (4ch h2, 5ch h2, 5ch dec).
  - Panel C: Local–Distal chromatin activity landscape (ATAC vs H3K27ac within-chr10 percentile)
             partitioning 4 regimes (M1–M4) from site_chromatin_state.npz.
  - Panel D: Bubble enrichment matrix (M1–M4 x 4 chromatin/regulatory marks: H3K27ac+, Open ATAC,
             Poised H3K4me1, Polycomb H3K27me3) with exact log2 enrichment & counts.
  - Panel E: Chromatin-conditioned CpG state transition matrices (M0 -> M3 quintile transitions)
             & top-decile retention/reclassification bars across 3 chromatin regimes (paired_dev_v1.npz).
  - Panel F: 2x3 Multiscale chromatin refinement recovery cards (HNF4A in silico ATAC KO + 39-track
             mark ablations) with directed mini-graph schematics & horizontal recovery bars.

Outputs:
  - e:\antigravity\melody\figures_pub\out\ChromaMethyl_Master1_Repr_Landscape.{png,pdf}
  - ./outputs
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle_pub import PAL, apply_pub_style, save_pub_fig  # noqa: E402

OUT_DIR = Path(r"e:\antigravity\melody\figures_pub\out")
DESKTOP_DIR = Path(r"./outputs")

# Muted HieraFuncPhos palette
C_RED = "#C84B50"
C_BLUE = "#3D72A4"
C_TEAL = "#5B9E8E"
C_AMBER = "#D69E54"
C_SLATE = "#7A8CA3"
C_CORAL = "#CF8678"
C_INK = "#1E242B"

CMAP_ENRICH = mcolors.LinearSegmentedColormap.from_list(
    "hf_enrich",
    [(0.0, "#3B528B"), (0.28, "#7D8FB8"), (0.50, "#F6E2B3"), (0.76, "#E3A67B"), (1.0, "#9E4B52")],
)
CMAP_BUBBLE = mcolors.LinearSegmentedColormap.from_list(
    "hf_bubble",
    [(0.0, "#4B6D9A"), (0.30, "#A9BDD6"), (0.50, "#FFFFFF"), (0.72, "#DEC0CC"), (1.0, "#9E5E74")],
)
CMAP_TRANS = mcolors.LinearSegmentedColormap.from_list(
    "hf_trans",
    [(0.0, "#F5F9FC"), (0.35, "#BDD7EC"), (0.70, "#6BAED6"), (1.0, "#2171B5")],
)


def _smooth_manifold_field(xy: np.ndarray, vals: np.ndarray, grid_n: int = 240, k_smooth: int = 16) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Render a velvety continuous HieraFuncPhos-style manifold field on a 2D grid from UMAP points.
    Uses Gaussian-weighted k-NN interpolation and masks pixels outside the local manifold support."""
    pad_x = 0.06 * (xy[:, 0].max() - xy[:, 0].min())
    pad_y = 0.06 * (xy[:, 1].max() - xy[:, 1].min())
    xmin, xmax = float(xy[:, 0].min() - pad_x), float(xy[:, 0].max() + pad_x)
    ymin, ymax = float(xy[:, 1].min() - pad_y), float(xy[:, 1].max() + pad_y)

    gx = np.linspace(xmin, xmax, grid_n)
    gy = np.linspace(ymin, ymax, grid_n)
    XX, YY = np.meshgrid(gx, gy)
    gpts = np.column_stack([XX.ravel(), YY.ravel()])

    tree = cKDTree(xy)
    # Estimate characteristic local manifold spacing from point-to-point 5th-NN distance
    d_self, _ = tree.query(xy, k=6)
    char_r = float(np.percentile(d_self[:, 5], 88))
    sigma = char_r * 0.65

    dists, idx = tree.query(gpts, k=k_smooth)
    w = np.exp(-0.5 * (dists / max(1e-6, sigma)) ** 2)
    w_sum = np.maximum(1e-12, w.sum(axis=1))
    interp = (w * vals[idx]).sum(axis=1) / w_sum

    # Mask outside manifold silhouette cleanly using distance to 3rd nearest point
    mask = dists[:, 2] > (char_r * 1.12)
    field = interp.reshape(grid_n, grid_n)
    field_ma = np.ma.masked_where(mask.reshape(grid_n, grid_n), field)
    return field_ma, (xmin, xmax, ymin, ymax)


def _draw_mini_graph_ax(ax, active_marks: list[bool], pct: float, title: str, sub: str) -> None:
    """Exact 1:1 HieraFuncPhos Fig. 6F delicate wide-X 4-mark topology + razor-thin recovery bar."""
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.08, 1.02)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.text(0.0, 0.96, title, ha="center", va="top", fontsize=5.8, fontweight="bold", color=C_INK)

    # Exact 4-mark wide X-layout:
    # [0]=H3K27ac (top-left, teal), [1]=ATAC (bot-left, teal), [2]=H3K4me1 (top-right, purple), [3]=H3K27me3 (bot-right, purple)
    node_spec = [
        (-0.54,  0.48, "#5B9E8E", "#D6ECE6", active_marks[0]),
        (-0.54,  0.00, "#5B9E8E", "#D6ECE6", active_marks[1]),
        ( 0.54,  0.48, "#967EB5", "#EAE2F5", active_marks[2]),
        ( 0.54,  0.00, "#967EB5", "#EAE2F5", active_marks[3]),
    ]
    cx, cy = 0.0, 0.24
    # Subtle outer context links when both nodes on a side are active
    if active_marks[0] and active_marks[1]:
        ax.plot([-0.54, -0.54], [0.00, 0.48], color="#CBD5E1", lw=0.45, zorder=1)
    if active_marks[2] and active_marks[3]:
        ax.plot([0.54, 0.54], [0.00, 0.48], color="#CBD5E1", lw=0.45, zorder=1)
    for px, py, ec, fc, act in node_spec:
        if act:
            ax.plot([cx, px], [cy, py], color="#8E9BAE", lw=0.72, zorder=1)
            ax.scatter([px], [py], s=20, color=fc, edgecolor=ec, lw=0.60, zorder=3)
        else:
            ax.plot([cx, px], [cy, py], color="#E2E8F0", lw=0.45, ls=":", zorder=1)
            ax.scatter([px], [py], s=17, color="#F8FAFC", edgecolor="#CBD5E1", lw=0.50, zorder=3)
    # Center CpG node
    ax.scatter([cx], [cy], s=32, color="#F3C57A", edgecolor="#9E6E24", lw=0.65, zorder=4)

    # Razor-thin sleek recovery bar
    bx0, by0, bw, bh = -0.66, -0.34, 1.32, 0.062
    ax.add_patch(patches.Rectangle((bx0, by0), bw, bh, facecolor="#E6EAF0", edgecolor="none", zorder=2))
    fw = bw * np.clip(pct / 100.0, 0.0, 1.0)
    if fw > 0.01:
        ax.add_patch(patches.Rectangle((bx0, by0), fw, bh, facecolor="#567FA8", edgecolor="none", zorder=3))
    ax.plot([bx0 + bw, bx0 + bw], [by0 - 0.02, by0 + bh + 0.02], color="#94A3B8", lw=0.55, zorder=4)
    ax.text(0.0, -0.47, f"{pct:.1f}% recovery", ha="center", va="top", fontsize=5.3, fontweight="bold", color=C_INK)
    ax.text(0.0, -0.71, sub, ha="center", va="top", fontsize=4.7, color="#64748B")


def main() -> None:
    apply_pub_style()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"]})

    # Load real datasets
    meta = json.loads(Path(r"e:\antigravity\melody\out\repr_geom_40panels_ss.json").read_text(encoding="utf-8"))
    repr_npz = np.load(r"e:\antigravity\melody\out\repr_geom_40panels.npz")
    chrom = np.load(r"F:\ChromaMethyl_data_20261119\02_processed\v64_arrays\site_chromatin_state.npz")
    paired = np.load(r"F:\ChromaMethyl_data_20261119\02_processed\v64_arrays\paired_dev_v1.npz", allow_pickle=True)
    tier2 = np.load(r"e:\antigravity\melody\out\tier2_results.npz")

    fig = plt.figure(figsize=(11.8, 8.2), facecolor="white")
    # Master Grid: Left col (A + B), Right col (Top: C + F, Mid: D, Bot: E)
    gs_main = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[0.96, 1.22], left=0.042, right=0.985, top=0.940, bottom=0.055, wspace=0.24)
    gs_left = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_main[0], height_ratios=[1.0, 2.20], hspace=0.30)
    gs_right = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs_main[1], height_ratios=[1.10, 1.00, 1.12], hspace=0.42)

    # ==================== PANEL A: Stagewise UMAP (LIHC, 3 stages) ====================
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_left[0], wspace=0.08)
    stages_3 = [("s2_4ch_h2", "DNA Conv (4ch h2)"), ("s4_5ch_h2", "+ Tumour ATAC (5ch h2)"), ("s6_5ch_dec", "Base Decoder (5ch dec)")]
    y_lihc = repr_npz["LIHC_y"]
    for idx, (sk, stit) in enumerate(stages_3):
        ax = fig.add_subplot(gs_a[0, idx])
        xy = repr_npz[f"LIHC_{sk}_xy"]
        c_arr = np.where(y_lihc > 0.5, C_RED, C_BLUE)
        ax.scatter(xy[:, 0], xy[:, 1], s=1.4, c=c_arr, alpha=0.65, linewidths=0, rasterized=True)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.7)
        ax.set_title(stit, fontsize=6.8, pad=3, color=C_INK)
        ss_val = meta["ss"][sk]["LIHC"]
        ax.text(
            0.96, 0.04, f"SS={ss_val:.3f}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=5.8, fontweight="bold", color=C_INK,
            bbox=dict(fc="white", ec="#CBD5E1", lw=0.4, alpha=0.88, pad=1.2),
        )
        if idx == 0:
            ax.text(-0.18, 1.20, "a", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
    fig.text(0.240, 0.965, "LIHC CpG latent clustering across model stages", ha="center", fontsize=8.4, fontweight="bold", color=C_INK)
    # Compact legend centered cleanly in the gap between A and B
    fig.text(0.145, 0.678, "● Hypermethylated (β ≥ 0.70)", fontsize=6.3, color=C_RED, fontweight="bold")
    fig.text(0.275, 0.678, "● Hypomethylated (β ≤ 0.30)", fontsize=6.3, color=C_BLUE, fontweight="bold")

    # ==================== PANEL B: 3x3 Continuous Manifold Neighborhood Field ====================
    gs_b_wrap = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_left[1], width_ratios=[1.0, 0.032], wspace=0.05)
    gs_b = gridspec.GridSpecFromSubplotSpec(3, 3, subplot_spec=gs_b_wrap[0], hspace=0.07, wspace=0.06)
    cohorts_3 = [("LIHC", "LIHC\n(Liver)"), ("LGG", "LGG\n(Glioma)"), ("KIRC", "KIRC\n(Kidney)")]
    norm_b = mcolors.Normalize(vmin=-1.6, vmax=1.6)
    cmap_b = CMAP_ENRICH.copy()
    cmap_b.set_bad(color="white", alpha=0.0)
    im_last = None
    for r_i, (coh, clbl) in enumerate(cohorts_3):
        yc = repr_npz[f"{coh}_y"]
        bg = max(1e-4, float(np.mean(yc > 0.5)))
        for c_i, (sk, stit) in enumerate(stages_3):
            ax = fig.add_subplot(gs_b[r_i, c_i])
            xy = repr_npz[f"{coh}_{sk}_xy"]
            tree_k = cKDTree(xy)
            _, idx_k = tree_k.query(xy, k=21)
            frac = np.mean(yc[idx_k[:, 1:]] > 0.5, axis=1)
            enr = np.log2(np.clip((frac + 0.04) / (bg + 0.04), 0.25, 4.0))
            field_ma, ext = _smooth_manifold_field(xy, enr, grid_n=240, k_smooth=18)
            im_last = ax.imshow(
                field_ma,
                extent=ext,
                origin="lower",
                cmap=cmap_b,
                norm=norm_b,
                aspect="auto",
                interpolation="bilinear",
                zorder=2,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(0.65)
            if r_i == 0:
                ax.set_title(stit, fontsize=6.7, pad=3, color=C_INK)
            if c_i == 0:
                ax.set_ylabel(clbl, fontsize=6.8, labelpad=3, color=C_INK)
            if r_i == 0 and c_i == 0:
                ax.text(-0.28, 1.16, "b", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
    cax_b = fig.add_subplot(gs_b_wrap[1])
    cb_b = fig.colorbar(im_last, cax=cax_b)
    cb_b.outline.set_linewidth(0.45)
    cb_b.outline.set_edgecolor("#94A3B8")
    cb_b.set_ticks([-1.5, -0.75, 0.0, 0.75, 1.5])
    cb_b.set_ticklabels(["≤0.35", "0.6", "1", "1.7", "≥2.8"])
    cb_b.set_label("Neighborhood enrichment (log2 color scale)", fontsize=6.4, labelpad=3)
    cb_b.ax.tick_params(labelsize=5.6, length=2.0, width=0.5)
    fig.text(0.240, 0.642, "Continuous k = 20 methylation-state enrichment fields", ha="center", fontsize=8.0, fontweight="bold", color=C_INK)

    # ==================== PANEL C (Top-Mid) & PANEL F (Top-Right) ====================
    gs_top_r = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_right[0], width_ratios=[1.05, 1.15], wspace=0.22)

    # Panel C: Continuous Cross-Cell Variance vs Chromatin Gain percentile landscape (chr10 real data, zero ties!)
    ax_c = fig.add_subplot(gs_top_r[0])
    rng = np.random.default_rng(42)
    n_tot = len(chrom["var"])
    sub_idx = rng.choice(n_tot, size=5000, replace=False)
    var_v = chrom["var"][sub_idx].astype(float)
    gain_v = chrom["gain"][sub_idx].astype(float)
    p_var = (np.argsort(np.argsort(var_v)) + 0.5) / len(var_v)
    p_gain = (np.argsort(np.argsort(gain_v)) + 0.5) / len(gain_v)

    q_cols = np.empty(len(p_var), dtype=object)
    m1 = (p_var < 0.5) & (p_gain >= 0.5)
    m2 = (p_var >= 0.5) & (p_gain >= 0.5)
    m3 = (p_var < 0.5) & (p_gain < 0.5)
    m4 = (p_var >= 0.5) & (p_gain < 0.5)
    q_cols[m1] = C_BLUE
    q_cols[m2] = C_TEAL
    q_cols[m3] = C_SLATE
    q_cols[m4] = C_AMBER

    ax_c.scatter(p_var, p_gain, s=1.6, c=list(q_cols), alpha=0.58, linewidths=0, rasterized=True)
    ax_c.axvline(0.5, color="#475569", ls="--", lw=0.70)
    ax_c.axhline(0.5, color="#475569", ls="--", lw=0.70)
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(0, 1)
    ax_c.set_xlabel("Cross-cell variance (chr10 percentile)", fontsize=6.4, labelpad=2)
    ax_c.set_ylabel("Chromatin MSE gain (chr10 percentile)", fontsize=6.4, labelpad=2)
    ax_c.set_title("Cross-cell variance vs. chromatin MSE gain (chr10)", fontsize=7.3, fontweight="bold", pad=5)
    ax_c.tick_params(labelsize=5.8)
    ax_c.text(0.03, 0.96, f"M1: Low-var / High-gain\nn = {int(m1.sum())}", fontsize=5.0, va="top", color=C_BLUE, fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.80, pad=1))
    ax_c.text(0.97, 0.96, f"M2: Dynamic / High-gain\nn = {int(m2.sum())}", fontsize=5.0, va="top", ha="right", color=C_TEAL, fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.80, pad=1))
    ax_c.text(0.03, 0.04, f"M3: Static baseline\nn = {int(m3.sum())}", fontsize=5.0, va="bottom", color="#475569", fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.80, pad=1))
    ax_c.text(0.97, 0.04, f"M4: Seq-driven var.\nn = {int(m4.sum())}", fontsize=5.0, va="bottom", ha="right", color="#A66D20", fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.80, pad=1))
    ax_c.text(-0.22, 1.15, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # Panel F: 2x3 Multiscale chromatin refinement recovery (exact 4-mark X-topology: [H3K27ac, ATAC, H3K4me1, H3K27me3])
    gs_f = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_top_r[1], hspace=0.12, wspace=0.04)
    p_full = float(np.mean(tier2["p_full"]))
    p_dko = float(np.mean(tier2["p_dko"]))
    p_tko = float(np.mean(tier2["p_tko"]))
    p_zero = float(np.mean(tier2["p_zero"]))
    tot_shift = max(1e-6, p_zero - p_full)
    rec_dko = 100.0 * (p_zero - p_dko) / tot_shift
    rec_tko = 100.0 * (p_zero - p_tko) / tot_shift

    obs_all = paired["observed"]
    val_all = paired["valid"].astype(bool)
    mae_m0 = float(np.mean(np.abs(paired["predictions"][0][val_all] - obs_all[val_all])))
    mae_at = float(np.mean(np.abs(paired["predictions"][1][val_all] - obs_all[val_all])))
    mae_k27 = float(np.mean(np.abs(paired["predictions"][2][val_all] - obs_all[val_all])))
    mae_m3 = float(np.mean(np.abs(paired["predictions"][3][val_all] - obs_all[val_all])))
    rec_at = 100.0 * (mae_m0 - mae_at) / max(1e-6, mae_m0 - mae_m3)
    rec_k27 = 100.0 * (mae_m0 - mae_k27) / max(1e-6, mae_m0 - mae_m3)

    f_specs = [
        ("Full 4-Mark M3", [True, True, True, True], 100.0, f"MAE {mae_m3:.4f}"),
        ("Distal KO (>500bp)", [True, True, False, False], rec_dko, f"HNF4A β={p_dko:.3f}"),
        ("TSS KO (±500bp)", [False, False, True, True], rec_tko, f"HNF4A β={p_tko:.3f}"),
        ("+H3K27ac only", [True, False, False, False], rec_k27, f"MAE {mae_k27:.4f}"),
        ("+ATAC only", [False, True, False, False], rec_at, f"MAE {mae_at:.4f}"),
        ("DNA-only (M0)", [False, False, False, False], 0.0, f"MAE {mae_m0:.4f}"),
    ]
    for idx, (ftit, fmask, fpct, fsub) in enumerate(f_specs):
        ax = fig.add_subplot(gs_f[idx // 3, idx % 3])
        _draw_mini_graph_ax(ax, fmask, fpct, ftit, fsub)
    fig.text(0.728, 0.965, "f", ha="left", va="top", fontsize=10.5, fontweight="bold", color=C_INK)
    fig.text(0.865, 0.963, "HNF4A peak knockout & single-mark recovery", ha="center", va="top", fontsize=7.4, fontweight="bold", color=C_INK)
    fig.text(0.742, 0.674, "● Target CpG", fontsize=5.0, color="#B87A1E", fontweight="bold")
    fig.text(0.806, 0.674, "● Active (K27ac/ATAC)", fontsize=5.0, color="#4B8B7C", fontweight="bold")
    fig.text(0.896, 0.674, "● Poised/PcG", fontsize=5.0, color="#7A5E99", fontweight="bold")

    # ==================== PANEL D (Mid-Right): Compact High-Contrast Chromatin Enrichment Bubble Matrix ====================
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_right[1], width_ratios=[0.10, 1.0, 0.036, 0.12], wspace=0.05)
    ax_d = fig.add_subplot(gs_d[1])
    # All 4 real non-zero chromatin marks on chr10 (using h3k27me3_m > 0 which has 5.8% real sites!)
    is_k27 = (chrom["h3k27ac_b"][sub_idx] > 0) | (chrom["h3k27ac_m"][sub_idx] > 0)
    is_atac = (chrom["atac_b"][sub_idx] > 0) | (chrom["atac_m"][sub_idx] > 0)
    is_k4 = (chrom["h3k4me1_b"][sub_idx] > 0) | (chrom["h3k4me1_m"][sub_idx] > 0)
    is_k27me3 = chrom["h3k27me3_m"][sub_idx] > 0

    envs = [("M1 (Low-v/Hi-g)", m1), ("M2 (Dyn./Hi-g)", m2), ("M3 (Static)", m3), ("M4 (Seq-var)", m4)]
    feats = [("Active\nH3K27ac+", is_k27), ("Open\nATAC+", is_atac), ("Poised\nH3K4me1+", is_k4), ("Polycomb\nH3K27me3+", is_k27me3)]

    norm_d = mcolors.TwoSlopeNorm(vmin=-1.4, vcenter=0.0, vmax=1.4)
    sc_d = None
    for ri, (en_lbl, emask) in enumerate(envs):
        n_env = int(emask.sum())
        for ci, (_, fmask) in enumerate(feats):
            bg_rate = max(1e-4, float(np.mean(fmask)))
            cnt = int((emask & fmask).sum())
            rate = (cnt + 0.5) / (n_env + 1.0)
            l2e = float(np.clip(np.log2(rate / bg_rate), -1.4, 1.4))
            sz = 22.0 + 950.0 * (cnt / max(1, n_env))
            sc_d = ax_d.scatter([ci], [3 - ri], s=sz, c=[l2e], cmap=CMAP_BUBBLE, norm=norm_d, edgecolor="#475569", lw=0.45, alpha=0.92, zorder=3)
            ax_d.text(ci, 3 - ri - 0.36, f"{cnt}/{n_env}", ha="center", va="top", fontsize=5.0, color="#475569")

    ax_d.set_xlim(-0.52, 3.52)
    ax_d.set_ylim(-0.62, 3.55)
    ax_d.set_xticks(range(4))
    ax_d.set_xticklabels([f[0] for f in feats], fontsize=6.1)
    ax_d.set_yticks(range(4))
    ax_d.set_yticklabels([f"{e[0]}\nn = {int(e[1].sum())}" for e in reversed(envs)], fontsize=5.6)
    ax_d.set_title("Four-mark enrichment across variance–gain quadrants", fontsize=7.2, fontweight="bold", pad=5)
    ax_d.grid(True, linestyle=":", linewidth=0.40, color="#E2E8F0", zorder=0)
    for sp in ("top", "right"):
        ax_d.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_d.spines[sp].set_color("#94A3B8")
        ax_d.spines[sp].set_linewidth(0.6)
    ax_d.text(-0.24, 1.16, "d", transform=ax_d.transAxes, fontsize=10.5, fontweight="bold", va="top")

    cax_d = fig.add_subplot(gs_d[2])
    cb_d = fig.colorbar(sc_d, cax=cax_d)
    cb_d.outline.set_linewidth(0.40)
    cb_d.outline.set_edgecolor("#94A3B8")
    cb_d.set_label("log2 enrichment", fontsize=6.0, labelpad=2)
    cb_d.ax.tick_params(labelsize=5.4, length=2.0, width=0.45)

    # ==================== PANEL E (Bottom-Right): State Reclassification ====================
    gs_e_wrap = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs_right[2], height_ratios=[0.22, 1.0, 0.08], hspace=0.38)
    gs_e_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_e_wrap[0], wspace=0.34)
    gs_e_mid = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_e_wrap[1], wspace=0.34)

    regimes = [
        ("Blood / Immune (11 tracks)", slice(0, 11)),
        ("Epithelial / Endo. (14 tracks)", slice(11, 25)),
        ("Mesench. / Neural (14 tracks)", slice(25, 39)),
    ]
    bins = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.001])
    im_e = None
    for ci, (rtit, tsl) in enumerate(regimes):
        v_sub = val_all[:, tsl]
        p0 = paired["predictions"][0][:, tsl][v_sub]
        p3 = paired["predictions"][3][:, tsl][v_sub]
        b0 = np.clip(np.digitize(p0, bins) - 1, 0, 4)
        b3 = np.clip(np.digitize(p3, bins) - 1, 0, 4)

        # Sleek razor-thin HieraFuncPhos Fig. 6E retention ribbon (pastel teal + dusty rose, dark micro-text!)
        ax_top = fig.add_subplot(gs_e_top[ci])
        retained = 100.0 * float(np.mean(b0 == b3))
        shifted = 100.0 - retained
        ax_top.barh([0.15], [retained], color="#85B5A6", edgecolor="white", lw=0.6, height=0.44)
        ax_top.barh([0.15], [shifted], left=[retained], color="#D6A498", edgecolor="white", lw=0.6, height=0.44)
        ax_top.text(retained / 2, 0.15, f"{retained:.1f}% retained", ha="center", va="center", fontsize=4.7, color="#1E293B")
        ax_top.text(retained + shifted / 2, 0.15, f"{shifted:.1f}%", ha="center", va="center", fontsize=4.6, color="#1E293B")
        ax_top.text(50, -0.34, f"Changed: {shifted:.1f}%  (n = {len(p0)//1000:,}k CpGs)", ha="center", va="top", fontsize=4.4, color="#64748B")
        ax_top.set_xlim(0, 100)
        ax_top.set_ylim(-0.55, 0.55)
        ax_top.axis("off")
        ax_top.set_title(rtit, fontsize=5.9, fontweight="bold", pad=1.5, color=C_INK)
        if ci == 0:
            ax_top.text(-0.22, 1.75, "e", transform=ax_top.transAxes, fontsize=10.5, fontweight="bold", va="top")

        # Paired 5x5 heatmap + right-side coral "Shifted in" bar column
        gs_pair = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_e_mid[ci], width_ratios=[4.2, 1.25], wspace=0.06)
        mat = np.zeros((5, 5), dtype=float)
        new_in = np.zeros(5, dtype=float)
        for i0 in range(5):
            mask0 = b0 == i0
            if mask0.sum() > 0:
                for i3 in range(5):
                    mat[i3, i0] = 100.0 * float(np.mean(b3[mask0] == i3))
        for i3 in range(5):
            mask3 = b3 == i3
            if mask3.sum() > 0:
                new_in[i3] = 100.0 * float(np.mean(b0[mask3] != i3))

        ax_m = fig.add_subplot(gs_pair[0])
        im_e = ax_m.imshow(mat, cmap=CMAP_TRANS, vmin=0, vmax=95, aspect="auto")
        # White cell grid hairlines
        ax_m.set_xticks(np.arange(-0.5, 5, 1), minor=True)
        ax_m.set_yticks(np.arange(-0.5, 5, 1), minor=True)
        ax_m.grid(which="minor", color="white", linestyle="-", linewidth=0.7)
        ax_m.tick_params(which="minor", bottom=False, left=False)
        for r_i in range(5):
            for c_i in range(5):
                val = mat[r_i, c_i]
                ax_m.text(c_i, r_i, f"{val:.0f}", ha="center", va="center", fontsize=4.8, color="white" if val > 52 else C_INK)
        ax_m.set_xticks(range(5))
        ax_m.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"], fontsize=5.3)
        ax_m.set_yticks(range(5))
        ax_m.set_yticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"], fontsize=5.3)
        ax_m.set_xlabel("M0 β bin", fontsize=5.7, labelpad=1.5)
        if ci == 0:
            ax_m.set_ylabel("M3 β bin", fontsize=5.7, labelpad=1.5)
        for sp in ax_m.spines.values():
            sp.set_edgecolor("#94A3B8")
            sp.set_linewidth(0.55)

        # Side coral bar: % of M3 bin that shifted from a different M0 bin
        ax_sb = fig.add_subplot(gs_pair[1])
        ax_sb.barh(range(5), new_in, color="#D8A79B", height=0.66, edgecolor="none")
        ax_sb.invert_yaxis()
        ax_sb.set_xlim(0, 98)
        ax_sb.set_ylim(4.5, -0.5)
        ax_sb.set_yticks([])
        ax_sb.set_xticks([])
        ax_sb.set_title("New %", fontsize=5.1, pad=2, color="#64748B")
        for r_i, nv in enumerate(new_in):
            ax_sb.text(nv + 2.5, r_i, f"{nv:.0f}%", va="center", ha="left", fontsize=4.5, color="#475569")
        for sp in ("top", "right", "bottom"):
            ax_sb.spines[sp].set_visible(False)
        ax_sb.spines["left"].set_color("#CBD5E1")
        ax_sb.spines["left"].set_linewidth(0.5)

    # Shared horizontal colorbar beneath Panel E (exact HieraFuncPhos Fig. 6E!)
    gs_cb = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_e_wrap[2], width_ratios=[0.18, 0.64, 0.18])
    cax_e = fig.add_subplot(gs_cb[1])
    cb_e = fig.colorbar(im_e, cax=cax_e, orientation="horizontal")
    cb_e.outline.set_linewidth(0.45)
    cb_e.set_label("Transition probability per M0 bin (%)", fontsize=5.5, labelpad=1.5)
    cb_e.ax.tick_params(labelsize=5.0, length=2.0, width=0.45)

    fig.text(0.755, 0.342, "Lineage-stratified M0 → M3 methylation-state reclassification", ha="center", fontsize=7.5, fontweight="bold", color=C_INK)

    out = save_pub_fig(fig, OUT_DIR, "ChromaMethyl_Master1_Repr_Landscape")
    print("WROTE MASTER 1:", {k: str(v) for k, v in out.items()})
    if DESKTOP_DIR.exists():
        for ext in ("png", "pdf"):
            src = OUT_DIR / f"ChromaMethyl_Master1_Repr_Landscape.{ext}"
            if src.exists():
                shutil.copy2(src, DESKTOP_DIR / src.name)
        print("SYNCED MASTER 1 -> Desktop")


if __name__ == "__main__":
    main()
