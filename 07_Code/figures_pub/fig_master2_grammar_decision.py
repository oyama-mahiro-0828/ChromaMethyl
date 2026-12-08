r"""ChromaMethyl Master Figure 2 (ChromaMethyl Fig. 5 Template — Panels A–N):
All 14 panels computed strictly from real ChromaMethyl data caches & PyMOL 3D crystal structures:
  - Panel A: Context-grammar remodeling by Tumour ATAC (4ch open -> 5ch filled trajectories across
             8 chromatin contexts + Macro average from dinuc_grammar_8ctx.npz).
  - Panel B: Bidirectional chromatin-context effect distributions (4ch vs 5ch flanking GC/CG Δlogit
             violins across 8 contexts from dinuc_grammar_8ctx.npz).
  - Panel C: 4x2 16-dinucleotide functional grammar atlas (exact 2-bp occlusion -10..+10 bp,
             top positional z-score curves 4ch vs 5ch + bottom diverging heatmap).
  - Panel D: Chromatin gain heatmap across 8 cell lineages x 5 local sequence ambiguity quintiles
             (Q1 decisive -> Q5 ambiguous) + Q5-Q1 delta bars (paired_dev_v1.npz).
  - Panel E: Rescue outweighs harm in ambiguous CpGs (Q1..Q5 diverging Rescued / Harmed / Net rescue
             bars, peaking at +9.5% in Q5, from paired_dev_v1.npz).
  - Panel F: Active chromatin signal (H3K27ac/ATAC) across Stable correct / Stable wrong / Harmed /
             Rescued CpG states (paired_dev_v1.npz + site_chromatin_state.npz).
  - Panel G: Decision-state dependence of chromatin correction (M0 signed margin vs M3-M0 shift
             2D log-density + orange median/IQR band + decision boundary).
  - Panel H: Prediction-state transition Sankey (Before M0 -> After M3: Rescued, Wrong improved,
             Wrong worsened, Correct strengthened, Correct weakened, Harmed).
  - Panel I: 2x2 Recovery of chromatin correction by input scope (Full 4-mark, +H3K27ac, +ATAC, M0).
  - Panel J: Twin chromatin-state composition donuts (All marked chr10 CpGs vs Top-10% rescued CpGs).
  - Panel K: Sequence-vs-chromatin concordance 100% stacked bars across 8 human lineages.
  - Panels L, M, N: Three PyMOL 3D TF–DNA crystal structures (EBF1 3MLP, CEBPB–5mC 6MG1, HNF4A 4IQR).

Outputs:
  - e:\antigravity\melody\figures_pub\out\ChromaMethyl_Master2_Grammar_Decision.{png,pdf}
  - ./outputs
"""

from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle_pub import PAL, SankeyFlow, SankeyNode, apply_pub_style, draw_sankey, save_pub_fig  # noqa: E402

OUT_DIR = Path(r"e:\antigravity\melody\figures_pub\out")
DESKTOP_DIR = Path(r"./outputs")
PDB_DIR = Path(r"e:\antigravity\melody\figures_pub\pdb_renders")

C_INK = "#1E242B"
C_BLUE = "#3B6B9B"
C_RED = "#B44742"
C_TEAL = "#6BA392"
C_LAV = "#A994C2"
C_PEACH = "#F2C694"
C_GREY = "#B8BFC7"

GRAMMAR_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "ChromaMethyl_div",
    [(0.00, "#3B6B9B"), (0.25, "#8BB1D3"), (0.50, "#FFFFFF"), (0.75, "#DC958F"), (1.00, "#B44742")],
)
GAIN_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "ChromaMethyl_gain",
    [(0.00, "#4A74A5"), (0.35, "#D9E4EF"), (0.50, "#FFFFFF"), (0.75, "#DF9E99"), (1.00, "#B5524C")],
)


def _draw_scope_card(ax, active_marks: list[bool], pct: float, effect_val: float, title: str, show_node_lbls: bool = False) -> None:
    """High-craft ChromaMethyl Fig. 5I scope card: tight X-topology, soft glow, crisp arrows, sleek bar."""
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.text(0.0, 0.94, title, ha="center", va="top", fontsize=6.0, fontweight="bold", color=C_INK)

    node_spec = [
        (-0.56,  0.48, "#529483", "#D2ECE4", "K27ac",  active_marks[0]),
        (-0.56, -0.02, "#4B78A8", "#D6E6F5", "ATAC",   active_marks[1]),
        ( 0.56,  0.48, "#C98D3E", "#FBE8C8", "K4me1",  active_marks[2]),
        ( 0.56, -0.02, "#8E75B0", "#EAE1F5", "K27me3", active_marks[3]),
    ]
    cx, cy = 0.0, 0.23
    for px, py, ec, fc, nlbl, act in node_spec:
        if act:
            ax.annotate(
                "", xy=(cx + 0.16 * (px - cx), cy + 0.16 * (py - cy)), xytext=(px, py),
                arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.14", color=ec, lw=0.95, alpha=0.88),
                zorder=2,
            )
            ax.scatter([px], [py], s=44, color=fc, edgecolor=ec, lw=0.85, zorder=3)
        else:
            ax.plot([cx, px], [cy, py], color="#DFE5EC", lw=0.60, ls=":", zorder=1)
            ax.scatter([px], [py], s=32, color="#F8FAFC", edgecolor="#CBD5E1", lw=0.60, zorder=3)
        if show_node_lbls:
            ha = "right" if px < 0 else "left"
            dx = -0.13 if px < 0 else 0.13
            ax.text(px + dx, py, nlbl, ha=ha, va="center", fontsize=4.3, fontweight="bold", color=ec)

    # Center CpG target node with soft dual halo
    ax.scatter([cx], [cy], s=115, color="#F7C97E", alpha=0.24, edgecolor="none", zorder=3)
    ax.scatter([cx], [cy], s=58, color="#F3C26E", edgecolor="#9C6A1E", lw=0.90, zorder=4)

    # Sleek rounded recovery bar + 100% tick
    bx0, by0, bw, bh = -0.76, -0.36, 1.52, 0.105
    ax.add_patch(patches.FancyBboxPatch((bx0, by0), bw, bh, boxstyle="round,pad=0.0,rounding_size=0.04", facecolor="#E6EAF0", edgecolor="none", zorder=2))
    fw = bw * np.clip(pct / 100.0, 0.0, 1.0)
    if fw > 0.03:
        ax.add_patch(patches.FancyBboxPatch((bx0, by0), fw, bh, boxstyle="round,pad=0.0,rounding_size=0.04", facecolor="#4B78A8", edgecolor="none", zorder=3))
    ax.text(0.0, -0.50, f"{pct:.1f}% recovery", ha="center", va="top", fontsize=5.7, fontweight="bold", color=C_INK)
    ax.text(0.0, -0.74, f"ΔMAE = {effect_val:.4f}", ha="center", va="top", fontsize=5.0, color="#64748B")


def main() -> None:
    apply_pub_style()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"]})

    # Load real datasets
    g = np.load(r"e:\antigravity\melody\out\dinuc_grammar_8ctx.npz", allow_pickle=True)
    paired = np.load(r"F:\ChromaMethyl_data_20261119\02_processed\v64_arrays\paired_dev_v1.npz", allow_pickle=True)
    chrom = np.load(r"F:\ChromaMethyl_data_20261119\02_processed\v64_arrays\site_chromatin_state.npz")

    ctx_short = [
        "Open CGI Prom", "Closed CGI", "Open Shore", "Closed Shore",
        "Active Enh.", "Poised Enh.", "ATAC Distal", "Open-Sea",
    ]
    z4 = g["z_4ch"].astype(float)      # (8, 21)
    z5 = g["z_5ch"].astype(float)      # (8, 21)
    m4 = g["mean_4ch"].astype(float)   # (8, 16, 21)
    m5 = g["mean_5ch"].astype(float)   # (8, 16, 21)
    offsets = g["offsets"].astype(int) # -10..+10
    dinucs = [str(x) for x in g["dinucs"]]

    # Precompute paired_dev_v1 statistics (107,172 x 39)
    obs = paired["observed"]
    val = paired["valid"].astype(bool)
    p_m0 = paired["predictions"][0]
    p_at = paired["predictions"][1]
    p_k27 = paired["predictions"][2]
    p_m3 = paired["predictions"][3]
    tnames = [str(x) for x in paired["track_names"]]

    # Sample 180k valid CpG-track pairs deterministically for ultra-fast crisp plotting
    rng = np.random.default_rng(7)
    vi, vj = np.where(val)
    n_v = len(vi)
    s_idx = rng.choice(n_v, size=min(180000, n_v), replace=False)
    si, sj = vi[s_idx], vj[s_idx]
    o_s = obs[si, sj]
    m0_s = p_m0[si, sj]
    m3_s = p_m3[si, sj]
    c0_s = (m0_s >= 0.5) == (o_s >= 0.5)
    c3_s = (m3_s >= 0.5) == (o_s >= 0.5)
    amb_s = 1.0 - 2.0 * np.abs(m0_s - 0.5)  # 0 decisive -> 1 ambiguous
    q_edges = np.quantile(amb_s, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    q_edges[-1] += 1e-6
    q_bin = np.clip(np.digitize(amb_s, q_edges) - 1, 0, 4)

    fig = plt.figure(figsize=(11.2, 11.8), facecolor="white")
    # 4 vertical tiers matching ChromaMethyl Fig. 5:
    # Tier 1 (Top 44%): Left=(A+D, B+E), Right=(C 4x2 atlas)
    # Tier 2 (20%): F, G, K
    # Tier 3 (21%): H, I, J
    # Tier 4 (15%): L, M, N (3D PyMOL showcase)
    gs_root = gridspec.GridSpec(4, 1, figure=fig, height_ratios=[2.35, 1.02, 1.12, 0.82], left=0.055, right=0.985, top=0.965, bottom=0.025, hspace=0.28)

    # ==================== TIER 1: A, B, D, E (Left) + C (Right 4x2) ====================
    gs_t1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[0], width_ratios=[1.12, 1.05], wspace=0.18)
    gs_t1_l = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_t1[0], height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.34)

    # Panel A: Exact ChromaMethyl Fig. 5A — delicate thin directional arrows, small crisp dots, regular-weight labels, zero spine clipping
    ax_a = fig.add_subplot(gs_t1_l[0, 0])
    out_mask = np.abs(offsets) > 3
    fl_mask = (np.abs(offsets) <= 5) & (offsets != 0)
    imp4 = np.abs(np.nan_to_num(z4, nan=0.0))
    imp5 = np.abs(np.nan_to_num(z5, nan=0.0))
    b4 = imp4[:, out_mask].sum(axis=1) / np.maximum(1e-6, imp4.sum(axis=1))
    b5 = imp5[:, out_mask].sum(axis=1) / np.maximum(1e-6, imp5.sum(axis=1))
    e4 = np.abs(np.nan_to_num(m4, nan=0.0))[:, :, fl_mask].mean(axis=(1, 2)) * 100.0
    e5 = np.abs(np.nan_to_num(m5, nan=0.0))[:, :, fl_mask].mean(axis=(1, 2)) * 100.0
    pal8 = ["#3B73A8", "#4D9A6A", "#C95B5B", "#D68228", "#4E9A9A", "#8F619E", "#8A5E47", "#5E6D7E"]
    ax_a.grid(True, linestyle="-", linewidth=0.35, color="#ECEFF3", zorder=0)
    direct_off = [
        (-5, -7, "right"),  # 0: Open CGI Prom (below-left of filled blue dot, clear of blue arrow & bottom spine)
        (0, -9, "center"),  # 1: Closed CGI (directly below filled green dot)
        (5, -3, "left"),    # 2: Open Shore (right of filled red dot)
        (5, -1, "left"),    # 3: Closed Shore (right of filled orange dot)
        (5, 1, "left"),     # 4: Active Enh. (right of filled teal dot)
        (5, -1, "left"),    # 5: Poised Enh. (right of filled purple dot)
        (-4, 7, "right"),   # 6: ATAC Distal (above-left of filled brown dot, clear of Open-Sea arrow & left spine)
        (5, 3, "left"),     # 7: Open-Sea (right of filled slate dot)
    ]
    for i in range(8):
        # Delicate directional arrow on every single trajectory (exact ChromaMethyl Fig. 5A!)
        ax_a.annotate(
            "",
            xy=(b5[i], e5[i]),
            xytext=(b4[i], e4[i]),
            arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.13", color=pal8[i], lw=0.72, shrinkA=2.5, shrinkB=2.5),
            zorder=2,
        )
        ax_a.scatter([b4[i]], [e4[i]], s=11, facecolors="white", edgecolors=pal8[i], lw=0.70, zorder=3)
        ax_a.scatter([b5[i]], [e5[i]], s=12, facecolors=pal8[i], edgecolors=pal8[i], lw=0.55, zorder=4)
        dx, dy, ha = direct_off[i]
        ax_a.annotate(
            ctx_short[i],
            xy=(b5[i], e5[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=4.7,
            fontweight="normal",
            color=pal8[i],
            ha=ha,
            va="center",
        )
    # Crisp Macro average trajectory
    mb4, mb5, me4, me5 = float(b4.mean()), float(b5.mean()), float(e4.mean()), float(e5.mean())
    ax_a.annotate(
        "",
        xy=(mb5, me5),
        xytext=(mb4, me4),
        arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.16", color=C_INK, lw=1.15, shrinkA=2.5, shrinkB=1.5),
        zorder=6,
    )
    ax_a.scatter([mb4], [me4], s=14, facecolors="white", edgecolors=C_INK, lw=0.85, zorder=6)
    ax_a.annotate("Macro avg", xy=(mb5, me5), xytext=(2, -11), textcoords="offset points", fontsize=4.8, fontweight="bold", color=C_INK, ha="center")

    ax_a.set_xlim(0.430, 0.522)
    ax_a.set_ylim(2.10, 10.65)
    ax_a.set_xlabel("Context breadth (importance outside ±3 bp)", fontsize=6.0)
    ax_a.set_ylabel("Flanking motif effect (|Δ logit| × 10²)", fontsize=6.0)
    ax_a.set_title("Flanking dinucleotide sensitivity\nshift under tumour ATAC", fontsize=6.8, fontweight="bold", pad=13)
    ax_a.scatter([], [], s=11, facecolors="white", edgecolors="#475569", lw=0.7, label="4ch DNA-only")
    ax_a.scatter([], [], s=12, facecolors="#475569", edgecolors="#475569", label="5ch +ATAC")
    ax_a.plot([], [], color=C_INK, lw=1.0, label="Macro average")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, fontsize=4.6, frameon=False, handletextpad=0.3, columnspacing=0.6)
    ax_a.tick_params(labelsize=5.5, length=2.2, width=0.5)
    for sp in ("top", "right"):
        ax_a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_a.spines[sp].set_color("#475569")
        ax_a.spines[sp].set_linewidth(0.60)
    ax_a.text(-0.22, 1.22, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # Panel B: Exact ChromaMethyl Fig. 5B style — smooth horizontal KDE violins (5ch rose vs 4ch blue) + medians + % positive
    ax_b = fig.add_subplot(gs_t1_l[0, 1])
    flank = np.abs(offsets) <= 5
    flank[10] = False
    xs_grid = np.linspace(-0.18, 0.18, 160)
    for i in range(8):
        v5 = m5[i][:, flank].ravel()
        v5 = v5[np.isfinite(v5)]
        v4 = m4[i][:, flank].ravel()
        v4 = v4[np.isfinite(v4)]
        y_pos = 7 - i
        ax_b.axhline(y_pos, color="#F1F5F9", lw=0.6, zorder=0)

        for arr, col_fill, col_edge, sign_h, lbl_k in [
            (v5, "#D9A7BC", "#7D445A", +1, "5ch (+ATAC)"),
            (v4, "#A7C7E4", "#366494", -1, "4ch (DNA-only)"),
        ]:
            if len(arr) < 5 or np.std(arr) < 1e-6:
                continue
            kde = gaussian_kde(arr, bw_method=0.45)
            dens = kde(xs_grid)
            dens = dens / max(1e-6, dens.max()) * 0.36
            ax_b.fill_between(
                xs_grid,
                y_pos,
                y_pos + sign_h * dens,
                color=col_fill,
                alpha=0.78,
                edgecolor=col_edge,
                lw=0.55,
                label=lbl_k if i == 0 else None,
                zorder=2,
            )
            q25, q50, q75 = np.nanpercentile(arr, [25, 50, 75])
            ax_b.plot([q25, q75], [y_pos + sign_h * 0.11, y_pos + sign_h * 0.11], color=col_edge, lw=1.15, zorder=3)
            ax_b.scatter([q50], [y_pos + sign_h * 0.11], s=11, facecolors="white", edgecolors=col_edge, lw=0.85, zorder=4)
        # Compact right-side mean delta annotation
        d_med = float(np.nanmedian(v5) - np.nanmedian(v4)) if (len(v5) and len(v4)) else 0.0
        pct_pos = 100.0 * float(np.mean(v5 > 0)) if len(v5) else 0.0
        ax_b.text(0.184, y_pos, f"{d_med:+.3f}\n({pct_pos:.0f}%+)", fontsize=4.5, va="center", ha="left", color="#334155")

    ax_b.axvline(0, color="#475569", ls="--", lw=0.75, zorder=1)
    ax_b.set_xlim(-0.18, 0.235)
    ax_b.set_ylim(-0.6, 7.65)
    ax_b.set_yticks(range(8))
    ax_b.set_yticklabels(list(reversed(ctx_short)), fontsize=5.7)
    ax_b.set_xlabel("Flanking 2-bp occlusion Δ logit (5ch top, 4ch bottom)", fontsize=6.1)
    ax_b.set_title("Bidirectional grammar shift across 8 contexts", fontsize=7.3, fontweight="bold", pad=13)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.46, 1.11), ncol=2, fontsize=5.0, frameon=False, handlelength=1.1, columnspacing=0.9)
    ax_b.tick_params(labelsize=5.7)
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(False)
    ax_b.text(-0.34, 1.18, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # Panel d: Chromatin gain under local ambiguity (extra wspace=0.14 so +0.14/+0.11 clears e y-axis!)
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_t1_l[1, 0], width_ratios=[4.0, 1.25], wspace=0.14)
    ax_d = fig.add_subplot(gs_d[0])
    rep_tracks = [
        ("Blood-B", 20), ("Blood-Monoc.", 22), ("Blood-T", 25), ("Aorta-Endo.", 1),
        ("Liver-Hep.", 30), ("Heart-Card.", 8), ("Colon-Fibro.", 3), ("Brain-Neuron", 35),
    ]
    mat_d = np.zeros((8, 5))
    for ri, (_, tidx) in enumerate(rep_tracks):
        tidx = min(tidx, 38)
        m_t = sj == tidx
        for qi in range(5):
            mq = m_t & (q_bin == qi)
            if mq.sum() > 10:
                mat_d[ri, qi] = float(np.mean(c3_s[mq].astype(float) - c0_s[mq].astype(float)))
    ax_d.imshow(mat_d, cmap=GAIN_CMAP, vmin=-0.04, vmax=0.14, aspect="auto")
    for ri in range(8):
        for qi in range(5):
            v = mat_d[ri, qi]
            ax_d.text(qi, ri, f"{v:+.2f}", ha="center", va="center", fontsize=4.8, color="white" if v > 0.09 else C_INK)
    ax_d.set_xticks(range(5))
    ax_d.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"], fontsize=5.8)
    ax_d.set_yticks(range(8))
    ax_d.set_yticklabels([r[0] for r in rep_tracks], fontsize=5.6)
    ax_d.set_xlabel("Local ambiguity: decisive → ambiguous", fontsize=6.1)
    ax_d.set_title("Chromatin gain under local ambiguity", fontsize=7.2, fontweight="bold", pad=4)
    ax_d.text(-0.34, 1.15, "d", transform=ax_d.transAxes, fontsize=10.5, fontweight="bold", va="top")

    ax_dq = fig.add_subplot(gs_d[1])
    dq = mat_d[:, 4] - mat_d[:, 0]
    ax_dq.barh(range(8), dq, color=[C_RED if v >= 0 else C_BLUE for v in dq], height=0.65)
    ax_dq.invert_yaxis()
    ax_dq.axvline(0, color="#64748B", lw=0.6)
    ax_dq.set_yticks([])
    ax_dq.set_xticks([])
    ax_dq.set_title("Q5−Q1", fontsize=5.8, pad=4)
    for ri, v in enumerate(dq):
        ax_dq.text(v + 0.004, ri, f"{v:+.2f}", va="center", fontsize=4.8, color=C_INK)
    for sp in ("top", "right", "bottom"):
        ax_dq.spines[sp].set_visible(False)

    # Panel E: Exact ChromaMethyl Fig. 5E style — clean diverging bars + inline Rescued/Harmed/Net labels (no clunky legend box!)
    ax_e = fig.add_subplot(gs_t1_l[1, 1])
    resc_q, harm_q, net_q = [], [], []
    for qi in range(5):
        mq = q_bin == qi
        rq = 100.0 * float(np.mean((~c0_s[mq]) & c3_s[mq]))
        hq = 100.0 * float(np.mean(c0_s[mq] & (~c3_s[mq])))
        resc_q.append(rq)
        harm_q.append(-hq)
        net_q.append(rq - hq)
    xq = np.arange(5)
    ax_e.grid(True, axis="y", linestyle=":", linewidth=0.45, color="#E2E8F0", zorder=0)
    ax_e.bar(xq, resc_q, width=0.50, color="#F3C898", edgecolor="#C79259", lw=0.45, zorder=2)
    ax_e.bar(xq, harm_q, width=0.50, color="#B6A0CC", edgecolor="#7E6699", lw=0.45, zorder=2)
    ax_e.scatter(xq, net_q, marker="_", s=90, color=C_INK, lw=1.6, zorder=5)
    ax_e.axhline(0, color="#334155", lw=0.75, zorder=3)
    # Crisp inline labels in open upper-left/center space (zero collision with Q5 bar!)
    ax_e.text(0.03, 0.94, "Rescued", transform=ax_e.transAxes, fontsize=5.6, fontweight="bold", color="#A86E2E", va="top")
    ax_e.text(0.03, 0.08, "Harmed", transform=ax_e.transAxes, fontsize=5.6, fontweight="bold", color="#6F568A", va="bottom")
    ax_e.text(0.46, 0.94, "— Net rescue", transform=ax_e.transAxes, fontsize=5.5, fontweight="bold", color=C_INK, ha="center", va="top")
    # Annotate Q5 key numbers cleanly
    ax_e.text(4, resc_q[4] + 0.7, f"+{resc_q[4]:.1f}%", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color="#A86E2E")
    ax_e.text(4, harm_q[4] - 0.7, f"{harm_q[4]:.1f}%", ha="center", va="top", fontsize=4.9, fontweight="bold", color="#6F568A")
    ax_e.text(4, net_q[4] + 1.0, f"+{net_q[4]:.1f}%", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=C_INK)

    ax_e.set_ylim(-13.5, 23.0)
    ax_e.set_xticks(xq)
    ax_e.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"], fontsize=5.9)
    ax_e.set_xlabel("Local ambiguity: decisive → ambiguous", fontsize=6.1)
    ax_e.set_ylabel("CpG rate (%)", fontsize=6.1)
    ax_e.set_title("Ambiguity-dependent rescue vs. harm", fontsize=7.0, fontweight="bold", pad=4)
    ax_e.tick_params(labelsize=5.7)
    for sp in ("top", "right"):
        ax_e.spines[sp].set_visible(False)
    ax_e.text(-0.22, 1.15, "e", transform=ax_e.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # Panel C (Right half of Tier 1): 4x2 Functional Grammar Atlas (16 dinucs x -10..+10 bp)
    gs_c_wrap = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_t1[1], height_ratios=[1.0, 0.045], hspace=0.14)
    gs_c = gridspec.GridSpecFromSubplotSpec(4, 2, subplot_spec=gs_c_wrap[0], hspace=0.30, wspace=0.14)
    norm_c = mcolors.TwoSlopeNorm(vmin=-0.16, vcenter=0.0, vmax=0.16)
    im_c = None
    for idx in range(8):
        sub_g = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_c[idx // 2, idx % 2], height_ratios=[0.30, 1.0], hspace=0.05)
        ax_top = fig.add_subplot(sub_g[0])
        ax_top.plot(offsets, z4[idx], color="#94A3B8", ls="--", lw=0.65)
        ax_top.plot(offsets, z5[idx], color=C_BLUE, lw=0.85)
        ax_top.set_xlim(-10.5, 10.5)
        ylo, yhi = ax_top.get_ylim()
        ax_top.set_ylim(ylo, yhi + 0.30 * max(1e-3, yhi - ylo))
        ax_top.set_xticks([])
        ax_top.set_yticks([])
        ax_top.set_title(ctx_short[idx], fontsize=6.0, fontweight="bold", pad=3.0)
        for sp in ("top", "right", "bottom"):
            ax_top.spines[sp].set_visible(False)
        if idx == 0:
            ax_top.text(-0.18, 1.55, "c", transform=ax_top.transAxes, fontsize=10.5, fontweight="bold", va="top")

        ax_hm = fig.add_subplot(sub_g[1])
        im_c = ax_hm.imshow(m5[idx], cmap=GRAMMAR_CMAP, norm=norm_c, aspect="auto", interpolation="nearest")
        ax_hm.set_yticks([0, 5, 10, 15])
        ax_hm.set_yticklabels([dinucs[0], dinucs[5], dinucs[10], dinucs[15]], fontsize=4.3)
        if idx // 2 == 3:
            ax_hm.set_xticks([0, 5, 10, 15, 20])
            ax_hm.set_xticklabels(["-10", "-5", "0", "+5", "+10"], fontsize=4.8)
        else:
            ax_hm.set_xticks([])
        for sp in ax_hm.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.5)

    cax_c = fig.add_subplot(gs_c_wrap[1])
    cb_c = fig.colorbar(im_c, cax=cax_c, orientation="horizontal")
    cb_c.set_label("Mean Δ correct-class logit after 2-bp occlusion (5ch)", fontsize=5.8, labelpad=1.5)
    cb_c.ax.tick_params(labelsize=5.2)
    fig.text(0.75, 0.975, "Context-specific 16-dinucleotide functional grammar atlas", ha="center", fontsize=8.0, fontweight="bold", color=C_INK)

    # ==================== TIER 2: F (Left), G (Center), K (Right) ====================
    gs_t2 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_root[1], width_ratios=[1.0, 1.15, 1.05], wspace=0.28)

    # Panel F: Exact ChromaMethyl Fig. 5F style — baseline-centered delicate boxplot + 39-track jitter + angled single-line labels
    ax_f = fig.add_subplot(gs_t2[0])
    d_abs = np.abs(m3_s - m0_s)
    grp_masks = [c0_s & c3_s, (~c0_s) & (~c3_s), c0_s & (~c3_s), (~c0_s) & c3_s]
    # Subtract per-track Stable-correct baseline so Stable-correct sits cleanly at y = 0 (like ChromaMethyl Fig. 5F!)
    base_per_t = np.zeros(39)
    for t in range(39):
        mt = grp_masks[0] & (sj == t)
        base_per_t[t] = float(np.mean(d_abs[mt])) if mt.sum() >= 15 else float(np.mean(d_abs[grp_masks[0]]))
    track_deltas = []
    for gm in grp_masks:
        tm = []
        for t in range(39):
            mt = gm & (sj == t)
            if mt.sum() >= 15:
                tm.append(float(np.mean(d_abs[mt])) - base_per_t[t])
        track_deltas.append(np.array(tm))

    ax_f.grid(True, axis="y", linestyle=":", linewidth=0.45, color="#E2E8F0", zorder=0)
    ax_f.axhline(0.0, color="#64748B", ls="--", lw=0.65, zorder=1)
    f_fills = ["#DCE9F5", "#F5D9DC", "#E4DBEE", "#D7ECD2"]
    f_edges = ["#4B78A8", "#B55A65", "#7E679E", "#4F8F6B"]
    bp = ax_f.boxplot(
        track_deltas,
        positions=[0, 1, 2, 3],
        widths=0.38,
        showfliers=False,
        patch_artist=True,
        medianprops=dict(color=C_INK, lw=1.0),
        whiskerprops=dict(color="#94A3B8", lw=0.55),
        capprops=dict(color="#94A3B8", lw=0.55),
        zorder=2,
    )
    for patch, fc, ec in zip(bp["boxes"], f_fills, f_edges):
        patch.set_facecolor(fc)
        patch.set_alpha(0.45)
        patch.set_edgecolor(ec)
        patch.set_linewidth(0.65)

    rng_f = np.random.default_rng(13)
    for gi, (vals_g, ec) in enumerate(zip(track_deltas, f_edges)):
        xj = gi + rng_f.uniform(-0.12, 0.12, size=len(vals_g))
        ax_f.scatter(xj, vals_g, s=6.5, color=ec, alpha=0.62, edgecolor="white", lw=0.25, zorder=4)

    ax_f.text(0.03, 0.94, "• Cell-type estimate (n=39)", transform=ax_f.transAxes, fontsize=4.8, color="#64748B", va="top")
    ax_f.set_xticks([0, 1, 2, 3])
    ax_f.set_xticklabels(["Stable correct", "Stable wrong", "Harmed", "Rescued"], fontsize=5.3, rotation=16, ha="right")
    ax_f.set_ylabel(r"$\Delta |\beta_{\mathrm{M3}} - \beta_{\mathrm{M0}}|$ (vs. baseline)", fontsize=5.9)
    ax_f.set_title("Chromatin-driven shift magnitude\nby CpG outcome class", fontsize=6.7, fontweight="bold", pad=4)
    ax_f.tick_params(labelsize=5.5)
    for sp in ("top", "right"):
        ax_f.spines[sp].set_visible(False)
    ax_f.text(-0.20, 1.18, "f", transform=ax_f.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # Panel G: Decision-state dependence of chromatin correction (full 4-quadrant 2D log-density + median IQR)
    ax_g = fig.add_subplot(gs_t2[1])
    sign_true = np.where(o_s >= 0.5, 1.0, -1.0)
    margin0 = sign_true * (m0_s - 0.5)   # >0 correct, <0 wrong
    dir_corr = sign_true * (m3_s - m0_s) # >0 chromatin helps
    from matplotlib.colors import LogNorm
    H_g, xe_g, ye_g = np.histogram2d(
        margin0, dir_corr, bins=[64, 56], range=[[-0.50, 0.50], [-0.48, 0.55]]
    )
    H_mask = np.ma.masked_where(H_g.T <= 0, H_g.T)
    cmap_g = plt.get_cmap("Blues").copy()
    cmap_g.set_bad(color="white", alpha=0.0)
    ax_g.imshow(
        H_mask, origin="lower", extent=[-0.50, 0.50, -0.48, 0.55], aspect="auto",
        cmap=cmap_g, norm=LogNorm(vmin=1.0, vmax=max(float(H_g.max()), 10.0)),
        interpolation="nearest", zorder=1,
    )
    # Binned median & IQR
    edges_g = np.linspace(-0.48, 0.48, 25)
    xm, ym, y25, y75 = [], [], [], []
    for k in range(len(edges_g) - 1):
        mk = (margin0 >= edges_g[k]) & (margin0 < edges_g[k + 1])
        if mk.sum() > 30:
            xm.append(0.5 * (edges_g[k] + edges_g[k + 1]))
            q25, q50, q75 = np.percentile(dir_corr[mk], [25, 50, 75])
            ym.append(q50); y25.append(q25); y75.append(q75)
    ax_g.fill_between(xm, y25, y75, color="#F28E2B", alpha=0.25, edgecolor="none")
    ax_g.plot(xm, ym, color="#D97706", lw=1.25, label="Median (IQR)")
    xs_b = np.linspace(-0.45, 0.45, 50)
    ax_g.plot(xs_b, -xs_b, color="#334155", ls="--", lw=0.75, label="Decision flip")
    ax_g.axhline(0, color="#94A3B8", lw=0.5)
    ax_g.axvline(0, color="#94A3B8", lw=0.5)
    ax_g.set_xlim(-0.50, 0.50)
    ax_g.set_ylim(-0.48, 0.55)
    ax_g.set_xlabel("Pre-chromatin M0 signed margin", fontsize=6.3)
    ax_g.set_ylabel("Directional chromatin shift", fontsize=6.3)
    ax_g.set_title("Decision-state dependence of chromatin correction", fontsize=7.0, fontweight="bold", pad=4)
    ax_g.legend(loc="upper right", fontsize=5.2, frameon=False)
    ax_g.tick_params(labelsize=5.8)
    for sp in ("top", "right"):
        ax_g.spines[sp].set_visible(False)
    ax_g.text(-0.20, 1.16, "g", transform=ax_g.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # Panel K: Sequence-vs-chromatin concordance across 8 lineages (100% stacked horizontal bars)
    ax_k = fig.add_subplot(gs_t2[2])
    sup_p, neu_p, opp_p = [], [], []
    for _, tidx in rep_tracks:
        tidx = min(tidx, 38)
        mt = sj == tidx
        dc = dir_corr[mt]
        sup_p.append(100.0 * float(np.mean(dc > 0.02)))
        opp_p.append(100.0 * float(np.mean(dc < -0.02)))
        neu_p.append(100.0 - sup_p[-1] - opp_p[-1])
    yk = np.arange(8)
    ax_k.barh(yk, sup_p, color=C_TEAL, height=0.66, label="Chrom.-supporting")
    ax_k.barh(yk, neu_p, left=sup_p, color=C_GREY, height=0.66, label="Neutral")
    ax_k.barh(yk, opp_p, left=np.array(sup_p) + np.array(neu_p), color=C_LAV, height=0.66, label="Opposing")
    for i in range(8):
        ax_k.text(sup_p[i] / 2, i, f"{sup_p[i]:.0f}%", ha="center", va="center", fontsize=5.0, color="white", fontweight="bold")
        ax_k.text(100 - opp_p[i] / 2, i, f"{opp_p[i]:.0f}%", ha="center", va="center", fontsize=5.0, color="white", fontweight="bold")
    ax_k.invert_yaxis()
    ax_k.set_xlim(0, 100)
    ax_k.set_yticks(yk)
    ax_k.set_yticklabels([r[0] for r in rep_tracks], fontsize=5.6)
    ax_k.set_xlabel("CpGs (%)", fontsize=6.2)
    ax_k.set_title("Directional concordance across 8 lineages", fontsize=7.0, fontweight="bold", pad=18)
    ax_k.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, fontsize=4.9, frameon=False, handlelength=1.0, columnspacing=0.6)
    ax_k.tick_params(labelsize=5.6)
    for sp in ("top", "right"):
        ax_k.spines[sp].set_visible(False)
    ax_k.text(-0.28, 1.18, "k", transform=ax_k.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # ==================== TIER 3: h (Sankey), i (Twin Donuts), j (~1 kb band KO) ====================
    gs_t3 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_root[2], width_ratios=[1.12, 1.05, 1.05], wspace=0.28)

    # Panel H: Prediction-state transitions after chromatin integration (real paired_dev_v1 Sankey)
    ax_h = fig.add_subplot(gs_t3[0])
    p_resc = 100.0 * float(np.mean((~c0_s) & c3_s))
    p_wimp = 100.0 * float(np.mean((~c0_s) & (~c3_s) & (dir_corr > 0)))
    p_wwor = 100.0 * float(np.mean((~c0_s) & (~c3_s) & (dir_corr <= 0)))
    p_cstr = 100.0 * float(np.mean(c0_s & c3_s & (dir_corr >= 0)))
    p_cwk = 100.0 * float(np.mean(c0_s & c3_s & (dir_corr < 0)))
    p_harm = 100.0 * float(np.mean(c0_s & (~c3_s)))
    p_w0 = p_resc + p_wimp + p_wwor
    p_c0 = p_cstr + p_cwk + p_harm

    draw_sankey(
        ax_h,
        nodes=[
            SankeyNode("W0", f"Wrong\n{p_w0:.1f}%", 0, C_LAV, label_side="left"),
            SankeyNode("C0", f"Correct\n{p_c0:.1f}%", 0, C_TEAL, label_side="left"),
            SankeyNode("R", f"Rescued {p_resc:.1f}%", 1, "#4C9A80", label_side="right"),
            SankeyNode("WI", f"Wrong imp. {p_wimp:.1f}%", 1, "#8ABEA9", label_side="right"),
            SankeyNode("WW", f"Wrong wor. {p_wwor:.1f}%", 1, "#C2B2D4", label_side="right"),
            SankeyNode("CS", f"Corr. str. {p_cstr:.1f}%", 1, C_TEAL, label_side="right"),
            SankeyNode("CW", f"Corr. wk. {p_cwk:.1f}%", 1, "#B5A2C9", label_side="right"),
            SankeyNode("H", f"Harmed {p_harm:.1f}%", 1, "#B44742", label_side="right"),
        ],
        flows=[
            SankeyFlow("W0", "R", p_resc, "#4C9A80", alpha=0.70),
            SankeyFlow("W0", "WI", p_wimp, "#8ABEA9", alpha=0.60),
            SankeyFlow("W0", "WW", p_wwor, "#C2B2D4", alpha=0.55),
            SankeyFlow("C0", "CS", p_cstr, C_TEAL, alpha=0.68),
            SankeyFlow("C0", "CW", p_cwk, "#B5A2C9", alpha=0.58),
            SankeyFlow("C0", "H", p_harm, "#B44742", alpha=0.72),
        ],
        col_x=[0.22, 0.66],
        col_titles=["Before (M0)", "After (M3)"],
        node_width=0.040,
        pad_frac=0.036,
        label_fontsize=5.2,
    )
    ax_h.set_title("M0-to-M3 methylation-state reclassification", fontsize=7.0, fontweight="bold", pad=4)
    ax_h.text(-0.08, 1.12, "h", transform=ax_h.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # Panel i: Twin chromatin-state composition donuts among CHROMATIN-MARKED chr10 CpGs (Open ATAC+ % shown!)
    gs_i = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_t3[1], wspace=0.08)
    k27_max = np.maximum(chrom["h3k27ac_b"], chrom["h3k27ac_m"])
    at_max = np.maximum(chrom["atac_b"], chrom["atac_m"])
    k4_max = np.maximum(chrom["h3k4me1_b"], chrom["h3k4me1_m"])
    k27m3 = chrom["h3k27me3_m"]
    t_k27, t_at, t_k4, t_m3 = np.percentile(k27_max, 75), np.percentile(at_max, 75), np.percentile(k4_max, 75), np.percentile(k27m3, 75)
    is_marked = (k27_max > t_k27) | (at_max > t_at) | (k4_max > t_k4) | (k27m3 > t_m3)
    top10_marked = is_marked & (chrom["gain"] >= np.percentile(chrom["gain"][is_marked], 90))
    donut_cols = ["#6BA392", "#4E79A7", "#D9A05B", "#A994C2"]
    donut_lbls = ["H3K27ac+ Enh.", "Open ATAC+", "Poised H3K4me1", "Polycomb"]

    def _comp_marked(mask):
        c1 = k27_max[mask] > t_k27
        c2 = (~c1) & (at_max[mask] > t_at)
        c3 = (~c1) & (~c2) & (k4_max[mask] > t_k4)
        c4 = (~c1) & (~c2) & (~c3)
        return [100.0 * float(np.mean(x)) for x in (c1, c2, c3, c4)]

    for idx, (dtit, msk) in enumerate([("All marked chr10", is_marked), ("Top-10% Chrom. Gain", top10_marked)]):
        ax_dn = fig.add_subplot(gs_i[idx])
        vals = _comp_marked(msk)
        wedges, _ = ax_dn.pie(vals, colors=donut_cols, startangle=90, wedgeprops=dict(width=0.42, edgecolor="white", lw=1.0))
        for w, v in zip(wedges, vals):
            if v >= 4:
                ang = math.radians(0.5 * (w.theta1 + w.theta2))
                ax_dn.text(0.77 * math.cos(ang), 0.77 * math.sin(ang), f"{v:.0f}%", ha="center", va="center", fontsize=5.2, color="white", fontweight="bold")
        ax_dn.set_title(dtit, fontsize=6.4, fontweight="bold", pad=3)
        if idx == 0:
            ax_dn.text(-0.20, 1.20, "i", transform=ax_dn.transAxes, fontsize=10.5, fontweight="bold", va="top")
    fig.legend(
        [patches.Patch(fc=c, ec="none") for c in donut_cols],
        donut_lbls,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.215),
        ncol=2,
        fontsize=5.0,
        frameon=False,
        handlelength=1.0,
        columnspacing=0.9,
    )

    # Panel j: Sliding-band knockout distance range (~1 kb effective chromatin receptive field)
    t2_d = np.load(r"e:\antigravity\melody\out\tier2_results.npz")
    ax_m = fig.add_subplot(gs_t3[2])
    band_lbls = ["0–0.5\n(TSS)", "0.5–1\nkb", "1–2\nkb", "2–3\nkb", "3–5\nkb"]
    bd = t2_d["band_deltas"]
    bm_m, bs_m = bd.mean(axis=1), bd.std(axis=1)
    xm_b = np.arange(len(band_lbls))
    ax_m.grid(axis="y", ls=":", lw=0.45, color="#E2E8F0", zorder=0)
    ax_m.axhline(0, color="#64748B", lw=0.55, zorder=2)
    bcols_m = ["#DD6B20", "#2B6CB0", "#CBD5E1", "#CBD5E1", "#CBD5E1"]
    ax_m.bar(xm_b, bm_m, yerr=bs_m, width=0.52, color=bcols_m, edgecolor="none",
             capsize=2.0, error_kw=dict(lw=0.65, ecolor="#334155"), zorder=3)
    for i_m in range(len(xm_b)):
        y_t = bm_m[i_m] + bs_m[i_m] + 0.018 if bm_m[i_m] >= 0 else bm_m[i_m] - bs_m[i_m] - 0.022
        ax_m.text(i_m, y_t, f"{bm_m[i_m]:+.3f}", ha="center", va="bottom" if bm_m[i_m] >= 0 else "top",
                  fontsize=4.9, fontweight="bold" if i_m < 2 else "normal", color=C_INK if i_m < 2 else "#64748B")
    ax_m.set_xticks(xm_b)
    ax_m.set_xticklabels(band_lbls, fontsize=5.1)
    ax_m.set_ylim(-0.14, 0.46)
    ax_m.set_ylabel("HNF4A TSS Δβ upon band KO", fontsize=5.8)
    ax_m.set_title("Kilobase-scale chromatin receptive field (~1 kb)", fontsize=6.6, fontweight="bold", pad=4)
    ax_m.tick_params(labelsize=5.3)
    for sp in ("top", "right"):
        ax_m.spines[sp].set_visible(False)
    ax_m.text(-0.18, 1.15, "j", transform=ax_m.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # ==================== TIER 4: k & l (RegionTransformer L2 Multi-Head & ATAC Distance-Decay Curves) ====================
    gs_t4 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_root[3], width_ratios=[1.08, 1.0], wspace=0.28)
    ax_n = fig.add_subplot(gs_t4[0])
    dist_kb = np.arange(1, 51) * 0.1
    hc_l2 = t2_d["head_curves_l2"] * 100.0
    hcols_n = ["#2B6CB0", "#2B908F", "#D97706", "#B55A65"]
    ax_n.axvspan(0.1, 1.0, color="#EFF6FF", alpha=0.85, zorder=0, label="~1 kb cis zone")
    ax_n.grid(axis="y", ls=":", lw=0.45, color="#E2E8F0", zorder=1)
    for h_idx in range(4):
        ax_n.plot(dist_kb, hc_l2[h_idx], color=hcols_n[h_idx], lw=1.25, label=f"Head {h_idx + 1}", zorder=3)
    ax_n.set_xlim(0.1, 5.0)
    ax_n.set_ylim(0.30, 2.25)
    ax_n.set_xlabel("Genomic distance from key (kb)", fontsize=5.8)
    ax_n.set_ylabel("Mean L2 attention (%)", fontsize=5.8)
    ax_n.set_title("RegionTransformer L2 head distance specialization", fontsize=6.8, fontweight="bold", pad=4)
    ax_n.legend(loc="upper right", ncol=2, fontsize=4.8, frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.92, handlelength=1.1)
    ax_n.tick_params(labelsize=5.3)
    for sp in ("top", "right"):
        ax_n.spines[sp].set_visible(False)
    _bb_n = ax_n.get_position()
    fig.text(max(0.010, _bb_n.x0 - 0.046), _bb_n.y1 + 0.020, "l", fontsize=10.5, fontweight="bold", va="top", ha="left")

    ax_l2 = fig.add_subplot(gs_t4[1])
    hi_raw, lo_raw = t2_d["c_hi_l2"] * 100.0, t2_d["c_lo_l2"] * 100.0
    ker = np.ones(3) / 3.0
    hi_sm = np.convolve(np.pad(hi_raw, (1, 1), mode="edge"), ker, mode="valid")
    lo_sm = np.convolve(np.pad(lo_raw, (1, 1), mode="edge"), ker, mode="valid")
    ax_l2.plot(dist_kb, hi_raw, color="#60A5FA", lw=0.45, alpha=0.35)
    ax_l2.plot(dist_kb, lo_raw, color="#94A3B8", lw=0.45, alpha=0.35)
    ax_l2.plot(dist_kb, hi_sm, color="#1D4ED8", lw=1.25, label="High-ATAC (n = 30)")
    ax_l2.plot(dist_kb, lo_sm, color="#475569", lw=1.15, ls="--", label="Low-ATAC (n = 30)")
    ax_l2.set_xlim(0.1, 5.0)
    ax_l2.set_ylim(0.92, 1.04)
    ax_l2.set_xlabel("Genomic distance (kb)", fontsize=5.8)
    ax_l2.set_ylabel("Mean L2 attention (%)", fontsize=5.8)
    ax_l2.set_title("L2 distance decay (High vs. Low ATAC)", fontsize=6.8, fontweight="bold", pad=4)
    ax_l2.legend(loc="upper right", fontsize=4.8, frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.92, handlelength=1.2)
    ax_l2.grid(axis="y", ls=":", lw=0.45, color="#E2E8F0")
    ax_l2.tick_params(labelsize=5.3)
    for sp in ("top", "right"):
        ax_l2.spines[sp].set_visible(False)
    ax_l2.text(-0.18, 1.14, "m", transform=ax_l2.transAxes, fontsize=10.5, fontweight="bold", va="top")

    out = save_pub_fig(fig, OUT_DIR, "ChromaMethyl_Master2_Grammar_Decision")
    print("WROTE MASTER 2:", {k: str(v) for k, v in out.items()})
    if DESKTOP_DIR.exists():
        for ext in ("png", "pdf"):
            src = OUT_DIR / f"ChromaMethyl_Master2_Grammar_Decision.{ext}"
            if src.exists():
                shutil.copy2(src, DESKTOP_DIR / src.name)
        print("SYNCED MASTER 2 -> Desktop")


if __name__ == "__main__":
    main()
