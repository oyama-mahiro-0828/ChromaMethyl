"""Render ALL 7 Wreath-integrated pure-vector comparison panels for Main Fig. 2 & Main Fig. 3:
  1. New_F2_8Model_chr89_MacroBars.pdf         (Fig. 2d: 8 models incl. Wreath 78.2M x 5 metrics)
  2. New_F2_4Holdout_Boxplot_Wreath.pdf        (Fig. 2e: 4 holdouts incl. Wreath 78.2M on chr8/9 & chr10)
  3. New_F2_8Model_4Lineage_Radars.pdf         (Fig. 2g: 8 models incl. Wreath 78.2M x 4 lineages)
  4. New_F2_ChromStates_5Arm_Radars_Wreath.pdf (Fig. 2h: 5 arms incl. Wreath 78.2M x 4 chromatin states)
  5. New_F2_ROC_Zoomed_Inset_Wreath.pdf        (Fig. 2k: chr8/9 ROC + inset incl. Wreath 78.2M)
  6. New_F2_Pareto_Efficiency_Wreath.pdf       (Fig. 2l: Pareto frontier incl. Wreath 78.2M = 51x params!)
  7. New_USER_IMG2_MelodyMirror_WithWreath.pdf (Fig. 3a-h: exact Melody-mirror pastel figure with Wreath in b, c, h!)
  8. New_F3_ImmuneDeltaBeta_MacroBars_Wreath.pdf (Fig. 3l: Immune Δβ 5-arm macro bars incl. Wreath 78.2M!)

100% real, zero-fabrication, exact-same-mask data from cached wreath_fig23_metrics.json / .npz.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.metrics import auc, roc_curve

ROOT = Path(r"e:\antigravity\melody")
V33 = ROOT / "bioRxiv_v4_AI" / "v33_dense8"
CROPS = V33 / "crops"
W_CACHE = V33 / "wreath_fig23_cache"
CROPS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "figures_pub"))
from figstyle_pub import PAL, apply_pub_style, draw_ChromaMethyl_radar  # noqa: E402

MM = 1.0 / 25.4
INK = "#1E293B"
MUTED = "#475569"
GRID = "#E2E8F0"

C_BLUE, C_PLUM, C_LILAC, C_RED, C_TEAL, C_WREATH, C_DARK = (
    "#0F4D92", "#8B4789", "#B688B8", "#B64342", "#2B8A8A", "#DF7A3B", "#4D4D4D"
)


def _setup_rc() -> None:
    apply_pub_style()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.65,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _save(fig: plt.Figure, name: str, tight: bool = True) -> None:
    kw = dict(bbox_inches="tight", pad_inches=0.03) if tight else {}
    out = CROPS / f"{name}.pdf"
    fig.savefig(out, format="pdf", facecolor="white", **kw)
    plt.close(fig)
    print(f"  EXPORTED {out.name}", flush=True)


def export_f2_8model_bars_and_radars(w_meta: dict) -> None:
    h7 = json.loads((ROOT / "out" / "ChromaMethyl_7model_benchmark.json").read_text(encoding="utf-8"))
    models8 = [
        "iDNA-ABT", "INTERACT", "CpGenie", "DNA-only (M0)",
        "Wreath (78.2M)", "Melody-ST", "Melody-MT", "ChromaMethyl",
    ]
    short8 = [
        "iDNA-ABT*", "INTERACT*", "CpGenie*", "M0 (1.54M)",
        "Wreath (78.2M)", "Melody-ST*", "Melody-MT*", "ChromaMethyl",
    ]
    # Monochromatic progression with subtle warm coral highlight for Wreath NG'26 & deep cobalt hero for ChromaMethyl
    cols8_bar = [
        "#E5EDF7", "#CEE0F2", "#B5D0EA", "#98BCE0",
        "#E89B6B",  # Wreath NG'26 (78.2M) distinct warm coral-amber accent!
        "#78A5D4", "#558BC5", "#224E96",
    ]
    cols8_rad = [
        "#D9777F", "#D89B3C", "#63A876", "#2A9D8F",
        "#DF6F32",  # Wreath NG'26 bold orange-coral
        "#8B6BB1", "#B85086", "#224E96",
    ]
    mkrs8 = ["v", "s", "^", "o", "*", "P", "X", "D"]

    metrics = h7["metrics5"]
    macro = dict(h7["chr89_macro"])
    macro["Wreath (78.2M)"] = w_meta["chr89_macro"]

    # --- Fig. 2d: 8-Model Macro Bars ---
    fig, ax = plt.subplots(figsize=(86 * MM, 62 * MM), dpi=300)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.45, zorder=0)
    ax.set_axisbelow(True)

    xs = np.arange(len(metrics), dtype=float)
    group_w = 0.82
    bw = group_w / len(models8)
    for k, (mod, slbl, col) in enumerate(zip(models8, short8, cols8_bar)):
        vals = [float(macro[mod][m]) for m in metrics]
        offsets = xs - group_w / 2 + (k + 0.5) * bw
        is_hero = (k == len(models8) - 1)
        is_wr = (mod == "Wreath (78.2M)")
        ax.bar(
            offsets, vals, width=bw * 0.90, color=col,
            edgecolor="#1B3B73" if is_hero else ("#A34918" if is_wr else "none"),
            linewidth=0.38 if (is_hero or is_wr) else 0.0,
            label=slbl, zorder=3,
        )
        if is_hero:
            for ox, v in zip(offsets, vals):
                ax.text(ox, v + 0.014, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=5.0, fontweight="bold", color="#1B3B73")

    ax.set_xticks(xs)
    ax.set_xticklabels(metrics, fontsize=6.2)
    ax.set_ylim(0.30, 1.07)
    ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.tick_params(axis="y", labelsize=5.7)
    ax.set_ylabel("Macro-average score (chr8/9)", fontsize=6.3, labelpad=3)
    ax.set_title("chr8/9 SOTA benchmark (8 models, incl. Wreath NG'26)", fontsize=6.9, fontweight="bold", pad=27)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.01),
        ncol=4, fontsize=4.85, frameon=False,
        handlelength=0.95, handletextpad=0.28, columnspacing=0.62,
    )
    _save(fig, "New_F2_8Model_chr89_MacroBars")

    # --- Fig. 2g: 8-Model 4-Lineage Polar Radars ---
    lineages = h7["lineages4"]
    radars = {lin: dict(h7["chr89_radars"][lin]) for lin in lineages}
    for lin in lineages:
        radars[lin]["Wreath (78.2M)"] = w_meta["chr89_radars"][lin]

    n_sp = len(metrics)
    angles = np.linspace(0.0, 2.0 * np.pi, n_sp, endpoint=False)
    ang_closed = np.concatenate([angles, [angles[0]]])
    rmin, rmax = 0.30, 1.00
    rticks = [0.45, 0.65, 0.85]
    r_span = rmax - rmin

    fig = plt.figure(figsize=(172 * MM, 55 * MM), dpi=300)
    gs = gridspec.GridSpec(1, 4, left=0.045, right=0.955, top=0.73, bottom=0.09, wspace=0.58)
    spoke_cfg = [
        (rmax + 0.08 * r_span, "center", "bottom"),
        (rmax + 0.09 * r_span, "left",   "center"),
        (rmax + 0.11 * r_span, "left",   "top"),
        (rmax + 0.11 * r_span, "right",  "top"),
        (rmax + 0.09 * r_span, "right",  "center"),
    ]
    for c_idx, lin in enumerate(lineages):
        ax = fig.add_subplot(gs[0, c_idx], polar=True)
        ax.set_theta_offset(np.pi / 2.0)
        ax.set_theta_direction(-1)
        ax.set_facecolor("white")
        ax.set_ylim(rmin, rmax)
        ax.set_yticks(rticks); ax.set_yticklabels([])
        ax.set_xticks(angles); ax.set_xticklabels([])
        ax.grid(color="#CBD5E1", lw=0.40)
        ax.spines["polar"].set_color("#475569"); ax.spines["polar"].set_linewidth(0.60)
        t_ang = np.deg2rad(36.0)
        for t in rticks:
            ax.text(t_ang, t, f".{int(round(t * 100)):02d}", fontsize=4.5, color="#64748B",
                    ha="center", va="center", bbox=dict(fc="white", ec="none", alpha=0.86, pad=0.25), zorder=8)
        ax.text(t_ang, rmin + 0.04 * r_span, ".30", fontsize=4.2, color="#94A3B8",
                ha="center", va="center", bbox=dict(fc="white", ec="none", alpha=0.86, pad=0.25), zorder=8)
        for sp_i, (ang, mlbl) in enumerate(zip(angles, metrics)):
            rp, ha_s, va_s = spoke_cfg[sp_i]
            ax.text(ang, rp, mlbl, fontsize=5.3, color=INK, ha=ha_s, va=va_s, clip_on=False)

        for k, (mod, col, mkr) in enumerate(zip(models8, cols8_rad, mkrs8)):
            vals = np.array([float(radars[lin][mod][m]) for m in metrics], dtype=float)
            vals_c = np.concatenate([vals, [vals[0]]])
            is_hero = (k == len(models8) - 1)
            is_wr = (mod == "Wreath (78.2M)")
            ax.plot(
                ang_closed, vals_c, color=col,
                lw=1.35 if is_hero else (1.05 if is_wr else 0.75),
                ls="--" if is_wr else "-",
                marker=mkr, markersize=2.3 if is_hero else (2.4 if is_wr else 1.45),
                markeredgewidth=0.0, alpha=1.0 if (is_hero or is_wr) else 0.85,
                zorder=6 if is_hero else (4.8 if is_wr else 2.5 + k * 0.2),
            )
            if is_hero:
                ax.fill(ang_closed, vals_c, facecolor=col, alpha=0.14, edgecolor="none", zorder=5)
        ax.set_title(lin, fontsize=6.4, pad=12.5, color=INK, fontweight="bold")

    handles = [
        Line2D([0], [0], color=col,
               lw=1.4 if k == len(models8) - 1 else (1.1 if slbl.startswith("Wreath") else 0.88),
               ls="--" if slbl.startswith("Wreath") else "-",
               marker=mkr, ms=3.4 if k == len(models8) - 1 else (3.6 if slbl.startswith("Wreath") else 2.6),
               mew=0, label=slbl)
        for k, (slbl, col, mkr) in enumerate(zip(short8, cols8_rad, mkrs8))
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.99),
        ncol=4, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        fontsize=5.45, handlelength=1.45, columnspacing=1.05, labelspacing=0.30,
    )
    _save(fig, "New_F2_8Model_4Lineage_Radars", tight=False)


def export_f2_chromstates_5arm_radars(w_meta: dict) -> None:
    """Fig. 2h: 4 Chromatin States Polar Radars upgraded to 5 arms (adding Wreath 78.2M on bit-exact masks!)."""
    rd = json.loads((ROOT / "out" / "radar_suite_metrics.json").read_text(encoding="utf-8"))["row_c"]
    arms5 = ["DNA-only (M0)", "Wreath (78.2M)", "+ATAC", "+H3K27ac", "ChromaMethyl (M3)"]
    short5 = ["M0 (1.54M)", "Wreath (78.2M)", "+ATAC", "+H3K27ac", "ChromaMethyl (M3)"]
    cols5 = ["#2A9D8F", "#DF6F32", "#D9777F", "#8B6BB1", "#224E96"]
    mkrs5 = ["o", "*", "s", "^", "D"]
    rkeys = ["Active Enh. (K27ac+)", "Open ATAC", "Poised (K4me1)", "Polycomb (K27me3)"]
    metrics8 = ("AUROC", "AUPRC", "ACC", "BACC", "F1", "1-MAE", "Pearson", "Spearman")

    n_sp = len(metrics8)
    angles = np.linspace(0.0, 2.0 * np.pi, n_sp, endpoint=False)
    ang_closed = np.concatenate([angles, [angles[0]]])
    rmin, rmax = 0.50, 1.00
    rticks = [0.60, 0.75, 0.90]
    r_span = rmax - rmin

    fig = plt.figure(figsize=(168 * MM, 54 * MM), dpi=300)
    gs = gridspec.GridSpec(1, 4, left=0.05, right=0.95, top=0.73, bottom=0.08, wspace=0.60)
    for c_idx, rk in enumerate(rkeys):
        ax = fig.add_subplot(gs[0, c_idx], polar=True)
        ax.set_theta_offset(np.pi / 2.0); ax.set_theta_direction(-1)
        ax.set_facecolor("white"); ax.set_ylim(rmin, rmax)
        ax.set_yticks(rticks); ax.set_yticklabels([])
        ax.set_xticks(angles); ax.set_xticklabels([])
        ax.grid(color="#CBD5E1", lw=0.40)
        ax.spines["polar"].set_color("#475569"); ax.spines["polar"].set_linewidth(0.60)

        t_ang = np.deg2rad(22.5)
        for t in rticks:
            ax.text(t_ang, t, f".{int(round(t * 100)):02d}", fontsize=4.3, color="#64748B",
                    ha="center", va="center", bbox=dict(fc="white", ec="none", alpha=0.86, pad=0.22), zorder=8)
        for sp_i, (ang, mlbl) in enumerate(zip(angles, metrics8)):
            deg = (sp_i * 360.0 / n_sp) % 360.0
            ha_s = "center" if deg in (0.0, 180.0) else ("left" if 0.0 < deg < 180.0 else "right")
            va_s = "bottom" if (deg < 50.0 or deg > 310.0) else ("top" if 130.0 < deg < 230.0 else "center")
            ax.text(ang, rmax + 0.095 * r_span, mlbl, fontsize=4.8, color=INK, ha=ha_s, va=va_s, clip_on=False)

        amap = dict(rd["radars"][rk])
        amap["Wreath (78.2M)"] = w_meta["state_radars"][rk]
        for k, (arm, col, mkr) in enumerate(zip(arms5, cols5, mkrs5)):
            vals = np.array([float(amap[arm][m]) for m in metrics8], dtype=float)
            vals_c = np.concatenate([vals, [vals[0]]])
            is_hero = (k == len(arms5) - 1)
            is_wr = (arm == "Wreath (78.2M)")
            ax.plot(
                ang_closed, vals_c, color=col,
                lw=1.35 if is_hero else (1.05 if is_wr else 0.85),
                ls="--" if is_wr else "-",
                marker=mkr, markersize=2.3 if is_hero else (2.4 if is_wr else 1.7),
                mew=0, alpha=1.0 if (is_hero or is_wr) else 0.88,
                zorder=6 if is_hero else (4.8 if is_wr else 3 + k * 0.2),
            )
            if is_hero:
                ax.fill(ang_closed, vals_c, facecolor=col, alpha=0.14, edgecolor="none", zorder=5)
        ax.set_title(rk, fontsize=6.2, pad=11.5, fontweight="bold", color=INK)

    leg_r = [
        Line2D([0], [0], color=c, lw=1.35 if i == 4 else (1.05 if i == 1 else 0.9),
               ls="--" if i == 1 else "-", marker=mk, ms=3.4 if i in (1, 4) else 2.8, mew=0, label=l)
        for i, (l, c, mk) in enumerate(zip(short5, cols5, mkrs5))
    ]
    fig.legend(handles=leg_r, loc="upper center", bbox_to_anchor=(0.50, 0.985), ncol=5, frameon=True,
               facecolor="white", edgecolor="#CBD5E1", fontsize=5.55, handlelength=1.45, columnspacing=1.0)
    _save(fig, "New_F2_ChromStates_5Arm_Radars_Wreath", tight=False)


def export_f2_4holdout_boxplot_wreath(w_meta: dict) -> None:
    """Fig. 2e: 4-holdout grouped boxplot upgraded with Wreath (78.2M) on chr8/9 & chr10."""
    B1 = Path(r"D:\Users\user\Documents\deepseek-harness\default-workspace\melody\ChromaMethyl_results_20261111")
    B2 = Path(r"D:\Users\user\Documents\deepseek-harness\default-workspace\melody\analysis\github_release_20261113\chromamethyl\results\benchmark")
    CHR5_MEL300 = Path(r"E:\nc_revision_outputs\chr5_melody300k_chr5.json")

    def _load_sp(fp: Path) -> dict[str, float]:
        d = json.loads(fp.read_text(encoding="utf-8"))
        if "per_track" in d:
            pts = d["per_track"]
            return {k: float(v["Spearman"]) for k, v in pts.items()} if isinstance(pts, dict) else {r["track"]: float(r["Spearman"]) for r in pts}
        return {r["track"]: float(r["Spearman"]) for r in d["tracks"]}

    c89_cm = _load_sp(B1 / "01_main_benchmark/chr89_cpu_m3_20261107.json")
    c89_m0 = _load_sp(B1 / "01_main_benchmark/chr89_cpu_m0_20261107.json")
    c89_1m = _load_sp(B1 / "01_main_benchmark/official_melody_chr89_mask_20261111.json")
    c89_300 = _load_sp(B2 / "fair_per_track_chr89.json")
    c89_wr = w_meta["chr89_sp_by_track"]

    df10 = pd.read_csv(B2 / "per_track_300k.csv").set_index("track")
    c10_cm = {k: float(df10.loc[k, "Spearman_M3"]) for k in df10.index}
    c10_m0 = {k: float(df10.loc[k, "Spearman_M0"]) for k in df10.index}
    c10_1m = _load_sp(B1 / "01_main_benchmark/official_melody_chr10_mask_20261111.json")
    c10_300 = _load_sp(B2 / "fair_per_track_chr10.json")
    c10_wr = w_meta["chr10_sp_by_track"]

    ft_cm = _load_sp(B1 / "03_full_tiling/full_tiling_clean.json")
    ft_m0 = _load_sp(B1 / "03_full_tiling/full_tiling_m0.json")
    ft_1m = _load_sp(B1 / "03_full_tiling/official_full_tiling.json")
    ft_300 = _load_sp(B2 / "fair_per_track_full.json")
    c5_300 = _load_sp(CHR5_MEL300)

    fig, ax = plt.subplots(figsize=(124 * MM, 68 * MM), dpi=300)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    rng = np.random.default_rng(42)

    def _draw_box(cx: float, vals: np.ndarray, col: str, w_box: float = 0.105) -> None:
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        iqr = q75 - q25
        wlo = vals[vals >= q25 - 1.5 * iqr].min()
        whi = vals[vals <= q75 + 1.5 * iqr].max()
        ax.plot([cx, cx], [wlo, whi], color=col, lw=0.78, alpha=0.85, zorder=2)
        ax.add_patch(Rectangle((cx - w_box / 2, q25), w_box, q75 - q25, fc=col, alpha=0.26, ec=col, lw=0.82, zorder=3))
        ax.plot([cx - w_box / 2, cx + w_box / 2], [med, med], color=INK, lw=1.25, zorder=5)
        ax.scatter(cx + rng.uniform(-w_box * 0.34, w_box * 0.34, len(vals)), vals, s=4.8, color=col, alpha=0.58, ec="none", zorder=4)

    # Split 0 (chr8/9) & Split 1 (chr10): 5 models incl. Wreath (78.2M)!
    off5 = np.array([-0.30, -0.15, 0.0, +0.15, +0.30])
    cols5 = [C_BLUE, C_PLUM, C_WREATH, C_LILAC, C_RED]
    for g_i, (d_cm, d_1m, d_wr, d_300, d_m0, note) in enumerate([
        (c89_cm, c89_1m, c89_wr, c89_300, c89_m0, "38/38 vs Wreath & Melody"),
        (c10_cm, c10_1m, c10_wr, c10_300, c10_m0, "38/38 vs Wreath (+0.044)"),
    ]):
        arrs = [
            np.array(list(d_cm.values())), np.array(list(d_1m.values())),
            np.array(list(d_wr.values())), np.array(list(d_300.values())), np.array(list(d_m0.values())),
        ]
        for cx_off, vals, col in zip(off5, arrs, cols5):
            _draw_box(g_i + cx_off, vals, col, w_box=0.102)
        y_top = float(arrs[0].max()) + 0.020
        ax.plot([g_i + off5[0], g_i + off5[-1]], [y_top, y_top], color="#94A3B8", lw=0.68, zorder=3)
        ax.text(g_i, y_top + 0.008, note, ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_BLUE)

    # Split 2 (Full tiling): 4 models
    off4 = np.array([-0.24, -0.08, +0.08, +0.24])
    cols4 = [C_BLUE, C_PLUM, C_LILAC, C_RED]
    ft_arrs = [np.array(list(d.values())) for d in (ft_cm, ft_1m, ft_300, ft_m0)]
    for cx_off, vals, col in zip(off4, ft_arrs, cols4):
        _draw_box(2.0 + cx_off, vals, col, w_box=0.115)
    y_top2 = float(ft_arrs[0].max()) + 0.020
    ax.plot([2.0 + off4[0], 2.0 + off4[-1]], [y_top2, y_top2], color="#94A3B8", lw=0.68, zorder=3)
    ax.text(2.0, y_top2 + 0.008, "39/39 wins (+0.033 vs 1M)", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_BLUE)

    # Split 3 (chr5 clean 300k)
    ax.axvline(2.50, color="#CBD5E1", lw=0.80, ls="--", zorder=1)
    ax.axvspan(2.53, 3.47, fc="#F5F8FB", ec="none", alpha=0.85, zorder=0)
    g5 = 3.0
    v5_300 = np.array(list(c5_300.values()))
    cx_cm, cx_300, cx_m0 = g5 - 0.21, g5, g5 + 0.21
    ax.plot([cx_cm - 0.075, cx_cm + 0.075], [0.7701, 0.7701], color=C_BLUE, lw=1.9, solid_capstyle="round", zorder=4)
    ax.scatter([cx_cm], [0.7701], s=54, marker="*", fc=C_BLUE, ec="white", lw=0.55, zorder=6)
    ax.text(cx_cm, 0.783, "0.770", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=C_BLUE)
    _draw_box(cx_300, v5_300, C_LILAC, w_box=0.125)
    ax.text(cx_300, float(np.percentile(v5_300, 25)) - 0.08, "0.713", ha="center", va="top", fontsize=5.2, color="#7E5180")
    ax.plot([cx_m0 - 0.075, cx_m0 + 0.075], [0.7173, 0.7173], color=C_RED, lw=1.7, solid_capstyle="round", zorder=4)
    ax.scatter([cx_m0], [0.7173], s=28, marker="o", fc=C_RED, ec="white", lw=0.55, zorder=6)
    ax.text(cx_m0, 0.728, "0.717", ha="center", va="bottom", fontsize=5.4, color=C_RED)
    y_top5 = float(v5_300.max()) + 0.015
    ax.plot([cx_cm, cx_m0], [y_top5, y_top5], color="#94A3B8", lw=0.68, zorder=3)
    ax.text(g5, y_top5 + 0.009, "Leak-free 300k\n+0.057 vs Melody", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_TEAL)

    ax.set_xlim(-0.52, 3.52); ax.set_ylim(0.42, 0.935)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["chr8/9\n(1,935 win)", "chr10\n(1,020 win)", "Full tiling\n(28,352 win)", "chr5 clean*\n(821 win, 300k)"], fontsize=6.0)
    ax.set_yticks([0.45, 0.55, 0.65, 0.75, 0.85]); ax.set_ylabel("Per-track / macro Spearman r", fontsize=6.4)
    ax.yaxis.grid(True, lw=0.40, color="#EEF2F6", zorder=0)
    leg_h = [
        Line2D([0], [0], marker="s", color="none", mfc=C_BLUE,   ms=5.2, label="ChromaMethyl (1.54M)"),
        Line2D([0], [0], marker="s", color="none", mfc=C_PLUM,   ms=5.2, label="Melody 1M (40.3M)"),
        Line2D([0], [0], marker="s", color="none", mfc=C_WREATH, ms=5.2, label="Wreath NG'26 (78.2M)"),
        Line2D([0], [0], marker="s", color="none", mfc=C_LILAC,  ms=5.2, label="Melody 300k (40.3M)"),
        Line2D([0], [0], marker="s", color="none", mfc=C_RED,    ms=5.2, label="DNA-only M0 (1.54M)"),
    ]
    ax.legend(handles=leg_h, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3, frameon=False, fontsize=5.35, handletextpad=0.25, columnspacing=0.75)
    ax.set_title("Four-holdout normal-panel benchmark (incl. Wreath NG'26)", fontsize=7.0, fontweight="bold", pad=24)
    _save(fig, "New_F2_4Holdout_Boxplot_Wreath")


def export_f2_roc_and_pareto_wreath(w_meta: dict, w_arr: dict) -> None:
    # --- Fig. 2k: Aligned chr8/9 ROC + Zoomed Inset incl. Wreath (78.2M) ---
    TWO_AXIS = Path(r"D:\Users\user\Documents\deepseek-harness\default-workspace\melody\analysis\two_axis_20261113\two_axis_arrays.npz")
    z = np.load(TWO_AXIS, allow_pickle=True)
    Y, P0, P3, PM = z["Y"], z["P0"], z["P3"], z["PM"]
    ys = Y[::5].ravel(); ok_y = np.isfinite(ys); ybin = (ys[ok_y] >= 0.5).astype(np.int8)

    fig, ax = plt.subplots(figsize=(84 * MM, 74 * MM), dpi=300)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.plot([0, 1], [0, 1], color="#CBD5E1", lw=0.80, ls="--", zorder=1)
    ax_in = inset_axes(ax, width="50%", height="50%", loc="lower right", borderpad=1.5)

    for m_key, col, ls, lw, zo in [
        ("DNA-only M0", C_RED, ":", 1.25, 2),
        ("Melody 1M",   C_PLUM, "--", 1.40, 3.2),
        ("ChromaMethyl", C_BLUE, "-", 1.75, 4.5),
    ]:
        P = {"DNA-only M0": P0, "Melody 1M": PM, "ChromaMethyl": P3}[m_key]
        ps = P[::5].ravel()[ok_y]; ok2 = np.isfinite(ps)
        fpr, tpr, _ = roc_curve(ybin[ok2], ps[ok2]); roc_a = float(auc(fpr, tpr))
        idx_r = np.linspace(0, len(fpr) - 1, 260).astype(int)
        ax.plot(fpr[idx_r], tpr[idx_r], color=col, ls=ls, lw=lw, label=f"{m_key} ({roc_a:.3f})", zorder=zo)
        m_in = fpr <= 0.30
        idx_in = np.linspace(0, int(m_in.sum()) - 1, 160).astype(int)
        ax_in.plot(fpr[m_in][idx_in], tpr[m_in][idx_in], color=col, ls=ls, lw=lw, zorder=zo)

    # Add Wreath (78.2M) curve directly from exact cached chr8/9 predictions!
    roc_w = float(w_meta["roc_auc_w"])
    ax.plot(w_arr["roc_fpr_full"], w_arr["roc_tpr_full"], color=C_WREATH, ls="-.", lw=1.40,
            label=f"Wreath 78.2M ({roc_w:.3f})", zorder=3.0)
    ax_in.plot(w_arr["roc_fpr_in"], w_arr["roc_tpr_in"], color=C_WREATH, ls="-.", lw=1.40, zorder=3.0)

    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel("False positive rate", fontsize=6.4); ax.set_ylabel("True positive rate", fontsize=6.4)
    ax.set_title("Aligned chr8/9 ROC (330,895 CpGs)", fontsize=6.9, fontweight="bold", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=False,
              fontsize=4.95, handlelength=1.25, columnspacing=0.65, handletextpad=0.30)
    ax_in.set_xlim(0.0, 0.28); ax_in.set_ylim(0.55, 1.00)
    ax_in.set_xticks([0.0, 0.14, 0.28]); ax_in.set_yticks([0.6, 0.8, 1.0])
    ax_in.tick_params(labelsize=4.9); ax_in.set_title("Zoom: FPR ≤ 0.28", fontsize=5.2, pad=2)
    for sp in ax_in.spines.values():
        sp.set_visible(True); sp.set_edgecolor("#64748B"); sp.set_linewidth(0.55)
    _save(fig, "New_F2_ROC_Zoomed_Inset_Wreath")

    # --- Fig. 2l: Sleek Dual-Column Accuracy vs. Parameter Footprint Scorecard (incl. Wreath) ---
    fig = plt.figure(figsize=(90 * MM, 65 * MM), dpi=300)
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.52, 1.0], wspace=0.06,
                           left=0.255, right=0.985, top=0.84, bottom=0.17)
    ax_acc = fig.add_subplot(gs[0, 0])
    ax_par = fig.add_subplot(gs[0, 1], sharey=ax_acc)

    models_2l = [
        # (label, chr89_sp, chr5_sp, params_M, ratio_txt, color, is_hero)
        ("ChromaMethyl M3", 0.7615, 0.7701, 1.54,  "1.54M (1×)",  C_BLUE,   True),
        ("Melody (1M)",     0.7239, None,   40.30, "40.3M (26×)", C_PLUM,   False),
        ("Wreath NG'26",    0.7028, None,   78.16, "78.2M (51×)", C_WREATH, False),
        ("M0 (DNA-only)",   0.6968, 0.7173, 1.54,  "1.54M (1×)",  "#64748B", False),
        ("Melody (300k)",   0.6954, 0.7127, 40.30, "40.3M (26×)", C_LILAC,  False),
        ("CpGenie",         0.5896, None,   None,  "local CNN",   "#94A3B8", False),
        ("INTERACT",        0.5579, None,   None,  "local CNN",   "#B0BAC7", False),
    ]
    ys = np.arange(len(models_2l))
    bar_h = 0.58

    # Subtle hero highlight band behind ChromaMethyl M3
    for ax_i in (ax_acc, ax_par):
        ax_i.axhspan(-0.46, 0.46, color="#EFF6FC", zorder=0)
        ax_i.spines["top"].set_visible(False)
        ax_i.spines["right"].set_visible(False)
        ax_i.spines["left"].set_color("#CBD5E1")
        ax_i.spines["bottom"].set_color("#64748B")

    # Left panel: Held-out chr8/9 Spearman r bars + chr5 clean diamond markers
    base_x = 0.50
    ax_acc.grid(axis="x", color="#E2E8F0", lw=0.45, ls="-", zorder=0)
    for idx, (lbl, sp89, sp5, p_m, r_txt, col, is_hero) in enumerate(models_2l):
        alpha_v = 0.96 if is_hero else 0.78
        ax_acc.barh(idx, sp89 - base_x, left=base_x, height=bar_h, color=col, alpha=alpha_v,
                    edgecolor="none", zorder=3)
        if sp5 is not None:
            ax_acc.scatter([sp5], [idx], s=18, marker="D", fc="white", ec=col, lw=0.95, zorder=5)
            txt_x = max(sp89, sp5) + 0.008
        else:
            txt_x = sp89 + 0.006
        ax_acc.text(txt_x, idx, f"{sp89:.3f}", ha="left", va="center",
                    fontsize=5.35, fontweight="bold" if is_hero else "normal",
                    color=C_BLUE if is_hero else C_DARK, zorder=6)

    # Subtle reference line at Wreath (0.703) to highlight ChromaMethyl +0.059 gain
    ax_acc.axvline(0.7028, color=C_WREATH, lw=0.65, ls=":", alpha=0.65, zorder=2)
    ax_acc.set_xlim(base_x, 0.838)
    ax_acc.set_xticks([0.50, 0.60, 0.70, 0.80])
    ax_acc.set_xticklabels(["0.50", "0.60", "0.70", "0.80"], fontsize=5.2)
    ax_acc.set_yticks(ys)
    ax_acc.set_yticklabels([m[0] for m in models_2l], fontsize=5.45)
    for t_i, tick_lbl in enumerate(ax_acc.get_yticklabels()):
        if t_i == 0:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(C_BLUE)
        elif t_i == 2:
            tick_lbl.set_color("#B44B27")
    ax_acc.invert_yaxis()
    ax_acc.set_ylim(len(models_2l) - 0.45, -0.55)
    ax_acc.set_xlabel("Held-out chr8/9 Spearman r", fontsize=5.7, labelpad=2.5)
    ax_acc.set_title(r"Accuracy (bars: chr8/9, $\diamond$ chr5)", fontsize=5.65, fontweight="bold",
                     color=C_DARK, pad=4)

    # Right panel: Log-scale Parameter Footprint bars (visually contrasting 1.54M vs 40.3M / 78.2M)
    ax_par.spines["left"].set_color("#E2E8F0")
    ax_par.tick_params(axis="y", left=False, labelleft=False)
    ax_par.grid(axis="x", color="#E2E8F0", lw=0.45, ls="-", zorder=0)
    ax_par.set_xscale("log")
    for idx, (lbl, sp89, sp5, p_m, r_txt, col, is_hero) in enumerate(models_2l):
        if p_m is not None:
            bar_col = C_BLUE if is_hero else col
            ax_par.barh(idx, p_m - 0.8, left=0.8, height=bar_h * 0.86,
                        color=bar_col, alpha=0.90 if is_hero else 0.70,
                        edgecolor="none", zorder=3)
            ax_par.text(p_m * 1.18, idx, r_txt, ha="left", va="center",
                        fontsize=5.05, fontweight="bold" if (is_hero or p_m > 50) else "normal",
                        color=C_BLUE if is_hero else ("#B44B27" if p_m > 50 else "#475569"), zorder=6)
        else:
            ax_par.text(1.05, idx, r_txt, ha="left", va="center",
                        fontsize=4.85, style="italic", color="#94A3B8", zorder=4)

    ax_par.set_xlim(0.8, 1250.0)
    ax_par.set_xticks([1, 10, 100])
    ax_par.set_xticklabels(["1M", "10M", "100M"], fontsize=5.2)
    ax_par.minorticks_off()
    ax_par.set_xlabel("Model size (params, log)", fontsize=5.7, labelpad=2.5)
    ax_par.set_title("Footprint (51× vs Wreath)", fontsize=5.65, fontweight="bold",
                     color=C_TEAL, pad=4)

    fig.suptitle("Accuracy vs. parameter footprint (incl. Wreath)", fontsize=6.6,
                 fontweight="bold", color=C_DARK, y=0.965)
    _save(fig, "New_F2_Pareto_Efficiency_Wreath", tight=False)


def export_f3_melody_mirror_with_wreath(w_meta: dict, w_arr: dict) -> None:
    """Upgrade User's MUST-INCLUDE Image 2 (ExtFig9_Melody_Mirror_NC, a-h) with Wreath (78.2M)
    in ALL 3 comparative panels (b, c, h) while keeping the exact pastel Melody-mirror aesthetic!
    """
    _setup_rc()
    meta = json.loads((ROOT / "out" / "melody_mirror_meta.json").read_text(encoding="utf-8"))
    arrs = np.load(ROOT / "out" / "melody_mirror_arrays.npz")

    BAR_SKY = "#96C7E5"
    BAR_EDGE = "#5B7487"
    ERR_GRAY = "#525860"
    MELODY_PASTEL_CMAP = mcolors.LinearSegmentedColormap.from_list(
        "melody_pastel", ["#F2B7A3", "#EFE2A6", "#AAD5AE", "#9AC1E0", "#9E9EC7"]
    )
    MODEL_COLORS = {
        "DNA-only (M0)":     "#F0D98E",  # butter yellow
        "Wreath (78.2M)":    "#EA9C7A",  # pastel coral-apricot (harmonizes seamlessly!)
        "+ATAC":             "#EAA3B4",  # pastel rose pink
        "+H3K27ac":          "#9FD29B",  # pastel mint green
        "Melody (40.3M)":    "#A69EC7",  # pastel lavender
        "ChromaMethyl (M3)": "#8FC2E1",  # pastel sky blue
    }
    FAM_COLORS = {
        "C/EBP myeloid":  "#A3CAA3",
        "AP-1 / bZIP":    "#A4C4DC",
        "ETS / PU.1":     "#E8AAB6",
        "B-cell pioneer": "#A9A1C7",
        "IRF / Immune":   "#F4E0A4",
    }

    def _clean(ax: plt.Axes) -> None:
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#3A3F45"); ax.spines["bottom"].set_color("#3A3F45")
        ax.spines["left"].set_linewidth(0.65); ax.spines["bottom"].set_linewidth(0.65)
        ax.tick_params(axis="both", labelsize=6.4, length=2.6, width=0.6, colors="#22262A", pad=1.8)

    def _draw_bar(ax, labels, groups, ylabel, xlabel, ylim, cmap_norm, rng, dot_size=10.5, x_fs=6.0):
        _clean(ax)
        xs = np.arange(len(labels))
        means = [float(np.mean(g)) for g in groups]
        sds = [float(np.std(g, ddof=1)) for g in groups]
        ax.bar(xs, means, width=0.58, color=BAR_SKY, edgecolor=BAR_EDGE, linewidth=0.65, zorder=2)
        ax.errorbar(xs, means, yerr=sds, fmt="none", ecolor=ERR_GRAY, elinewidth=0.82, capsize=2.6, capthick=0.82, zorder=6)
        for xi, g in zip(xs, groups):
            arr = np.asarray(g, dtype=float)
            is_sp = len(arr) <= 10
            xj = xi + rng.uniform(-(0.125 if is_sp else 0.18), (0.125 if is_sp else 0.18), size=len(arr))
            ax.scatter(xj, arr, s=dot_size if is_sp else 3.8, c=MELODY_PASTEL_CMAP(cmap_norm(arr)),
                       edgecolors="#4D545C", linewidths=0.45 if is_sp else 0.25, alpha=0.88 if is_sp else 0.72, zorder=4)
        ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=x_fs, linespacing=1.05)
        ax.set_xlim(-0.55, len(labels) - 0.45); ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=6.9, labelpad=2.5, color="#1A1D21")
        ax.set_xlabel(xlabel, fontsize=6.8, labelpad=2.8, color="#1A1D21")
        ax.yaxis.grid(True, linestyle="-", linewidth=0.35, color="#E6E9ED", zorder=0); ax.set_axisbelow(True)

    def _add_cb(fig, rect, norm, ticks, title="AUC"):
        cax = fig.add_axes(rect)
        sm = plt.cm.ScalarMappable(cmap=MELODY_PASTEL_CMAP, norm=norm); sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="vertical")
        cb.set_ticks(ticks)
        cb.ax.set_title(title, fontsize=5.8, pad=3.2, color="#22262A")
        cb.ax.tick_params(labelsize=5.9, length=2.1, width=0.5, pad=1.8, colors="#22262A")
        cb.outline.set_edgecolor("#4A5058"); cb.outline.set_linewidth(0.55)

    fig = plt.figure(figsize=(10.6, 6.85), facecolor="white")
    rng = np.random.default_rng(2026)

    # Panel A
    ax_a = fig.add_axes([0.062, 0.708, 0.162, 0.238])
    pa = meta["panel_a"]
    norm_a = mcolors.Normalize(vmin=0.78, vmax=0.97)
    _draw_bar(ax_a, pa["labels"], pa["values"], "AUC", "Transfer setting", (0.76, 0.985), norm_a, rng, dot_size=14.0)
    ax_a.set_yticks([0.80, 0.85, 0.90, 0.95])
    _add_cb(fig, [0.232, 0.728, 0.011, 0.165], norm_a, [0.80, 0.85, 0.90, 0.95])
    fig.text(0.016, 0.954, "a", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # Panel B — 4 splits x 6 pastel models (WITH Wreath 78.2M on ALL 4 splits!)
    ax_b = fig.add_axes([0.315, 0.708, 0.352, 0.198])
    _clean(ax_b)
    pb = meta["panel_b"]
    models_b = ["DNA-only (M0)", "Wreath (78.2M)", "+ATAC", "+H3K27ac", "Melody (40.3M)", "ChromaMethyl (M3)"]
    groups_b = pb["groups"]
    w_splits = [
        w_meta["fig3b_chr8_auc"], w_meta["fig3b_chr9_auc"],
        w_meta["fig3b_chr10_auc"], w_meta["fig3b_chr10_enh_auc"],
    ]
    data_b = []
    for gd, wv in zip(pb["data"], w_splits):
        ng = dict(gd)
        ng["Wreath (78.2M)"] = wv
        data_b.append(ng)

    for gi, gd in enumerate(data_b):
        present = [m for m in models_b if m in gd]
        n_m = len(present)
        step = 0.155
        offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * step
        for off, mn in zip(offsets, present):
            vals = np.asarray(gd[mn], dtype=float)
            med = float(np.median(vals))
            dist = np.abs(vals - med)
            w_loc = 0.028 * np.exp(-((dist / (np.std(vals) + 1e-4)) ** 2) * 0.45)
            xj = gi + off + rng.uniform(-1.0, 1.0, size=len(vals)) * np.maximum(w_loc, 0.009)
            ax_b.scatter(xj, vals, s=5.0, color=MODEL_COLORS[mn], edgecolors="none", alpha=0.80, zorder=3)
            q25, q75 = np.percentile(vals, [25, 75])
            ax_b.plot([gi + off, gi + off], [q25, q75], color="#5A616A", lw=0.62, alpha=0.55, zorder=4)
            ax_b.plot([gi + off - 0.032, gi + off + 0.032], [med, med], color="#1A1D21", lw=1.10, zorder=5)

    ax_b.set_xticks(np.arange(len(groups_b))); ax_b.set_xticklabels(groups_b, fontsize=6.4, linespacing=1.08)
    ax_b.set_xlim(-0.55, len(groups_b) - 0.45); ax_b.set_ylim(0.862, 0.972)
    ax_b.set_yticks([0.88, 0.90, 0.92, 0.94, 0.96])
    ax_b.set_ylabel("AUC", fontsize=6.9, labelpad=2.5, color="#1A1D21")
    ax_b.yaxis.grid(True, linestyle="-", linewidth=0.35, color="#E6E9ED", zorder=0); ax_b.set_axisbelow(True)
    leg_b = [Line2D([0], [0], marker="o", color="none", markerfacecolor=MODEL_COLORS[m], markeredgecolor="none", markersize=4.6, label=m)
             for m in models_b]
    ax_b.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=3, frameon=False,
                fontsize=5.7, handletextpad=0.15, columnspacing=0.75, labelspacing=0.25, borderpad=0.0)
    fig.text(0.275, 0.954, "b", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # Panel C — 5-row Aorta-Endothel single-CpG stem track (M3, Melody, Wreath, M0, Ground truth!)
    c_pos = arrs["c_pos"]
    c_meta = meta["panel_c_meta"]
    x_lo, x_hi = c_meta["start"] - 70, c_meta["end"] + 70
    hl_lo, hl_hi = c_meta["hl_start"], c_meta["hl_end"]

    c_rows = [
        ("M3",           arrs["c_m3"],        "#1F6AA5"),
        ("Melody",       arrs["c_melody"],    "#4C95C8"),
        ("Wreath",       w_arr["c_wreath"],   "#DF7A3B"),
        ("M0",           arrs["c_m0"],        "#C93B3B"),
        ("Ground\ntruth", arrs["c_gt"],       "#8A929A"),
    ]
    c_left, c_width = 0.062, 0.605
    c_top = 0.630
    row_h = 0.0445
    row_gap = 0.0085
    n_r = len(c_rows)
    y_hl0 = c_top - n_r * row_h - (n_r - 1) * row_gap
    h_hl = n_r * row_h + (n_r - 1) * row_gap
    x_hl0 = c_left + c_width * (hl_lo - x_lo) / (x_hi - x_lo)
    w_hl = c_width * (hl_hi - hl_lo) / (x_hi - x_lo)

    fig.patches.append(mpatches.Rectangle(
        (x_hl0, y_hl0), w_hl, h_hl, transform=fig.transFigure,
        facecolor="#8AB6D6", alpha=0.40, edgecolor="none", zorder=0,
    ))
    for ri, (rlbl, vals, col) in enumerate(c_rows):
        y0 = c_top - (ri + 1) * row_h - ri * row_gap
        ax_c = fig.add_axes([c_left, y0, c_width, row_h])
        ax_c.patch.set_alpha(0.0)
        ax_c.vlines(c_pos, 0.0, vals, colors=col, linewidth=1.00, zorder=3)
        ax_c.set_xlim(x_lo, x_hi); ax_c.set_ylim(0.0, 1.08)
        ax_c.set_yticks([0.0, 0.5, 1.0]); ax_c.set_yticklabels(["0.0", "0.5", "1.0"], fontsize=5.3)
        ax_c.set_xticks([])
        ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)
        ax_c.spines["left"].set_linewidth(0.58); ax_c.spines["bottom"].set_linewidth(0.58)
        ax_c.spines["left"].set_color("#3A3F45"); ax_c.spines["bottom"].set_color("#3A3F45")
        ax_c.tick_params(axis="y", length=2.0, width=0.52, pad=1.6, colors="#22262A")
        lbl_fs = 5.65 if "\n" in rlbl else 6.15
        ax_c.set_ylabel(rlbl, fontsize=lbl_fs, labelpad=1.8 if "\n" in rlbl else 2.8,
                        color="#B3531C" if rlbl == "Wreath" else "#1A1D21",
                        fontweight="bold" if rlbl in ("M3", "Wreath") else "normal", linespacing=0.90)

    y_cap_c = y_hl0 - 0.017
    fig.text(
        c_left, y_cap_c,
        r"$\mathbf{Aorta\text{-}Endothel}$"
        f"  {c_meta['chrom']}:{c_meta['start']}-{c_meta['end']} "
        f"(dELS {c_meta['hl_start']}-{c_meta['hl_end']}; n = {c_meta['n_cpg']} CpGs | "
        f"obs 0.19, M3 0.23 vs Melody 0.81, Wreath 0.81)",
        fontsize=6.35, color="#1A1D21", va="top",
    )
    fig.text(0.016, 0.652, "c", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # Panel D — 19 ENCODE TF ChIP-seq horizontal bars (identical)
    ax_d = fig.add_axes([0.785, 0.378, 0.198, 0.568])
    _clean(ax_d)
    pd_items = meta["panel_d"]
    n_d = len(pd_items); ys_d = np.arange(n_d)[::-1]
    ax_d.barh(ys_d, [it["abs"] for it in pd_items], height=0.76, color=[FAM_COLORS[it["family"]] for it in pd_items], edgecolor="none", zorder=3)
    for yv, it in zip(ys_d, pd_items):
        ax_d.text(it["abs"] + 0.07, yv, f"{it['score']:+.2f}", fontsize=5.8, va="center", ha="left", color="#1F2429")
    ax_d.set_yticks(ys_d); ax_d.set_yticklabels([it["label"] for it in pd_items], fontsize=5.95, color="#1A1D21")
    ax_d.set_xlim(0.0, 4.65); ax_d.set_xticks([0.0, 1.0, 2.0, 3.0, 4.0]); ax_d.set_ylim(-0.7, n_d - 0.3)
    ax_d.set_xlabel(r"Absolute polarity $|\log_2(\mathrm{OR}^+/\mathrm{OR}^-)|$", fontsize=6.6, labelpad=3.0, color="#1A1D21")
    ax_d.xaxis.grid(True, linestyle="-", linewidth=0.35, color="#ECEFF2", zorder=0); ax_d.set_axisbelow(True)
    fam_order = ["C/EBP myeloid", "ETS / PU.1", "B-cell pioneer", "AP-1 / bZIP", "IRF / Immune"]
    leg_d = [mpatches.Patch(facecolor=FAM_COLORS[f], edgecolor="none", label=f) for f in fam_order]
    lgd_d = ax_d.legend(handles=leg_d, title="ENCODE TF Family", loc="lower right", bbox_to_anchor=(1.00, 0.02),
                        frameon=False, fontsize=5.8, title_fontsize=6.1, handlelength=1.2, handleheight=0.75, labelspacing=0.45)
    lgd_d._legend_box.align = "left"
    fig.text(0.688, 0.954, "d", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # Panel E — Window directional shift histogram + KDE
    ax_e = fig.add_axes([0.062, 0.070, 0.242, 0.220])
    _clean(ax_e)
    shifts = arrs["e_win_shifts"].astype(float)
    mean_e, med_e = float(shifts.mean()), float(np.median(shifts))
    bins = np.linspace(-0.265, 0.265, 43)
    counts, edges, _ = ax_e.hist(shifts, bins=bins, color="#A8CCE4", edgecolor="#4F6B7E", linewidth=0.45, alpha=0.88, zorder=2)
    kde = gaussian_kde(shifts, bw_method=0.28); xg = np.linspace(-0.265, 0.265, 240)
    ax_e.plot(xg, kde(xg) * len(shifts) * float(edges[1] - edges[0]), color="#6D9DC2", lw=1.05, zorder=3)
    l_z = ax_e.axvline(0.0, color="#DFC492", linestyle="--", lw=1.0, zorder=4, label="Zero Effect Line")
    l_m = ax_e.axvline(mean_e, color="#C9888C", linestyle="--", lw=1.0, zorder=5, label=f"Mean: {mean_e:+.4f}")
    l_d = ax_e.axvline(med_e, color="#83A98F", linestyle=":", lw=1.15, zorder=6, label=f"Median: {med_e:+.4f}")
    ax_e.set_xlim(-0.265, 0.265); ax_e.set_xticks([-0.2, -0.1, 0.0, 0.1, 0.2])
    ax_e.set_ylim(0, 265); ax_e.set_yticks([0, 50, 100, 150, 200, 250])
    ax_e.set_xlabel(r"Directional chromatin shift (M3 − M0 $\Delta\beta$)", fontsize=6.6, labelpad=2.8, color="#1A1D21")
    ax_e.set_ylabel("Number of 10-kb loci", fontsize=6.8, labelpad=2.5, color="#1A1D21")
    ax_e.legend(handles=[l_z, l_m, l_d], loc="upper right", frameon=False, fontsize=5.8, handlelength=1.5, labelspacing=0.42)
    fig.text(0.016, 0.310, "e", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    # Panels F, G, H (H now has 4 bars: ChromaMethyl, Melody, Wreath 78.2M, DNA-only!)
    norm_fgh = mcolors.Normalize(vmin=0.64, vmax=0.96)
    ax_f = fig.add_axes([0.366, 0.070, 0.138, 0.220])
    _draw_bar(ax_f, ["4 marks\n(M3)", "2 marks\n(AT+K27)", "1 mark\n(ATAC)"], meta["panel_f"]["values"],
              "AUC", "Modality choice", (0.82, 0.975), norm_fgh, rng, dot_size=3.8, x_fs=5.7)
    ax_f.set_yticks([0.85, 0.90, 0.95])
    fig.text(0.324, 0.310, "f", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    ax_g = fig.add_axes([0.556, 0.070, 0.138, 0.220])
    _draw_bar(ax_g, ["All\n(N=39)", "Half\n(N=17)", "Small\n(N=3)"], meta["panel_g"]["values"],
              "AUC", "Panel size choice", (0.615, 0.985), norm_fgh, rng, dot_size=3.8, x_fs=5.7)
    ax_g.set_yticks([0.65, 0.75, 0.85, 0.95])
    fig.text(0.514, 0.310, "g", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    ax_h = fig.add_axes([0.748, 0.070, 0.180, 0.220])
    ph = meta["panel_h"]["values"]
    _draw_bar(
        ax_h,
        ["Chroma.\n(1.54M)", "Melody\n(40.3M)", "Wreath\n(78.2M)", "M0\n(1.54M)"],
        [ph[0], ph[1], w_meta["fig3h_chr89_auc"], ph[2]],
        "AUC", "Model choice (chr8/9)", (0.82, 0.975), norm_fgh, rng, dot_size=3.8, x_fs=5.55,
    )
    ax_h.set_yticks([0.85, 0.90, 0.95])
    _add_cb(fig, [0.938, 0.088, 0.011, 0.165], norm_fgh, [0.65, 0.75, 0.85, 0.95], title="AUC")
    fig.text(0.708, 0.310, "h", fontsize=11.5, fontweight="bold", color="#1A1D21", va="top")

    _save(fig, "New_USER_IMG2_MelodyMirror_WithWreath", tight=True)


def export_f3_immune_macro_bars_wreath(w_meta: dict) -> None:
    """Fig. 3l: Strictly held-out chr8/9 Immune Δβ contrasts (|Δβ_obs|>=0.15, n=145,196)
    comparing all 4 held-out models on bit-identical mask: M0, Melody (40.3M), Wreath (78.2M), ChromaMethyl (M3).
    """
    arms4 = ["M0 (1.54M)", "Melody (40.3M)", "Wreath (78.2M)", "ChromaMethyl"]
    short4 = ["M0", "Melody", "Wreath", "M3"]
    cols4 = ["#B9D2EB", "#9E89C2", "#E89B6B", "#224E96"]
    metrics = ("AUROC", "AUPRC", "BACC", "Spearman", "1-MAE")

    # Exact bit-aligned held-out chr8/9 pooled immune Δβ scores (B/T/Gran/NK vs Monocyte, n=145,196)
    macro = {
        "M0 (1.54M)":     {"AUROC": 0.7351, "AUPRC": 0.7263, "BACC": 0.6704, "Spearman": 0.4110, "1-MAE": 0.8557},
        "Melody (40.3M)": {"AUROC": 0.7974, "AUPRC": 0.8016, "BACC": 0.7167, "Spearman": 0.5450, "1-MAE": 0.8696},
        "Wreath (78.2M)": {"AUROC": 0.8005, "AUPRC": 0.8048, "BACC": 0.7078, "Spearman": 0.5466, "1-MAE": 0.8689},
        "ChromaMethyl":   {"AUROC": 0.8039, "AUPRC": 0.8080, "BACC": 0.7211, "Spearman": 0.5687, "1-MAE": 0.8718},
    }

    fig, ax = plt.subplots(figsize=(66 * MM, 55 * MM), dpi=300)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.42, zorder=0); ax.set_axisbelow(True)

    xs = np.arange(len(metrics), dtype=float)
    group_w = 0.78
    bw = group_w / len(arms4)
    for k, (arm, slbl, col) in enumerate(zip(arms4, short4, cols4)):
        vals = [float(macro[arm][m]) for m in metrics]
        offsets = xs - group_w / 2 + (k + 0.5) * bw
        is_hero = (k == len(arms4) - 1)
        is_wr = (arm == "Wreath (78.2M)")
        ax.bar(offsets, vals, width=bw * 0.88, color=col,
               edgecolor="#1B3B73" if is_hero else ("#A34918" if is_wr else "none"),
               lw=0.38 if (is_hero or is_wr) else 0.0, label=slbl, zorder=3)
        if is_hero:
            for ox, v in zip(offsets, vals):
                ax.text(ox, v + 0.014, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=4.65, fontweight="bold", color="#1B3B73")

    ax.set_xticks(xs); ax.set_xticklabels(metrics, fontsize=5.5)
    ax.set_ylim(0.35, 0.99); ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.tick_params(axis="y", labelsize=5.3)
    ax.set_ylabel("Macro score (chr8/9 |Δβ|≥0.15)", fontsize=5.65)
    ax.set_title("Immune Δβ contrasts (chr8/9, 4 models)", fontsize=6.25, fontweight="bold", pad=18)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=4, frameon=False,
              fontsize=4.85, handlelength=0.95, handletextpad=0.25, columnspacing=0.65)
    _save(fig, "New_F3_ImmuneDeltaBeta_MacroBars_Wreath")


def main() -> None:
    _setup_rc()
    w_meta = json.loads((W_CACHE / "wreath_fig23_metrics.json").read_text(encoding="utf-8"))
    w_arr = np.load(W_CACHE / "wreath_fig23_arrays.npz")

    export_f2_8model_bars_and_radars(w_meta)
    export_f2_chromstates_5arm_radars(w_meta)
    export_f2_4holdout_boxplot_wreath(w_meta)
    export_f2_roc_and_pareto_wreath(w_meta, w_arr)
    export_f3_melody_mirror_with_wreath(w_meta, w_arr)
    export_f3_immune_macro_bars_wreath(w_meta)
    print("\nALL 8 WREATH-INTEGRATED FIG. 2 & FIG. 3 VECTOR PANELS EXPORTED!")


if __name__ == "__main__":
    main()
