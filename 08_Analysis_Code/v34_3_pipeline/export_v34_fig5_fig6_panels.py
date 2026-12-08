"""Redraw Fig. 6c (LOCO) and ALL unified Fig. 5 panels (c, f, g, h, k) in ONE cohesive
high-density editorial visual language (zero sparse 6-dot scatters, zero mismatched bar styles!):
  1. New_F6_LOCO_6Cancer_RichMatrix.pdf       — 6 unseen cancers 4-metric tile matrix + ΔSp gain bars
  2. New_F5_CrossDonor_Swap_Matrix.pdf        — 12 directed cross-donor swaps tile+bar matrix
  3. New_F5_External_Normal7_Clean.pdf        — 7/7 external normal cohorts unified paired bars
  4. New_F5_External_CancerWGBS_Unified.pdf   — AML (n=12 w/ per-donor dots) + 3 ENCODE cancer lines unified
  5. New_F5_ErrorRegimes_Heatmap.pdf          — 2x5 Q1-Q5 methylation & CpG-density MAE tile matrix
  6. New_F5_PanelScaling_39Swarm.pdf          — 39-track x 6 panel-size swarm + IQR + trajectory (234 pts!)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"e:\antigravity\melody")
RT = Path(r"F:\ChromaMethyl_data_20261119\02_processed\result_tables")
V33 = ROOT / "bioRxiv_v4_AI" / "v33_dense8"
CROPS = V33 / "crops"
CROPS.mkdir(parents=True, exist_ok=True)

PAL = {
    "blue": "#3B6CB7",
    "blue_dk": "#1E3F7A",
    "blue_lt": "#B9D2EC",
    "teal": "#2E8B7A",
    "teal_dk": "#165C4A",
    "amber": "#D98A2B",
    "coral": "#C95246",
    "purple": "#7E64A8",
    "slate": "#94A3B8",
    "grey": "#CBD5E1",
    "ink": "#1B2028",
    "muted": "#586270",
    "grid": "#E8EDF3",
}


def _set_rc(base: float = 5.6) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": base,
        "axes.titlesize": base + 0.6,
        "axes.titleweight": "bold",
        "axes.labelsize": base - 0.1,
        "xtick.labelsize": base - 0.6,
        "ytick.labelsize": base - 0.6,
        "axes.linewidth": 0.55,
        "axes.edgecolor": "#475569",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _save(fig: plt.Figure, name: str) -> None:
    out = CROPS / f"{name}.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.025, facecolor="white")
    plt.close(fig)
    print(f"  EXPORTED {out.name}", flush=True)


def export_f6_loco_rich_matrix() -> None:
    """Replace sparse 6-dot LOCO scatter with rich 6-cancer 4-metric tile matrix + ΔSp gain bars."""
    _set_rc(5.5)
    taf = json.loads((RT / "tcga_atac_full.json").read_text(encoding="utf-8"))
    rows = []
    for c in taf["loco"]["5ch"]:
        r5, r4 = taf["loco"]["5ch"][c], taf["loco"]["4ch"][c]
        rows.append({
            "cancer": c, "n": int(r5["test_n_patients"]),
            "sp4": float(r4["test_macro_spearman"]), "sp5": float(r5["test_macro_spearman"]),
            "mae4": float(r4["test_macro_mae"]), "mae5": float(r5["test_macro_mae"]),
            "dsp": float(r5["test_macro_spearman"] - r4["test_macro_spearman"]),
        })
    df = pd.DataFrame(rows).sort_values("sp5", ascending=False).reset_index(drop=True)
    n = len(df)

    fig = plt.figure(figsize=(2.85, 2.55), facecolor="white")
    gs = GridSpec(1, 2, width_ratios=[1.55, 1.05], wspace=0.07, top=0.81, bottom=0.14, left=0.22, right=0.98, figure=fig)
    ax_h = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_h)

    cmap_sp = mcolors.LinearSegmentedColormap.from_list("csp", ["#EEF4FC", "#A6CBEB", "#3B77BC", "#1A3F78"])
    cmap_mae = mcolors.LinearSegmentedColormap.from_list("cmae", ["#FFF8F3", "#F7CEB7", "#DC825D", "#9B3424"])

    sp4, sp5 = df["sp4"].to_numpy(), df["sp5"].to_numpy()
    m4, m5 = df["mae4"].to_numpy(), df["mae5"].to_numpy()
    dsp = df["dsp"].to_numpy()

    for i in range(n):
        vals = [
            (cmap_sp(np.clip((sp4[i] - 0.72) / 0.16, 0, 1)), f"{sp4[i]:.3f}", (sp4[i] - 0.72) / 0.16 > 0.62),
            (cmap_sp(np.clip((sp5[i] - 0.72) / 0.16, 0, 1)), f"{sp5[i]:.3f}", (sp5[i] - 0.72) / 0.16 > 0.62),
            (cmap_mae(np.clip((m4[i] - 0.11) / 0.09, 0, 1)), f"{m4[i]:.3f}", (m4[i] - 0.11) / 0.09 > 0.65),
            (cmap_mae(np.clip((m5[i] - 0.11) / 0.09, 0, 1)), f"{m5[i]:.3f}", (m5[i] - 0.11) / 0.09 > 0.65),
        ]
        for j, (col, txt, dark) in enumerate(vals):
            ax_h.add_patch(Rectangle((j - 0.5, i - 0.45), 1.0, 0.90, facecolor=col, edgecolor="white", lw=0.9))
            ax_h.text(j, i, txt, ha="center", va="center", fontsize=4.65,
                      fontweight="bold" if j in (1, 3) else "normal",
                      color="white" if dark else PAL["ink"])

    ax_h.axvline(1.5, color="white", lw=1.6, zorder=4)
    ax_h.set_xlim(-0.5, 3.5); ax_h.set_ylim(n - 0.5, -0.5)
    ax_h.set_xticks([0, 1, 2, 3])
    ax_h.set_xticklabels(["4ch\nSp", "5ch\nSp", "4ch\nMAE", "5ch\nMAE"], fontsize=4.8, fontweight="bold")
    ax_h.xaxis.tick_top()
    ax_h.set_yticks(np.arange(n))
    ax_h.set_yticklabels([f"{r['cancer']}\n(n={r['n']})" for _, r in df.iterrows()], fontsize=4.9, linespacing=0.95)
    ax_h.tick_params(length=0, pad=2.0)
    for spn in ax_h.spines.values():
        spn.set_visible(False)

    ax_b.barh(np.arange(n), dsp, height=0.64, color=PAL["blue"], alpha=0.90, edgecolor="none", zorder=3)
    mean_d = float(dsp.mean())
    ax_b.axvline(mean_d, color=PAL["amber"], lw=1.0, ls="--", zorder=4)
    for i, dv in enumerate(dsp):
        ax_b.text(dv + 0.0025, i, f"+{dv:.3f}", va="center", ha="left", fontsize=4.65, fontweight="bold", color=PAL["blue_dk"])
    ax_b.set_xlim(0.0, 0.125)
    ax_b.set_xticks([0.0, 0.04, 0.08])
    ax_b.set_xticklabels(["0", "+.04", "+.08"], fontsize=4.6)
    ax_b.xaxis.tick_top()
    ax_b.set_xlabel("ΔSp (5ch−4ch)", fontsize=4.8, fontweight="bold", labelpad=3)
    ax_b.xaxis.set_label_position("top")
    ax_b.tick_params(axis="y", left=False, labelleft=False)
    ax_b.tick_params(axis="x", length=2.0, pad=1.5)
    ax_b.grid(True, axis="x", color=PAL["grid"], lw=0.45, zorder=0); ax_b.set_axisbelow(True)
    for s in ("bottom", "right"):
        ax_b.spines[s].set_visible(False)
    ax_b.spines["left"].set_color("#CBD5E1"); ax_b.spines["top"].set_color("#94A3B8")

    fig.suptitle("Unseen-cancer transfer (LOCO, 6/6 wins)", x=0.02, y=0.975, ha="left", fontsize=6.1, fontweight="bold", color=PAL["ink"])
    fig.text(0.50, 0.025, f"Mean 5ch Sp = {sp5.mean():.3f} vs 4ch {sp4.mean():.3f} (mean Δ = +{mean_d:.3f})  |  MAE −0.039 (6/6)",
             ha="center", va="bottom", fontsize=4.55, color=PAL["blue_dk"], fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F1F6FC", ec="#C8DAF0", lw=0.45))
    _save(fig, "New_F6_LOCO_6Cancer_RichMatrix")


def _short_organ(t: str) -> str:
    m = {
        "heart left ventricle": "Heart LV", "body of pancreas": "Pancreas", "pancreas": "Pancreas",
        "thyroid gland": "Thyroid", "upper lobe of left lung": "Lung", "stomach": "Stomach",
    }
    return m.get(t, t.title()[:11])


def export_f5_cross_donor_swap_matrix() -> None:
    """Replace empty diagonal scatter (5c/5d) with crisp 12-pair tile+bar swap stability matrix."""
    _set_rc(5.3)
    df = pd.read_csv(ROOT / "benchmarks" / "entex" / "results" / "encode_19_cross_donor_swap.csv")
    df["lbl"] = df.apply(
        lambda r: f"{_short_organ(r['organ'])} ({r['target_donor'].replace('ENCDO','')[:3]}←{r['chrom_donor'].replace('ENCDO','')[:3]})",
        axis=1,
    )
    df["abs_d"] = df["delta_own_minus_swap"].abs()
    df["xassay"] = df["target_open"] != df["chrom_open"]
    df = df.sort_values(["pred_pearson_r", "sp_own"], ascending=[False, False]).reset_index(drop=True)
    n = len(df)

    fig = plt.figure(figsize=(2.85, 2.25), facecolor="white")
    gs = GridSpec(1, 2, width_ratios=[1.50, 0.90], wspace=0.07, top=0.80, bottom=0.11, left=0.35, right=0.98, figure=fig)
    ax_h = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_h)

    cmap_sp = mcolors.LinearSegmentedColormap.from_list("cs2", ["#EEF4FC", "#A6CBEB", "#3B77BC", "#1A3F78"])
    cmap_r = mcolors.LinearSegmentedColormap.from_list("cr2", ["#EDF8F4", "#9ED9C5", "#2E9278", "#145746"])

    for i, r in df.iterrows():
        o_n = np.clip((r["sp_own"] - 0.60) / 0.20, 0, 1)
        s_n = np.clip((r["sp_cross_donor"] - 0.60) / 0.20, 0, 1)
        p_n = np.clip((r["pred_pearson_r"] - 0.94) / 0.05, 0, 1)
        for j, (col, txt, dark) in enumerate([
            (cmap_sp(o_n), f"{r['sp_own']:.2f}", o_n > 0.58),
            (cmap_sp(s_n), f"{r['sp_cross_donor']:.2f}", s_n > 0.58),
            (cmap_r(p_n),  f"{r['pred_pearson_r']:.3f}", p_n > 0.52),
        ]):
            ax_h.add_patch(Rectangle((j - 0.5, i - 0.45), 1.0, 0.90, facecolor=col, edgecolor="white", lw=0.7))
            ax_h.text(j, i, txt, ha="center", va="center", fontsize=4.25,
                      fontweight="bold" if j == 2 else "normal",
                      color="white" if dark else PAL["ink"])

    ax_h.set_xlim(-0.5, 2.5); ax_h.set_ylim(n - 0.5, -0.5)
    ax_h.set_xticks([0, 1, 2]); ax_h.set_xticklabels(["Own ρ", "Swap ρ", "Pred r"], fontsize=4.65, fontweight="bold")
    ax_h.xaxis.tick_top()
    ax_h.set_yticks(np.arange(n)); ax_h.set_yticklabels(df["lbl"].tolist(), fontsize=4.35)
    ax_h.tick_params(length=0, pad=1.8)
    for spn in ax_h.spines.values():
        spn.set_visible(False)

    bcols = [PAL["amber"] if xa else PAL["blue"] for xa in df["xassay"]]
    ax_b.barh(np.arange(n), df["abs_d"].to_numpy(), height=0.66, color=bcols, alpha=0.85, edgecolor="none", zorder=3)
    for i, dv in enumerate(df["abs_d"].to_numpy()):
        ax_b.text(dv + 0.0012, i, f"{dv:.3f}", va="center", ha="left", fontsize=4.15, color=PAL["ink"])
    ax_b.set_xlim(0.0, 0.036); ax_b.set_xticks([0.0, 0.015, 0.030]); ax_b.set_xticklabels(["0", ".015", ".03"], fontsize=4.3)
    ax_b.xaxis.tick_top(); ax_b.set_xlabel("|Δρ|", fontsize=4.6, fontweight="bold", labelpad=3); ax_b.xaxis.set_label_position("top")
    ax_b.tick_params(axis="y", left=False, labelleft=False); ax_b.tick_params(axis="x", length=1.8, pad=1.4)
    ax_b.grid(True, axis="x", color=PAL["grid"], lw=0.4, zorder=0); ax_b.set_axisbelow(True)
    for s in ("bottom", "right"):
        ax_b.spines[s].set_visible(False)
    ax_b.spines["left"].set_color("#CBD5E1"); ax_b.spines["top"].set_color("#94A3B8")

    fig.suptitle("Cross-donor same-organ swap stability (12 pairs)", x=0.02, y=0.98, ha="left", fontsize=5.75, fontweight="bold", color=PAL["ink"])
    fig.text(0.50, 0.018, f"Mean pred r = {df['pred_pearson_r'].mean():.3f} (BLUEPRINT 6-donor r = 0.93–0.97)  |  ■ Same  ■ ATAC↔DNase",
             ha="center", va="bottom", fontsize=4.05, color=PAL["muted"])
    _save(fig, "New_F5_CrossDonor_Swap_Matrix")


def export_f5_external_normal7_clean() -> None:
    """Unified borderless crisp 7/7 External Normal Cohort Transfer panel."""
    _set_rc(5.5)
    rows = [
        ("GSE110554 B cells",      0.770, 0.836, "Single"),
        ("GSE110554 Monocytes",    0.762, 0.820, "Single"),
        ("BLUEPRINT AML/CLL",      0.463, 0.579, "Single"),
        ("GSE166844 B−M gene",     0.317, 0.455, "Contrast"),
        ("Zenodo Panc. α/β",       0.249, 0.346, "Contrast"),
        ("GSE166844 B−M probe",    0.187, 0.242, "Contrast"),
        ("GSE166844 G−M (28/28)",  0.022, 0.075, "Contrast"),
    ]
    n = len(rows)
    y = np.arange(n)
    m0 = np.array([r[1] for r in rows])
    m3 = np.array([r[2] for r in rows])

    fig, ax = plt.subplots(figsize=(2.85, 2.05), facecolor="white")
    h = 0.35
    ax.barh(y - h / 2, m0, height=h, color=PAL["grey"], edgecolor="none", label="M0 / zero-chrom.", zorder=3)
    bcols = [PAL["blue"] if r[3] == "Single" else PAL["teal"] for r in rows]
    ax.barh(y + h / 2, m3, height=h, color=bcols, edgecolor="none", label="ChromaMethyl M3", zorder=3)
    ax.axhline(2.5, color="#94A3B8", lw=0.65, ls="--", zorder=2)

    for i, (v0, v3, grp) in enumerate(zip(m0, m3, [r[3] for r in rows])):
        c_txt = PAL["blue_dk"] if grp == "Single" else PAL["teal_dk"]
        ax.text(v3 + 0.015, i + h / 2, f"{v3:.3f} (+{v3 - v0:.3f})", va="center", ha="left",
                fontsize=4.55, fontweight="bold", color=c_txt)

    ax.text(1.13, 2.28, "Single-profile", ha="right", va="bottom", fontsize=4.45, fontweight="bold", color=PAL["blue_dk"],
            bbox=dict(fc="#EEF4FC", ec="none", pad=0.22))
    ax.text(1.13, 2.75, "Paired-contrast", ha="right", va="top", fontsize=4.45, fontweight="bold", color=PAL["teal_dk"],
            bbox=dict(fc="#EDF8F4", ec="none", pad=0.22))

    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=4.95)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.15); ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Held-out Spearman ρ (7/7 cohorts improved)", fontsize=5.3)
    ax.set_title("External normal cohort transfer (7/7)", loc="left", pad=13)
    leg = [
        Patch(fc=PAL["grey"], label="M0 / zero-ch"),
        Patch(fc=PAL["blue"], label="M3 single"),
        Patch(fc=PAL["teal"], label="M3 contrast"),
    ]
    ax.legend(handles=leg, loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=3, frameon=False,
              fontsize=4.6, handlelength=0.9, columnspacing=0.65)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(True, axis="x", color=PAL["grid"], lw=0.42, zorder=0); ax.set_axisbelow(True)
    _save(fig, "New_F5_External_Normal7_Clean")


def export_f5_external_cancer_wgbs_unified() -> None:
    """Unify External Primary AML WGBS (n=12 w/ real per-donor dots) + 3 ENCODE Cancer Lines
    into ONE cohesive borderless cobalt/teal editorial chart (eliminating the style clash of 5i vs 5j!).
    """
    _set_rc(5.5)
    cal = json.loads((RT / "tcga_external_calibration.json").read_text(encoding="utf-8"))
    aml_all_donors = np.array([float(r["raw_sp"]) for r in cal["gse152136_per_donor"]])

    groups = ["AML 450K\n(n=12)", "AML all\n(~40k)", "A549\n(lung)", "HepG2\n(liver)", "K562\n(blood)"]
    v_zero = [0.5149, 0.3738, 0.4167, 0.2895, 0.2773]
    v_dna4 = [0.5717, 0.4066, 0.4574, 0.3143, 0.3267]
    v_real = [0.6264, 0.4248, 0.5870, 0.5008, 0.3824]
    # Secondary markers: self-z* for AML (0.6410 / 0.4573); all-CpG for ENCODE lines (0.3869 / 0.3964 / 0.2478)
    v_aux = [0.6410, 0.4573, 0.3869, 0.3964, 0.2478]

    fig, ax = plt.subplots(figsize=(3.15, 2.05), facecolor="white")
    x = np.arange(len(groups), dtype=float)
    w = 0.25
    ax.bar(x - w, v_zero, width=w * 0.90, color=PAL["grey"], edgecolor="none", label="5ch zero-ATAC", zorder=3)
    ax.bar(x,     v_dna4, width=w * 0.90, color="#9FBFE0",   edgecolor="none", label="4ch DNA-only", zorder=3)
    ax.bar(x + w, v_real, width=w * 0.90, color=PAL["blue"], edgecolor="none", label="5ch real ATAC", zorder=3)

    # Overlay AML 12 individual donors on AML all-CpG bar!
    rng = np.random.default_rng(7)
    ax.scatter(1.0 + w + rng.uniform(-0.07, 0.07, len(aml_all_donors)), aml_all_donors,
               s=6.5, color="white", edgecolor=PAL["blue_dk"], lw=0.45, alpha=0.88, zorder=5)
    # Self-z* teal caps for AML; all-CpG diamond markers for ENCODE lines
    ax.scatter([0 + w, 1 + w], v_aux[:2], s=26, marker="^", fc=PAL["teal"], ec="white", lw=0.45,
               label="AML self-z*", zorder=6)
    ax.scatter([2 + w, 3 + w, 4 + w], v_aux[2:], s=22, marker="D", fc="white", ec=PAL["blue_dk"], lw=0.75,
               label="Line all-CpG", zorder=6)

    for i, vr in enumerate(v_real):
        top_y = (max(vr, v_aux[i]) + 0.036) if i < 2 else (vr + 0.022)
        ax.text(i + w, top_y, f"{vr:.3f}", ha="center", va="bottom",
                fontsize=4.55, fontweight="bold", color=PAL["blue_dk"])

    ax.axvline(1.5, color="#94A3B8", lw=0.65, ls="--", zorder=2)
    ax.text(0.5, 0.815, "Primary AML (GSE152136)", ha="center", va="top", fontsize=4.6, fontweight="bold", color=PAL["ink"],
            bbox=dict(fc="#F1F6FC", ec="none", pad=0.22))
    ax.text(3.0, 0.815, "ENCODE WGBS (450K-comp.)", ha="center", va="top", fontsize=4.6, fontweight="bold", color=PAL["ink"],
            bbox=dict(fc="#F1F6FC", ec="none", pad=0.22))

    ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=4.9)
    ax.set_ylim(0.0, 0.85); ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("External WGBS Spearman ρ", fontsize=5.3)
    ax.set_title("External cancer WGBS transfer (AML + 3 cell lines)", loc="left", pad=23)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3, frameon=False,
              fontsize=4.35, handlelength=0.95, handletextpad=0.25, columnspacing=0.80, labelspacing=0.24)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color=PAL["grid"], lw=0.42, zorder=0); ax.set_axisbelow(True)
    _save(fig, "New_F5_External_CancerWGBS_Unified")


def export_f5_error_regimes_heatmap() -> None:
    """Replace sparse 5-point line plot (5h) with crisp 3x5 dual-stratum Error Regime Tile Matrix."""
    _set_rc(5.4)
    es = json.loads((RT / "error_stratification.json").read_text(encoding="utf-8"))
    s89 = es["stratification"]["chr89"]
    mq = s89["mean_methylation_quintile"]
    cq = s89["cpg_density_quintile"]

    rows = [
        ("Meth Q: M0 MAE", [d["M0"]["MAE"] for d in mq], "mae"),
        ("Meth Q: M3 MAE", [d["M3"]["MAE"] for d in mq], "mae"),
        ("Meth Q: ΔMAE",   [d["M3"]["MAE"] - d["M0"]["MAE"] for d in mq], "delta"),
        ("CpG D: M0 MAE",  [d["M0"]["MAE"] for d in cq], "mae"),
        ("CpG D: M3 MAE",  [d["M3"]["MAE"] for d in cq], "mae"),
        ("CpG D: ΔMAE",    [d["M3"]["MAE"] - d["M0"]["MAE"] for d in cq], "delta"),
    ]
    n_r = len(rows)
    cmap_mae = mcolors.LinearSegmentedColormap.from_list("em", ["#FFF9F4", "#F8CFB8", "#DE7E59", "#9A2F22"])
    cmap_imp = mcolors.LinearSegmentedColormap.from_list("ei", ["#165C4A", "#35967C", "#A4DFCA", "#F4FAF7"])

    fig, ax = plt.subplots(figsize=(2.70, 2.05), facecolor="white")
    for i, (rlbl, vals, kind) in enumerate(rows):
        for j, v in enumerate(vals):
            if kind == "mae":
                nv = np.clip((v - 0.07) / 0.20, 0, 1)
                col = cmap_mae(nv)
                dark = nv > 0.60
                txt = f"{v:.3f}"
                if i in (1, 4) and v <= 0.135:
                    txt += "*"
            else:
                nv = np.clip((v + 0.055) / 0.055, 0, 1)  # more negative = deeper green improvement!
                col = cmap_imp(nv)
                dark = nv < 0.36
                txt = f"{v:+.3f}"
            ax.add_patch(Rectangle((j - 0.5, i - 0.46), 1.0, 0.92, facecolor=col, edgecolor="white", lw=0.9))
            ax.text(j, i, txt, ha="center", va="center", fontsize=4.55,
                    fontweight="bold" if i in (1, 2, 4, 5) else "normal",
                    color="white" if dark else PAL["ink"])

    ax.axhline(2.5, color="white", lw=2.2, zorder=4)
    ax.set_xlim(-0.5, 4.5); ax.set_ylim(n_r - 0.5, -0.5)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels(["Q1 / D1\n(low)", "Q2 / D2", "Q3 / D3\n(mid)", "Q4 / D4", "Q5 / D5\n(high)"], fontsize=4.65)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(n_r)); ax.set_yticklabels([r[0] for r in rows], fontsize=4.75)
    ax.tick_params(length=0, pad=2.0)
    for spn in ax.spines.values():
        spn.set_visible(False)
    ax.set_xlabel("* M3 MAE ≤ 0.135 (abs.-β reliable)  |  Teal = M3 error drop", fontsize=4.35, color=PAL["muted"], labelpad=4)
    ax.set_title("Error regimes: methylation & CpG density", loc="left", pad=19, fontsize=5.85, fontweight="bold")
    _save(fig, "New_F5_ErrorRegimes_Heatmap")


def export_f5_panel_scaling_39swarm() -> None:
    """Replace sparse 6-dot line plot (5m) with rich 39-track x 6 panel-size swarm + IQR + Melody-M3 trajectory."""
    _set_rc(5.5)
    pa = json.loads((RT / "panel_ablation.json").read_text(encoding="utf-8"))
    ns = [1, 3, 5, 9, 17, 39]
    clean_map = {int(it["tag"].split("N=")[-1]): [float(t["Spearman"]) for t in it["tracks"]]
                 for it in pa["raw_results"]["panels"]["clean"]}
    m3_meds = {int(it["tag"].split("N=")[-1]): float(it["macro"]["Spearman"])
               for it in pa["raw_results"]["panels"]["m3"]}

    fig, ax = plt.subplots(figsize=(2.45, 2.30), facecolor="white")
    rng = np.random.default_rng(19)
    xs = np.arange(len(ns), dtype=float)
    means_c = []
    for xi, n_val in zip(xs, ns):
        vals = np.array(clean_map[n_val], dtype=float)
        means_c.append(float(vals.mean()))
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax.add_patch(Rectangle((xi - 0.24, q25), 0.48, q75 - q25, fc=PAL["blue_lt"], alpha=0.55, ec=PAL["blue"], lw=0.75, zorder=2))
        ax.plot([xi - 0.24, xi + 0.24], [med, med], color=PAL["ink"], lw=1.25, zorder=5)
        ax.scatter(xi + rng.uniform(-0.16, 0.16, len(vals)), vals, s=5.5, color=PAL["blue"], alpha=0.58, ec="none", zorder=3)
        ax.text(xi, float(vals.max()) + 0.015, f"{vals.mean():.2f}", ha="center", va="bottom",
                fontsize=4.6, fontweight="bold" if n_val == 39 else "normal", color=PAL["blue_dk"])

    ax.plot(xs, means_c, color=PAL["blue_dk"], lw=1.35, marker="o", ms=3.5, label="ChromaMethyl (39 tr.)", zorder=6)
    ax.plot(xs, [m3_meds[n] for n in ns], color=PAL["coral"], lw=1.15, ls="--", marker="s", ms=3.2, label="Melody-M3 macro", zorder=6)

    ax.set_xticks(xs); ax.set_xticklabels([f"N={n}" for n in ns], fontsize=4.9)
    ax.set_xlim(-0.55, len(ns) - 0.45); ax.set_ylim(0.18, 0.90)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Reference panel size (tracks)", fontsize=5.3)
    ax.set_ylabel("Per-track Spearman ρ (n = 39)", fontsize=5.3)
    ax.set_title("Panel-size scaling (N = 1–39)", loc="left", pad=5)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D8DFE8", fontsize=4.6, handlelength=1.1)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color=PAL["grid"], lw=0.42, zorder=0); ax.set_axisbelow(True)
    _save(fig, "New_F5_PanelScaling_39Swarm")


def main() -> None:
    export_f6_loco_rich_matrix()
    export_f5_cross_donor_swap_matrix()
    export_f5_external_normal7_clean()
    export_f5_external_cancer_wgbs_unified()
    export_f5_error_regimes_heatmap()
    export_f5_panel_scaling_39swarm()
    print("\nALL 6 UNIFIED v34.0 FIG. 5 & FIG. 6c PANELS EXPORTED!")


if __name__ == "__main__":
    main()
