#!/usr/bin/env python3
"""Supplementary Figure 4 (Nature Methods Style):
Row 1: Mark ablation heatmap (separate MAE scale), Negative shuffle controls (Sp & MAE),
       and ChromaMethyl (clean) vs. Melody-M3 mark-addition scaling.
Row 2: Reference-panel size scaling (N=1..39), Target-cell-type context conditioning,
       and Spearman-MAE Pareto frontier across all ablation & shuffle runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figstyle_pub import (
    CMAP_BIOPHYS_SEQ,
    CMAP_BIOPHYS_WARM,
    DOUBLE_COL_W,
    PAL,
    add_heatmap_cell_grid,
    apply_pub_style,
    place_aligned_panel_labels,
    save_pub_fig,
)


def _extract_runs(obj):
    out = []
    if isinstance(obj, dict):
        if "tag" in obj and "macro" in obj and isinstance(obj["macro"], dict):
            m = obj["macro"]
            if "Spearman" in m:
                out.append((str(obj["tag"]), float(m["Spearman"]), float(m.get("AUC", np.nan)), float(m.get("MAE", np.nan))))
        else:
            for v in obj.values():
                out.extend(_extract_runs(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_extract_runs(v))
    return out


def _clean_tag(t: str) -> str:
    explicit = {
        "collapse_identity": "Identity collapse",
        "celltype_permute_roll": "Cell-type roll perm.",
        "celltype_randperm": "Cell-type rand. perm.",
        "mark_permute": "Mark permutation",
        "window_shuffle": "Window shuffle",
        "marks:none": "DNA only (no marks)",
        "marks:atac": "+ATAC",
        "marks:atac+h3k27ac": "+ATAC+K27ac",
        "marks:atac+h3k27ac+h3k4me1": "+ATAC+K27ac+K4me1",
        "marks:atac+h3k27ac+h3k4me1+h3k27me3": "4 marks (no K4me3)",
        "baseline_full_panel_all_marks": "Full panel (all marks)",
    }
    if t in explicit:
        return explicit[t]
    return (
        t.replace("marks:", "").replace("panels:", "")
        .replace("h3k27ac", "K27ac").replace("h3k4me1", "K4me1").replace("h3k27me3", "K27me3")
        .replace("atac", "ATAC").replace("_", " ")
    )[:22]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation-json", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\panel_ablation.json")
    ap.add_argument("--shuffle-json", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\shuffle_control.json")
    ap.add_argument("--out-dir", default=r"e:\antigravity\melody\figures_pub\out")
    args = ap.parse_args()

    apply_pub_style()
    pa = json.loads(Path(args.ablation_json).read_text(encoding="utf-8"))
    sc = json.loads(Path(args.shuffle_json).read_text(encoding="utf-8"))

    raw = pa["raw_results"]
    full_clean = _extract_runs(raw.get("full", {}).get("clean", []))
    marks_clean = _extract_runs(raw.get("marks", {}).get("clean", []))
    marks_m3 = _extract_runs(raw.get("marks", {}).get("m3", []))
    full_m3 = _extract_runs(raw.get("full", {}).get("m3", []))
    panels_clean = _extract_runs(raw.get("panels", {}).get("clean", []))
    panels_m3 = _extract_runs(raw.get("panels", {}).get("m3", []))

    fig = plt.figure(figsize=(DOUBLE_COL_W, 4.75))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.08, 1.12, 1.05], hspace=0.46, wspace=0.52)

    # ── Panel a: Mark ablation heatmap (separate Sp/AUC blue vs. MAE warm coral scale) ──
    ax_a = fig.add_subplot(gs[0, 0])
    seen, marks_all = set(), []
    for item in full_clean[:1] + marks_clean:
        if item[0] not in seen:
            seen.add(item[0])
            marks_all.append(item)
    marks_all = sorted(marks_all, key=lambda x: x[1], reverse=True)
    raw_m = np.array([[x[1], x[2], x[3]] for x in marks_all])

    # Render cols 0-1 in steel-blue, col 2 (MAE) in warm coral-red
    norm_sp = np.zeros((len(marks_all), 2))
    for j in range(2):
        cv = raw_m[:, j]
        norm_sp[:, j] = (cv - np.nanmin(cv)) / max(np.nanmax(cv) - np.nanmin(cv), 1e-9)
    mae_col = raw_m[:, 2:3]
    norm_mae = (mae_col - np.nanmin(mae_col)) / max(np.nanmax(mae_col) - np.nanmin(mae_col), 1e-9)

    ax_a.imshow(norm_sp, cmap=CMAP_BIOPHYS_SEQ, vmin=-0.10, vmax=1.20, aspect="auto",
                extent=[-0.5, 1.5, len(marks_all) - 0.5, -0.5])
    ax_a.imshow(norm_mae, cmap=CMAP_BIOPHYS_WARM, vmin=-0.10, vmax=1.20, aspect="auto",
                extent=[1.5, 2.5, len(marks_all) - 0.5, -0.5])
    for i in range(len(marks_all)):
        for j in range(3):
            is_dark = (norm_sp[i, j] > 0.68) if j < 2 else (norm_mae[i, 0] > 0.68)
            ax_a.text(j, i, f"{raw_m[i, j]:.3f}", ha="center", va="center", fontsize=4.6,
                      color=PAL["white"] if is_dark else PAL["ink"],
                      fontweight="bold" if i == 0 else "normal")
    ax_a.axvline(1.5, color=PAL["white"], lw=1.2, zorder=4)
    ax_a.set_xlim(-0.5, 2.5)
    ax_a.set_ylim(len(marks_all) - 0.5, -0.5)
    ax_a.set_xticks([0, 1, 2])
    ax_a.set_xticklabels(["Sp (↑)", "AUC (↑)", "MAE (↓)"], fontsize=4.8)
    ax_a.set_yticks(np.arange(len(marks_all)))
    ax_a.set_yticklabels([_clean_tag(x[0]) for x in marks_all], fontsize=4.6)
    add_heatmap_cell_grid(ax_a, len(marks_all), 3, lw=0.50)
    ax_a.set_xlabel("Separate scales: blue (↑) | coral (↓)", fontsize=4.4, color=PAL["muted"])
    ax_a.set_title("Mark ablation (ChromaMethyl)", loc="left", pad=5)

    # ── Panel b: Negative shuffle controls (paired Sp vs MAE lollipop) ──
    ax_b = fig.add_subplot(gs[0, 1])
    shuf_items = [
        ("Intact M3", float(sc["macros"]["intact_M3"]), float(sc["results"]["intact_M3"]["macro_mae"]), PAL["blue"]),
        ("Collapse identity", float(sc["results"]["collapse_identity"]["macro_spearman"]), float(sc["results"]["collapse_identity"]["macro_mae"]), "#64748B"),
        ("Cell-type roll", float(sc["results"]["celltype_permute_roll"]["macro_spearman"]), float(sc["results"]["celltype_permute_roll"]["macro_mae"]), "#64748B"),
        ("M0 (DNA-only)", float(sc["macros"]["M0_DNA_only"]), float(sc["results"]["M0_DNA_only"]["macro_mae"]), PAL["grey"]),
        ("Cell-type rand.", float(sc["results"]["celltype_randperm"]["macro_spearman"]), float(sc["results"]["celltype_randperm"]["macro_mae"]), "#94A3B8"),
        ("Mark permute", float(sc["results"]["mark_permute"]["macro_spearman"]), float(sc["results"]["mark_permute"]["macro_mae"]), "#94A3B8"),
        ("Window shuffle", float(sc["results"]["window_shuffle"]["macro_spearman"]), float(sc["results"]["window_shuffle"]["macro_mae"]), PAL["coral"]),
    ]
    yb = np.arange(len(shuf_items))
    for i, (lbl, sp_v, mae_v, col) in enumerate(shuf_items):
        ax_b.plot([mae_v, sp_v], [i, i], color="#CBD5E1", lw=1.2, zorder=2)
        ax_b.scatter([sp_v], [i], s=26, color=col, edgecolor=PAL["white"], lw=0.6, zorder=4,
                     label="Spearman r (↑)" if i == 0 else None)
        ax_b.scatter([mae_v], [i], s=22, marker="D", color=PAL["coral"] if i != 6 else "#991B1B",
                     edgecolor=PAL["white"], lw=0.5, zorder=4, label="MAE (↓)" if i == 0 else None)
        ax_b.text(max(sp_v, mae_v) + 0.02, i, f"{sp_v:.3f}", va="center", ha="left", fontsize=4.3,
                  color=PAL["blue_dark"] if i == 0 else PAL["muted"])
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([x[0] for x in shuf_items], fontsize=4.6)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.08, 0.88)
    ax_b.xaxis.grid(True, lw=0.40, color="#EEF2F6", zorder=0)
    ax_b.set_xlabel("Correlation / Error value")
    ax_b.set_title("Negative shuffle controls", loc="left", pad=5)
    ax_b.legend(loc="lower right", fontsize=4.2, frameon=False, handletextpad=0.3)

    # ── Panel c: ChromaMethyl (clean) vs Melody-M3 mark addition trajectory ──
    ax_c = fig.add_subplot(gs[0, 2])
    mark_order = [
        ("marks:none", "None"),
        ("marks:atac", "+ATAC"),
        ("marks:atac+h3k27ac", "+K27ac"),
        ("marks:atac+h3k27ac+h3k4me1", "+K4me1"),
        ("marks:atac+h3k27ac+h3k4me1+h3k27me3", "+K27me3"),
        ("baseline_full_panel_all_marks", "Full"),
    ]
    c_dict = {x[0]: x[1] for x in full_clean[:1] + marks_clean}
    m_dict = {x[0]: x[1] for x in full_m3[:1] + marks_m3}
    xc = np.arange(len(mark_order))
    yc_clean = [c_dict.get(k, np.nan) for k, _ in mark_order]
    yc_m3 = [m_dict.get(k, np.nan) for k, _ in mark_order]
    ax_c.fill_between(xc, yc_m3, yc_clean, color="#BFDBFE", alpha=0.35, zorder=1, label="Clean gain")
    ax_c.plot(xc, yc_clean, "-o", color=PAL["blue"], lw=1.4, ms=4.2, label="ChromaMethyl", zorder=4)
    ax_c.plot(xc, yc_m3, "--s", color=PAL["coral"], lw=1.1, ms=3.5, label="Melody-M3", zorder=3)
    for i, (vc, vm) in enumerate(zip(yc_clean, yc_m3)):
        if np.isfinite(vc):
            if i == 0:
                ax_c.text(i, vc - 0.014, f"{vc:.3f}", ha="center", va="top", fontsize=3.9, color=PAL["blue_dark"])
            elif i == 2:
                ax_c.text(i - 0.08, vc + 0.012, f"{vc:.3f}", ha="right", va="bottom", fontsize=3.9, color=PAL["blue_dark"])
            else:
                ax_c.text(i, vc + 0.011, f"{vc:.3f}", ha="center", va="bottom", fontsize=3.9, color=PAL["blue_dark"])
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in mark_order], fontsize=4.4, rotation=28, ha="right")
    ax_c.set_ylim(0.50, 0.79)
    ax_c.yaxis.grid(True, lw=0.40, color="#EEF2F6", zorder=0)
    ax_c.set_ylabel("Macro Spearman r")
    ax_c.set_title("Sequential mark addition", loc="left", pad=5)
    ax_c.legend(loc="lower right", fontsize=4.2, frameon=False)

    # ── Panel d: Reference-panel size scaling (N = 1..39) ──
    ax_d = fig.add_subplot(gs[1, 0])
    def _parse_panels(runs, full_r):
        pts = {}
        for tag, sp, auc, mae in runs:
            if "N=" in tag:
                pts[int(tag.split("N=")[-1])] = (sp, auc, mae)
        if full_r:
            pts[39] = (full_r[0][1], full_r[0][2], full_r[0][3])
        ns = sorted(pts.keys())
        return ns, [pts[n][0] for n in ns], [pts[n][2] for n in ns]

    ns_c, sp_c, mae_c = _parse_panels(panels_clean, full_clean)
    ns_m, sp_m, mae_m = _parse_panels(panels_m3, full_m3)
    xd = np.arange(len(ns_c))
    ax_d.plot(xd, sp_c, "-o", color=PAL["blue"], lw=1.4, ms=4.2, label="ChromaMethyl (Sp)", zorder=4)
    ax_d.plot(xd, sp_m, "--s", color=PAL["coral"], lw=1.1, ms=3.5, label="Melody-M3 (Sp)", zorder=3)
    for i, v in enumerate(sp_c):
        if i in (0, 1, 2):
            ax_d.text(i, v - 0.022, f"{v:.3f}", ha="center", va="top", fontsize=3.9, color=PAL["blue_dark"])
        elif i in (3, 4):
            ax_d.text(i - 0.08, v + 0.014, f"{v:.3f}", ha="right", va="bottom", fontsize=3.9, color=PAL["blue_dark"])
        else:
            ax_d.text(i, v + 0.013, f"{v:.3f}", ha="center", va="bottom", fontsize=3.9, color=PAL["blue_dark"])
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([f"N={n}" for n in ns_c], fontsize=4.6)
    ax_d.set_ylim(0.34, 0.82)
    ax_d.yaxis.grid(True, lw=0.40, color="#EEF2F6", zorder=0)
    ax_d.set_xlabel("Reference panel size (tracks)")
    ax_d.set_ylabel("Macro Spearman r")
    ax_d.set_title("Panel-size scaling (N = 1–39)", loc="left", pad=5)
    ax_d.legend(loc="lower right", fontsize=4.2, frameon=False)

    # ── Panel e: Target-cell-type context conditioning (others = none..38) ──
    ax_e = fig.add_subplot(gs[1, 1])
    other_levels = ["none", 0, 2, 4, 8, 16, 38]
    def _target_stats(runs_list):
        meds, q25s, q75s = [], [], []
        for lv in other_levels:
            vals = [r["macro"]["Spearman"] for r in runs_list if r.get("n_others") == lv or (lv == "none" and str(r.get("tag", "")).endswith(":others=none"))]
            meds.append(float(np.median(vals)) if vals else np.nan)
            q25s.append(float(np.percentile(vals, 25)) if vals else np.nan)
            q75s.append(float(np.percentile(vals, 75)) if vals else np.nan)
        return np.array(meds), np.array(q25s), np.array(q75s)

    mc, lc, hc = _target_stats(raw.get("targets", {}).get("clean", []))
    mm, lm, hm = _target_stats(raw.get("targets", {}).get("m3", []))
    xe = np.arange(len(other_levels))
    ax_e.fill_between(xe, lc, hc, color=PAL["blue"], alpha=0.14, zorder=1)
    ax_e.fill_between(xe, lm, hm, color=PAL["coral"], alpha=0.12, zorder=1)
    ax_e.plot(xe, mc, "-o", color=PAL["blue"], lw=1.4, ms=4.0, label="ChromaMethyl (med ± IQR)", zorder=4)
    ax_e.plot(xe, mm, "--s", color=PAL["coral"], lw=1.1, ms=3.4, label="Melody-M3 (med ± IQR)", zorder=3)
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels([str(x) for x in other_levels], fontsize=4.6)
    ax_e.set_ylim(0.45, 0.80)
    ax_e.yaxis.grid(True, lw=0.40, color="#EEF2F6", zorder=0)
    ax_e.set_xlabel("Context reference tracks (others)")
    ax_e.set_ylabel("Target-track Spearman r")
    ax_e.set_title("Cross-track context conditioning", loc="left", pad=5)
    ax_e.legend(loc="lower right", fontsize=4.0, frameon=False)

    # ── Panel f: Spearman vs MAE Pareto frontier across all ablation & shuffle runs ──
    ax_f = fig.add_subplot(gs[1, 2])
    c_pts = [(x[3], x[1]) for x in full_clean[:1] + marks_clean + panels_clean if np.isfinite(x[3])]
    m_pts = [(x[3], x[1]) for x in full_m3[:1] + marks_m3 + panels_m3 if np.isfinite(x[3])]
    s_pts = [(float(v["macro_mae"]), float(v["macro_spearman"])) for k, v in sc["results"].items()
             if isinstance(v, dict) and "macro_mae" in v and "macro_spearman" in v and k not in ("intact_M3",)]
    ax_f.scatter([p[0] for p in s_pts], [p[1] for p in s_pts], s=26, marker="^", color=PAL["coral"], alpha=0.85, label="Shuffle controls", zorder=3)
    ax_f.scatter([p[0] for p in m_pts], [p[1] for p in m_pts], s=24, marker="s", color="#94A3B8", alpha=0.85, label="Melody-M3 ablations", zorder=3)
    ax_f.scatter([p[0] for p in c_pts], [p[1] for p in c_pts], s=28, marker="o", color=PAL["blue"], alpha=0.90, label="ChromaMethyl ablations", zorder=4)
    # Highlight Full ChromaMethyl
    ax_f.scatter([full_clean[0][3]], [full_clean[0][1]], s=55, marker="*", color=PAL["blue_dark"], zorder=5)
    ax_f.annotate("Full (clean)", xy=(full_clean[0][3], full_clean[0][1]),
                  xytext=(full_clean[0][3] + 0.048, full_clean[0][1] - 0.065),
                  ha="center", fontsize=4.2, fontweight="bold", color=PAL["blue_dark"],
                  arrowprops=dict(arrowstyle="->", lw=0.6, color=PAL["blue_dark"]))
    ax_f.invert_xaxis()
    ax_f.grid(True, lw=0.40, color="#EEF2F6", zorder=0)
    ax_f.set_xlabel("Macro MAE (← better)")
    ax_f.set_ylabel("Macro Spearman r (↑ better)")
    ax_f.set_title("Accuracy–error Pareto frontier", loc="left", pad=5)
    ax_f.legend(loc="lower left", fontsize=4.0, frameon=False)

    place_aligned_panel_labels(
        fig,
        [(ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d"), (ax_e, "e"), (ax_f, "f")],
        x_pad=0.044,
        y_pad=0.016,
    )
    out = save_pub_fig(fig, Path(args.out_dir), "ExtFig3_Ablation_Shuffle_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
