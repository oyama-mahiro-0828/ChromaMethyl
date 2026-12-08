#!/usr/bin/env python3
"""Nature Communications Extended Data Figure 5: Orthogonal Experimental ENCODE
TF ChIP-seq Binding Validation (tfchip_data.json).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from figstyle_pub import (
    DOUBLE_COL_W,
    PAL,
    apply_pub_style,
    place_aligned_panel_labels,
    save_pub_fig,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfchip-json", default=r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\tfchip_data.json")
    ap.add_argument("--out-dir", default=r"e:\antigravity\melody\figures_pub\out")
    args = ap.parse_args()

    apply_pub_style()
    tf = json.loads(Path(args.tfchip_json).read_text(encoding="utf-8"))
    dpn = tf["direction_pos_vs_neg"]
    bm = dpn["B_minus_monocyte"]

    fig = plt.figure(figsize=(DOUBLE_COL_W, 4.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 1.05], wspace=0.82)

    # ------------------------------------------------------------------
    # Panel a: Directional ENCODE ChIP-seq log2(OR_pos / OR_neg) in B - Mono
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    items = sorted(bm.items(), key=lambda kv: kv[1]["log2OR_pos_over_neg"])
    ya = np.arange(len(items))
    ax_a.axvline(0.0, color=PAL["ink"], ls="--", lw=0.75, zorder=1)
    for i, (k, v) in enumerate(items):
        val = v["log2OR_pos_over_neg"]
        col = PAL["coral"] if val > 0 else PAL["blue"]
        ax_a.plot([0.0, val], [i, i], color=col, lw=1.6, alpha=0.65, zorder=2)
        ax_a.scatter([val], [i], s=22, color=col, edgecolor=PAL["white"], lw=0.45, zorder=4)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([k.replace("_", " ")[:20] for k, _ in items], fontsize=4.9)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("$\\log_2$(OR hyper / OR hypo)")
    ax_a.set_title("ChIP-seq directionality (B − Mono)", loc="left", pad=4)
    ax_a.grid(axis="x", ls=":", lw=0.4, color=PAL["border"], zorder=0)

    # ------------------------------------------------------------------
    # Panel b: Paired OR_hypo vs OR_hyper Scatter across All 3 Contrasts
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    pair_cols = [("B_minus_monocyte", "B − Mono", PAL["blue"]),
                 ("T_minus_monocyte", "T − Mono", PAL["teal"]),
                 ("granulocyte_minus_monocyte", "Gran − Mono", PAL["amber"])]
    all_v = []
    for pk, plbl, col in pair_cols:
        if pk not in dpn:
            continue
        xs = [v["OR_top10_neg"] for v in dpn[pk].values()]
        ys = [v["OR_top10_pos"] for v in dpn[pk].values()]
        all_v.extend(xs + ys)
        ax_b.scatter(xs, ys, s=22, color=col, alpha=0.82, edgecolor=PAL["white"], lw=0.4, label=plbl, zorder=4)
    hi = max(all_v) * 1.08
    ax_b.plot([0.0, hi], [0.0, hi], color=PAL["muted"], ls="--", lw=0.75, zorder=1)
    ax_b.axvline(1.0, color=PAL["border"], ls=":", lw=0.6)
    ax_b.axhline(1.0, color=PAL["border"], ls=":", lw=0.6)
    ax_b.set_xlim(-0.08, hi)
    ax_b.set_ylim(-0.08, hi)
    ax_b.set_xticks([t for t in (0, 1, 2, 3) if t <= hi + 0.05])
    ax_b.set_xlabel("Hypo-tail ChIP-seq OR")
    ax_b.set_ylabel("Hyper-tail ChIP-seq OR")
    ax_b.set_title("Hypo vs. hyper ChIP-seq binding", loc="left", pad=4)
    ax_b.legend(loc="upper right", fontsize=5.0, frameon=True, facecolor="white",
                edgecolor=PAL["border"], framealpha=1.0)

    # ------------------------------------------------------------------
    # Panel c: Multi-Contrast ENCODE ChIP-seq Directional Heatmap
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    keys_order = [k for k, _ in items]
    pkeys = [p[0] for p in pair_cols if p[0] in dpn]
    mat = np.zeros((len(keys_order), len(pkeys)))
    for ci, pk in enumerate(pkeys):
        for ri, k in enumerate(keys_order):
            mat[ri, ci] = dpn[pk].get(k, {}).get("log2OR_pos_over_neg", 0.0)
    norm = TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=2.5)
    im = ax_c.imshow(mat, cmap="RdBu_r", norm=norm, aspect="auto")
    for ri in range(len(keys_order)):
        for ci in range(len(pkeys)):
            v = mat[ri, ci]
            tcol = PAL["white"] if abs(v) > 1.3 else PAL["ink"]
            txt_v = "0.0" if abs(v) < 0.05 else f"{v:+.1f}"
            ax_c.text(ci, ri, txt_v, ha="center", va="center", fontsize=4.8, color=tcol)
    ax_c.set_xticks(np.arange(len(pkeys)))
    ax_c.set_xticklabels(["B−M", "T−M", "G−M"], fontsize=5.3)
    ax_c.set_yticks(np.arange(len(keys_order)))
    ax_c.set_yticklabels([k.replace("_", " ")[:18] for k in keys_order], fontsize=4.8)
    ax_c.set_title("Cross-contrast ChIP-seq heatmap", loc="left", pad=4)
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.055, pad=0.04, aspect=20)
    cbar.set_label("$\\log_2$(OR+/OR−)", fontsize=5.2)
    cbar.ax.tick_params(labelsize=4.9)

    place_aligned_panel_labels(fig, [(ax_a, "a"), (ax_b, "b"), (ax_c, "c")], x_pad=0.044, y_pad=0.012)
    out = save_pub_fig(fig, Path(args.out_dir), "ExtFig5_TFChIP_Validation_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
