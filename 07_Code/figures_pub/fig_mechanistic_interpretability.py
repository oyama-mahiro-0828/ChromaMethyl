"""Extended Data Figure 5 (ChromaMethyl Editorial Style):
6-panel Mechanistic Interpretability of ChromaMethyl Frozen 5ch Checkpoint.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle_pub import (
    CMAP_BIOPHYS_DIV,
    DOUBLE_COL_W,
    PAL,
    apply_pub_style,
    place_aligned_panel_labels,
    save_pub_fig,
    style_box_frame,
)


def _moving_avg(arr: np.ndarray, k: int = 3) -> np.ndarray:
    ker = np.ones(k) / k
    return np.convolve(np.pad(arr, (k // 2, k // 2), mode="edge"), ker, mode="valid")


def main() -> None:
    apply_pub_style()
    d = np.load(r"e:\antigravity\melody\out\tier2_results.npz")

    fig = plt.figure(figsize=(DOUBLE_COL_W, 4.75), facecolor=PAL["white"])
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.46, wspace=0.48)

    # Panel a: HNF4A 10-kb real ATAC profile
    ax_a = fig.add_subplot(gs[0, 0])
    x_kb = np.linspace(-5.0, 5.0, 100)
    at_lihc, at_gbm = d["hnf_atac_lihc"], d["hnf_atac_gbm"]
    ax_a.axvspan(-0.5, 0.5, color=PAL["ivory"], zorder=1, label="TSS (±0.5 kb)")
    ax_a.fill_between(x_kb, 0, at_lihc, color=PAL["blue"], alpha=0.18, edgecolor="none", zorder=2)
    ax_a.plot(x_kb, at_lihc, color=PAL["blue_dark"], lw=1.0, label="LIHC (n=6)", zorder=3)
    ax_a.plot(x_kb, at_gbm, color=PAL["coral"], lw=0.90, ls="--", label="GBM (n=4)", zorder=4)
    ax_a.set_xlim(-5.0, 5.0)
    ax_a.set_xlabel("Distance from HNF4A TSS (kb)")
    ax_a.set_ylabel("Mean ATAC-seq")
    ax_a.set_title("HNF4A 10-kb ATAC profile", loc="left", pad=5)
    ax_a.legend(loc="upper right", fontsize=4.3, frameon=False)

    # Panel b: In silico peak knockout (Borderless bars + subtle hue-matched points)
    ax_b = fig.add_subplot(gs[0, 1])
    conds = [
        ("LIHC\nFull", d["p_full"], PAL["blue"], PAL["blue_dark"]),
        ("Distal\nKO", d["p_dko"], PAL["sky"], PAL["sky_dark"]),
        ("TSS\nKO", d["p_tko"], PAL["amber"], PAL["amber_dark"]),
        ("Zero\nATAC", d["p_zero"], PAL["grey"], PAL["slate_dark"]),
        ("GBM\nFull", d["p_gbm"], PAL["coral"], PAL["coral_dark"]),
    ]
    xb = np.arange(len(conds))
    means = [float(np.mean(v)) for _, v, _, _ in conds]
    ax_b.bar(xb, means, width=0.56, color=[c for _, _, c, _ in conds], edgecolor="none", alpha=0.82, zorder=3)
    for i, (_, vals, _, ec) in enumerate(conds):
        if len(vals) > 1 and float(np.std(vals)) > 1e-4:
            jit = np.linspace(-0.10, 0.10, len(vals))
            ax_b.scatter(np.full(len(vals), i) + jit, vals, s=8.0, color=ec, edgecolor=PAL["white"], lw=0.25, zorder=4)
        else:
            ax_b.scatter([i], [means[i]], s=18.0, marker="D", color=ec, edgecolor=PAL["white"], lw=0.4, zorder=4)
        ax_b.text(i, max(means[i], float(np.max(vals))) + 0.028, f"{means[i]:.3f}",
                  ha="center", va="bottom", fontsize=4.4, color=PAL["ink"])
    ax_b.set_xticks(xb); ax_b.set_xticklabels([lbl for lbl, _, _, _ in conds], fontsize=4.5)
    ax_b.set_ylim(0.0, 1.02)
    ax_b.set_ylabel("Predicted HNF4A TSS β")
    ax_b.set_title("In silico peak knockout (frozen 5ch)", loc="left", pad=5)

    # Panel c: Sliding-band knockout distance curve (Borderless bars, focal vs grey)
    ax_c = fig.add_subplot(gs[0, 2])
    band_lbls = ["0–0.5\n(TSS)", "0.5–1\nkb", "1–2\nkb", "2–3\nkb", "3–5\nkb"]
    bd = d["band_deltas"]
    bm, bs = bd.mean(axis=1), bd.std(axis=1)
    xc = np.arange(len(band_lbls))
    ax_c.axhline(0, color=PAL["spine"], lw=0.50, zorder=2)
    bcols = [PAL["amber"], PAL["blue"], PAL["grey"], PAL["grey"], PAL["grey"]]
    ax_c.bar(xc, bm, yerr=bs, width=0.54, color=bcols, edgecolor="none",
             capsize=1.6, error_kw=dict(lw=0.55, ecolor=PAL["spine"]), zorder=3)
    for i in range(len(xc)):
        y_t = bm[i] + bs[i] + 0.018 if bm[i] >= 0 else bm[i] - bs[i] - 0.020
        ax_c.text(i, y_t, f"{bm[i]:+.3f}", ha="center", va="bottom" if bm[i] >= 0 else "top",
                  fontsize=4.3, color=PAL["ink"] if i < 2 else PAL["muted"])
    ax_c.set_xticks(xc); ax_c.set_xticklabels(band_lbls, fontsize=4.4)
    ax_c.set_ylim(-0.10, 0.44)
    ax_c.set_ylabel("TSS Δβ upon band KO")
    ax_c.set_title("Sliding-band knockout range (~1 kb)", loc="left", pad=5)

    # Panel d: Layer 2 Attention Shift zoomed to central [-2.5, +2.5] kb (where signal concentrates!)
    ax_d = fig.add_subplot(gs[1, 0])
    diff_att = (d["att_lihc_l2"] - d["att_gbm_l2"]) * 1e3
    sub_att = diff_att[25:75, 25:75]  # central 5 kb (-2.5 to +2.5 kb around TSS)
    vlim = float(np.percentile(np.abs(sub_att), 98))
    im = ax_d.imshow(sub_att, cmap=CMAP_BIOPHYS_DIV, vmin=-vlim, vmax=vlim,
                     extent=[-2.5, 2.5, 2.5, -2.5], aspect="auto")
    ax_d.axhline(0, color=PAL["spine"], lw=0.40, ls=":", alpha=0.65)
    ax_d.axvline(0, color=PAL["spine"], lw=0.40, ls=":", alpha=0.65)
    style_box_frame(ax_d)
    cb = fig.colorbar(im, ax=ax_d, fraction=0.044, pad=0.03, aspect=20)
    cb.ax.tick_params(labelsize=4.1, length=1.3, width=0.38)
    cb.outline.set_linewidth(0.38)
    cb.ax.set_title(r"$\Delta$Attn ($\times 10^{-3}$)", fontsize=4.0, pad=3, color=PAL["ink"])
    ax_d.annotate("TSS", xy=(0.0, -2.0), xytext=(-1.25, -2.0), ha="center", va="center",
                  fontsize=3.9, color=PAL["spine"], fontweight="bold",
                  arrowprops=dict(arrowstyle="->", lw=0.5, color=PAL["spine"]))
    ax_d.annotate("Enh (+0.6 kb)", xy=(0.75, -1.7), xytext=(1.70, -1.7), ha="center", va="center",
                  fontsize=3.8, color=PAL["coral_dark"],
                  arrowprops=dict(arrowstyle="->", lw=0.5, color=PAL["coral_dark"]))
    ax_d.set_xlabel("Key offset from TSS (kb)")
    ax_d.set_ylabel("Query offset (kb)")
    ax_d.set_title("RegionTx L2 shift (LIHC − GBM)", loc="left", pad=5)

    # Panel e: Smoothed High-ATAC vs Low-ATAC L2 decay on clean honest y-scale
    ax_e = fig.add_subplot(gs[1, 1])
    dist_kb = np.arange(1, 51) * 0.1
    hi_raw, lo_raw = d["c_hi_l2"] * 100, d["c_lo_l2"] * 100
    hi_sm, lo_sm = _moving_avg(hi_raw, 3), _moving_avg(lo_raw, 3)
    ax_e.plot(dist_kb, hi_raw, color=PAL["blue"], lw=0.45, alpha=0.28)
    ax_e.plot(dist_kb, lo_raw, color=PAL["slate"], lw=0.45, alpha=0.28)
    ax_e.plot(dist_kb, hi_sm, color=PAL["blue_dark"], lw=1.10, label="High-ATAC (n=30)")
    ax_e.plot(dist_kb, lo_sm, color=PAL["slate_dark"], lw=1.00, ls="--", label="Low-ATAC (n=30)")
    ax_e.set_xlim(0.1, 5.0)
    ax_e.set_ylim(0.92, 1.05)
    ax_e.set_xlabel("Genomic distance (kb)")
    ax_e.set_ylabel("Mean L2 attention (%)")
    ax_e.set_title("L2 decay (High vs. Low ATAC)", loc="left", pad=5)
    ax_e.legend(loc="upper right", fontsize=4.3, frameon=False)

    # Panel f: Per-head L2 specialization
    ax_f = fig.add_subplot(gs[1, 2])
    hc = d["head_curves_l2"] * 100
    hcols = [PAL["blue"], PAL["teal"], PAL["coral"], PAL["amber"]]
    for h in range(4):
        ax_f.plot(dist_kb, hc[h], color=hcols[h], lw=0.95, label=f"Head {h+1}")
    ax_f.set_xlim(0.1, 5.0)
    ax_f.set_xlabel("Genomic distance (kb)")
    ax_f.set_ylabel("Head L2 attention (%)")
    ax_f.set_title("Layer-2 head specialization", loc="left", pad=5)
    ax_f.legend(loc="upper right", ncol=2, fontsize=4.2, frameon=False, handlelength=1.1)

    place_aligned_panel_labels(fig, [
        (ax_a, "a"), (ax_b, "b"), (ax_c, "c"),
        (ax_d, "d"), (ax_e, "e"), (ax_f, "f"),
    ], x_pad=0.045, y_pad=0.012)

    out = save_pub_fig(fig, Path(r"e:\antigravity\melody\figures_pub\out"), "ExtFig5_Mechanistic_Interpretability_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
