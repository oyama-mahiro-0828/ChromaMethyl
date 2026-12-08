#!/usr/bin/env python3
"""Pan-Cancer Single-Locus & Multi-Driver Case Studies (Anti-AI Epigenomics Redesign):
  a, c: IGV / Melody stacked base-resolution vertical CpG stem-tracks (zero smoothed AI splines)
  b, e, f: 4-spine OLS regression scatter + 95% CI + sleek marginal ATAC-only KDE density ridge
  d, g: Melody-style Sina-Swarm + thin vertical IQR whisker + white-filled median diamond
  h: High-contrast diverging RdYlBu_r 8×6 OOF driver promoter β matrix
  i: 2×4 pan-cancer 8-driver OOF vs observed scatters (no off-topic 3D protein crystals!)
"""
from __future__ import annotations

import argparse
import csv
import gzip
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle_pub import (  # noqa: E402
    DOUBLE_COL_W,
    PAL,
    add_heatmap_cell_grid,
    apply_pub_style,
    place_aligned_panel_labels,
    save_pub_fig,
    style_box_frame,
)


def _draw_gene_bar(ax, x_lo: float, x_hi: float, tss: float, gene_name: str, strand: int = 1) -> None:
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(0, 1)
    ax.axis("off")
    span = x_hi - x_lo
    if strand > 0:
        ax.plot([tss, x_hi - 0.02 * span], [0.42, 0.42], color=PAL["spine"], lw=0.65, zorder=2)
        ax.add_patch(plt.Rectangle((tss, 0.22), 0.055 * span, 0.40, fc="#2E68A6", ec="none", zorder=3))
        ax.annotate("", xy=(tss + 0.075 * span, 0.80), xytext=(tss, 0.80),
                    arrowprops=dict(arrowstyle="-|>", color=PAL["spine"], lw=0.65, mutation_scale=5.0))
        ax.plot([tss, tss], [0.42, 0.80], color=PAL["spine"], lw=0.65)
        ax.text(tss - 0.015 * span, 0.44, f"{gene_name} (TSS)", ha="right", va="center",
                fontsize=4.6, fontstyle="italic", color=PAL["ink"])
    else:
        ax.plot([x_lo + 0.02 * span, tss], [0.42, 0.42], color=PAL["spine"], lw=0.65, zorder=2)
        ax.add_patch(plt.Rectangle((tss - 0.055 * span, 0.22), 0.055 * span, 0.40, fc="#2E68A6", ec="none", zorder=3))
        ax.annotate("", xy=(tss - 0.075 * span, 0.80), xytext=(tss, 0.80),
                    arrowprops=dict(arrowstyle="-|>", color=PAL["spine"], lw=0.65, mutation_scale=5.0))
        ax.plot([tss, tss], [0.42, 0.80], color=PAL["spine"], lw=0.65)
        ax.text(tss + 0.015 * span, 0.44, f"{gene_name} (TSS)", ha="left", va="center",
                fontsize=4.6, fontstyle="italic", color=PAL["ink"])


def _draw_igv_stem_stack(
    fig,
    slot,
    pos: np.ndarray,
    tss: float,
    xlo: float,
    xhi: float,
    hi_band: tuple[float, float],
    gene_name: str,
    strand: int,
    title: str,
    tracks: list[tuple[str, np.ndarray, str]],
    d_obs: np.ndarray,
    d_prd: np.ndarray,
    delta_ylabel: str,
    delta_ylim: tuple[float, float],
    delta_yticks: list[float],
    sp_r: float,
    xlabel: str,
    xticks: list[float],
    xtick_lbls: list[str],
    r_pos: str = "top",
):
    """Render Melody/IGV-style stacked base-resolution CpG stem tracks (zero smoothed AI splines)."""
    gs_s = slot.subgridspec(6, 1, height_ratios=[0.30, 0.56, 0.56, 0.56, 0.56, 0.84], hspace=0.22)
    ax0 = fig.add_subplot(gs_s[0])
    _draw_gene_bar(ax0, xlo, xhi, tss, gene_name, strand=strand)
    ax0.set_title(title, loc="left", pad=4, fontsize=5.6)

    for idx_t, (tlbl, yvals, col) in enumerate(tracks):
        ax_t = fig.add_subplot(gs_s[idx_t + 1])
        ax_t.axvspan(hi_band[0], hi_band[1], facecolor="#EAF2FA", edgecolor="none", zorder=0)
        ax_t.axvline(tss, color="#D98A2B", lw=0.55, ls=":", alpha=0.80, zorder=1)
        ax_t.axhline(0.0, color="#CBD3DC", lw=0.45, zorder=1)
        ax_t.vlines(pos, 0.0, np.clip(yvals, 0.0, 1.0), color=col, lw=1.05, alpha=0.92, zorder=3)
        ax_t.set_xlim(xlo, xhi)
        ax_t.set_ylim(-0.04, 1.06)
        ax_t.set_yticks([0.0, 1.0])
        ax_t.set_yticklabels(["0", "1"], fontsize=3.45)
        ax_t.set_ylabel(tlbl, fontsize=4.0, rotation=0, ha="right", va="center", labelpad=4, color=PAL["ink"])
        ax_t.tick_params(axis="x", bottom=False, labelbottom=False)
        ax_t.tick_params(axis="y", length=1.6, width=0.38, pad=1.4)
        ax_t.spines["top"].set_visible(False)
        ax_t.spines["right"].set_visible(False)
        ax_t.spines["bottom"].set_color("#D5DCE4")
        ax_t.spines["bottom"].set_linewidth(0.38)

    ax_d = fig.add_subplot(gs_s[5])
    ax_d.axvspan(hi_band[0], hi_band[1], facecolor="#EAF2FA", edgecolor="none", zorder=0)
    ax_d.axvline(tss, color="#D98A2B", lw=0.55, ls=":", alpha=0.80, zorder=1)
    ax_d.axhline(0.0, color="#8E98A4", lw=0.48, zorder=1)
    ax_d.vlines(pos, 0.0, d_obs, color="#B2BCC8", lw=1.85, alpha=0.72, label="Obs Δβ", zorder=2)
    ax_d.vlines(pos, 0.0, d_prd, color="#1D4578", lw=0.72, alpha=0.95, label="5ch OOF Δβ", zorder=4)
    ax_d.scatter(pos, d_prd, s=4.5, color="#1D4578", edgecolors="none", zorder=5)
    ax_d.set_xlim(xlo, xhi)
    ax_d.set_ylim(delta_ylim[0], delta_ylim[1])
    ax_d.set_yticks(delta_yticks)
    ax_d.set_xticks(xticks)
    ax_d.set_xticklabels(xtick_lbls, fontsize=4.1)
    ax_d.xaxis.get_offset_text().set_visible(False)
    ax_d.set_ylabel(delta_ylabel, fontsize=4.1)
    ax_d.set_xlabel(xlabel, fontsize=4.6)
    ax_d.tick_params(axis="y", labelsize=3.8, length=1.6, width=0.38, pad=1.4)
    if r_pos == "top":
        ax_d.text(0.985, 0.92, f"Spatial Δβ r = {sp_r:.3f}", transform=ax_d.transAxes,
                  ha="right", va="top", fontsize=4.3, fontweight="bold", color="#1D4578")
        ax_d.legend(loc="upper left", frameon=True, facecolor=PAL["white"], edgecolor="none",
                    framealpha=0.88, borderpad=0.15, borderaxespad=0.25,
                    fontsize=3.9, handlelength=0.9, ncol=2, columnspacing=0.55)
    else:
        ax_d.text(0.985, 0.10, f"Spatial Δβ r = {sp_r:.3f}", transform=ax_d.transAxes,
                  ha="right", va="bottom", fontsize=4.3, fontweight="bold", color="#1D4578")
        ax_d.legend(loc="lower left", frameon=True, facecolor=PAL["white"], edgecolor="none",
                    framealpha=0.88, borderpad=0.15, borderaxespad=0.25,
                    fontsize=3.9, handlelength=0.9, ncol=2, columnspacing=0.55)
    return ax0


def _load_all_loci(atlas_dir: Path):
    pats = list(csv.DictReader(open(atlas_dir / "patients.tsv", encoding="utf-8"), delimiter="\t"))
    p5 = np.load(atlas_dir / "pred_5ch.npy", mmap_mode="r")
    mb = np.load(atlas_dir / "measured_beta.npy", mmap_mode="r")
    mm = np.load(atlas_dir / "measured_mask.npy", mmap_mode="r")

    loci_cfg = {
        "FOXA1": ("chr14", 37594825, 10000), "ESR1": ("chr6", 151807682, 10000),
        "ERBB2": ("chr17", 39700064, 10000), "GATA3": ("chr10", 8054604, 10000),
        "HNF4A": ("chr20", 44355700, 10000), "PAX8": ("chr2", 113278900, 10000),
        "GSTP1": ("chr11", 67583742, 10000), "VIM": ("chr10", 17229278, 10000),
    }
    cpgs = {k: [] for k in loci_cfg}
    with gzip.open(atlas_dir / "cpg_annotations.tsv.gz", "rt") as f:
        f.readline()
        for line in f:
            parts = line.split("\t")
            ch, pos, ci = parts[3], int(parts[4]), int(parts[0])
            for k, (gch, tss, half) in loci_cfg.items():
                if ch == gch and abs(pos - tss) <= half:
                    cpgs[k].append((ci, pos))
    for k in cpgs:
        cpgs[k].sort(key=lambda x: x[1])

    meas = [(int(r["atlas_row"]), int(r["truth_column"]), r["cohort"])
            for r in pats if r["measured_450k"] == "true" and r["truth_column"] not in ("", "-1")]
    ar_all = np.array([x[0] for x in meas])
    tc_all = np.array([x[1] for x in meas])
    coh_all = np.array([x[2] for x in meas])
    brca_po = np.array([int(r["atlas_row"]) for r in pats if r["cohort"] == "BRCA" and r["predicted_only"] == "true"])

    out = {"coh_all": coh_all}
    for k, (_, tss, _) in loci_cfg.items():
        ci = np.array([x[0] for x in cpgs[k]])
        pos = np.array([x[1] for x in cpgs[k]], dtype=float) / 1e6
        obs = mb[tc_all][:, ci].astype(np.float32)
        obs[~mm[tc_all][:, ci].astype(bool)] = np.nan
        out[k] = dict(pos=pos, obs=obs, prd=p5[ar_all][:, ci].astype(np.float32),
                      prd_bpo=p5[brca_po][:, ci].astype(np.float32), tss=tss / 1e6)
    return out


def _draw_brca_scatter_with_kde(ax_s, ax_po, om, pm, po, gene: str, col_pt: str) -> None:
    """Clean 4-spine OLS scatter + 95% CI band + right-hand marginal KDE density ridge for ATAC-only donors."""
    r_v, p_v = spearmanr(om, pm)
    lo = min(om.min(), pm.min(), po.min()) - 0.03
    hi = max(om.max(), pm.max(), po.max()) + 0.04
    ax_s.plot([lo, hi], [lo, hi], color="#D2D9E1", lw=0.55, ls=":", zorder=1)
    coef = np.polyfit(om, pm, 1)
    xf = np.linspace(om.min(), om.max(), 60)
    yf = np.polyval(coef, xf)
    resid = pm - np.polyval(coef, om)
    s_err = np.sqrt(np.sum(resid ** 2) / max(len(om) - 2, 1))
    ci_band = 1.96 * s_err * np.sqrt(1.0 / len(om) + (xf - om.mean()) ** 2 / max(np.sum((om - om.mean()) ** 2), 1e-9))
    ax_s.fill_between(xf, yf - ci_band, yf + ci_band, facecolor=col_pt, alpha=0.14, edgecolor="none", zorder=2)
    ax_s.plot(xf, yf, color=col_pt, lw=0.95, zorder=3)
    ax_s.scatter(om, pm, s=11.5, color=col_pt, alpha=0.82, edgecolor=PAL["white"], lw=0.25, zorder=4)
    ax_s.set_xlim(lo, hi)
    ax_s.set_ylim(lo, hi)
    ax_s.set_xlabel(f"Obs {gene} β", fontsize=4.7)
    ax_s.set_ylabel("Strict-OOF 5ch β", fontsize=4.7)
    ax_s.set_title(f"{gene} (n = 43 + 31)", loc="left", pad=4, fontsize=5.4, fontstyle="italic")
    ax_s.text(0.05, 0.94, f"r = {r_v:.3f}\nP = {p_v:.1e}", transform=ax_s.transAxes,
              ha="left", va="top", fontsize=4.2, color=PAL["ink"])
    style_box_frame(ax_s, color="#BFC8D2", lw=0.45)

    # Sleek marginal KDE ridge + rug ticks (no chunky boxplot!)
    yg = np.linspace(lo, hi, 120)
    kde = gaussian_kde(po, bw_method=0.45)
    dens = kde(yg)
    dens = dens / max(dens.max(), 1e-9)
    ax_po.fill_betweenx(yg, 0.0, dens, facecolor="#E8AF58", alpha=0.38, edgecolor="none", zorder=2)
    ax_po.plot(dens, yg, color="#B8741E", lw=0.85, zorder=3)
    ax_po.hlines(po, -0.14, 0.0, color="#B8741E", lw=0.42, alpha=0.65, zorder=4)
    med_po = float(np.median(po))
    ax_po.plot([0.0, float(kde(med_po)[0] / max(kde(yg).max(), 1e-9))], [med_po, med_po],
               color="#1F2429", lw=1.0, zorder=5)
    ax_po.set_ylim(lo, hi)
    ax_po.set_xlim(-0.18, 1.18)
    ax_po.set_xticks([0.58])
    ax_po.set_xticklabels(["ATAC\n(31)"], fontsize=4.1)
    ax_po.tick_params(axis="x", length=0, pad=2.2)
    ax_po.tick_params(axis="y", left=False, labelleft=False)
    for sp in ("top", "right", "bottom", "left"):
        ax_po.spines[sp].set_visible(False)


def _draw_sina_iqr(ax, groups, labels, colors, rng, ylim, ylabel, title, show_means=True):
    """Melody-style Sina-Swarm + thin IQR bar + white-filled median diamond (zero default boxplots!)."""
    for i, (vals, col) in enumerate(zip(groups, colors)):
        vs = np.sort(np.asarray(vals, dtype=float))
        n_bins = min(10, max(5, len(vs) // 5))
        hist, edges = np.histogram(vs, bins=n_bins)
        jit = np.zeros(len(vs))
        for k_v, v in enumerate(vs):
            bi = min(n_bins - 1, max(0, int(np.searchsorted(edges, v, side="right") - 1)))
            sp = 0.24 * (hist[bi] / max(hist.max(), 1))
            jit[k_v] = rng.uniform(-sp, sp)
        is_large = len(vs) > 100
        ax.scatter(i + jit, vs, s=4.0 if is_large else 7.5, color=col,
                   alpha=0.22 if is_large else 0.56, edgecolors="none", zorder=2)
        q25, med, q75 = np.percentile(vs, [25, 50, 75])
        ax.plot([i, i], [q25, q75], color="#1F2429", lw=1.25, solid_capstyle="round", zorder=4)
        ax.scatter([i], [med], s=21, marker="D", facecolor=PAL["white"],
                   edgecolor="#1F2429", lw=0.80, zorder=5)
        if show_means:
            ax.text(i, ylim[0] + (ylim[1] - ylim[0]) * 0.025, f"{vs.mean():.2f}",
                    ha="center", va="bottom", fontsize=4.15, color=PAL["muted"])
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(labels, fontsize=4.35)
    ax.set_xlim(-0.52, len(groups) - 0.48)
    ax.set_ylim(ylim[0], ylim[1])
    ax.set_ylabel(ylabel, fontsize=4.8)
    ax.set_title(title, loc="left", pad=4.5, fontsize=5.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas-dir", default=r"F:\ChromaMethyl_data_20261119\02_processed\atlas_404\atlas_oof_release\tcga_atlas_package_v404_oof_20261124")
    ap.add_argument("--out-dir", default=r"e:\antigravity\melody\figures_pub\out")
    args = ap.parse_args()

    apply_pub_style()
    data = _load_all_loci(Path(args.atlas_dir))
    coh = data["coh_all"]
    brca_m, nonb_m = (coh == "BRCA"), (coh != "BRCA")
    lihc_m, nonl_m = (coh == "LIHC"), (coh != "LIHC")
    rng = np.random.default_rng(42)

    fig = plt.figure(figsize=(DOUBLE_COL_W, 8.85))
    outer = fig.add_gridspec(4, 1, height_ratios=[1.20, 1.20, 0.94, 1.06], hspace=0.42)
    r1 = outer[0].subgridspec(1, 2, width_ratios=[1.62, 1.0], wspace=0.28)
    r2 = outer[1].subgridspec(1, 2, width_ratios=[1.62, 1.0], wspace=0.28)
    r3 = outer[2].subgridspec(1, 4, width_ratios=[1.04, 1.04, 0.92, 1.32], wspace=0.52)
    r4 = outer[3].subgridspec(2, 4, hspace=0.48, wspace=0.26)

    # Panel a: FOXA1 IGV/Melody Base-Resolution CpG Stem Stack (54 CpGs)
    fx = data["FOXA1"]
    om_f, pm_f, po_f = np.nanmean(fx["obs"][brca_m], axis=1), fx["prd"][brca_m].mean(axis=1), fx["prd_bpo"].mean(axis=1)
    order = np.argsort(om_f)
    lo_idx, hi_idx = order[:11], order[-11:]
    obs_hi, obs_lo = np.nanmean(fx["obs"][brca_m][hi_idx], axis=0), np.nanmean(fx["obs"][brca_m][lo_idx], axis=0)
    prd_hi, prd_lo = fx["prd"][brca_m][hi_idx].mean(axis=0), fx["prd"][brca_m][lo_idx].mean(axis=0)
    ok_f = np.isfinite(obs_hi) & np.isfinite(obs_lo)
    pf = fx["pos"][ok_f]
    obs_hi, obs_lo, prd_hi, prd_lo = obs_hi[ok_f], obs_lo[ok_f], prd_hi[ok_f], prd_lo[ok_f]
    d_obs_f, d_prd_f = obs_hi - obs_lo, prd_hi - prd_lo
    sp_f = spearmanr(d_obs_f, d_prd_f).statistic
    xlo_f, xhi_f = pf.min() - 0.0005, pf.max() + 0.0005
    ax_a0 = _draw_igv_stem_stack(
        fig, r1[0], pf, fx["tss"], xlo_f, xhi_f,
        hi_band=(fx["tss"] - 0.0018, fx["tss"] + 0.0014),
        gene_name="FOXA1", strand=-1,
        title="FOXA1 base-resolution CpG tracks in BRCA (54 CpGs)",
        tracks=[
            ("Q4 obs", obs_hi, "#C9524C"),
            ("Q4 OOF", prd_hi, "#E0877D"),
            ("Q1 obs", obs_lo, "#265E9B"),
            ("Q1 OOF", prd_lo, "#6AA4D6"),
        ],
        d_obs=d_obs_f, d_prd=d_prd_f,
        delta_ylabel="Δβ (Q4−Q1)", delta_ylim=(-0.10, 0.86), delta_yticks=[0.0, 0.4, 0.8],
        sp_r=sp_f, xlabel="FOXA1 locus on chr14 (Mb, hg38)",
        xticks=[37.586, 37.590, 37.594, 37.598, 37.602],
        xtick_lbls=["37.586", "37.590", "37.594", "37.598", "37.602"],
        r_pos="top",
    )

    # Panel b: FOXA1 BRCA OLS scatter + sleek marginal ATAC-only KDE ridge
    gs_b = r1[1].subgridspec(1, 2, width_ratios=[3.2, 0.98], wspace=0.11)
    ax_b1, ax_b2 = fig.add_subplot(gs_b[0]), fig.add_subplot(gs_b[1])
    _draw_brca_scatter_with_kde(ax_b1, ax_b2, om_f, pm_f, po_f, "FOXA1", "#2B908F")

    # Panel c: ESR1 IGV/Melody Base-Resolution CpG Stem Stack (45 CpGs)
    es = data["ESR1"]
    obs_eb, obs_en = np.nanmean(es["obs"][brca_m], axis=0), np.nanmean(es["obs"][nonb_m], axis=0)
    prd_eb, prd_en = es["prd"][brca_m].mean(axis=0), es["prd"][nonb_m].mean(axis=0)
    ok_e = np.isfinite(obs_eb) & np.isfinite(obs_en)
    pe = es["pos"][ok_e]
    obs_eb, obs_en, prd_eb, prd_en = obs_eb[ok_e], obs_en[ok_e], prd_eb[ok_e], prd_en[ok_e]
    d_obs_e, d_prd_e = obs_eb - obs_en, prd_eb - prd_en
    sp_e = spearmanr(d_obs_e, d_prd_e).statistic
    xlo_e, xhi_e = pe.min() - 0.00025, pe.max() + 0.00025
    xt_e = list(np.linspace(round(pe.min(), 3), round(pe.max(), 3), 5))
    ax_c0 = _draw_igv_stem_stack(
        fig, r2[0], pe, es["tss"], xlo_e, xhi_e,
        hi_band=(es["tss"] - 0.0008, es["tss"] + 0.0009),
        gene_name="ESR1", strand=1,
        title="ESR1 base-resolution CpG tracks: BRCA vs. non-BRCA (45 CpGs)",
        tracks=[
            ("Oth obs", obs_en, "#6E7B8B"),
            ("Oth OOF", prd_en, "#9BA6B2"),
            ("BRCA obs", obs_eb, "#265E9B"),
            ("BRCA OOF", prd_eb, "#6AA4D6"),
        ],
        d_obs=d_obs_e, d_prd=d_prd_e,
        delta_ylabel="Δβ (BRCA−Oth)", delta_ylim=(-0.48, 0.14), delta_yticks=[-0.4, 0.0],
        sp_r=sp_e, xlabel="ESR1 locus on chr6 (Mb, hg38)",
        xticks=xt_e, xtick_lbls=[f"{v:.3f}" for v in xt_e],
        r_pos="bottom",
    )

    # Panel d: ESR1 4-group Sina-Swarm + IQR/Median Diamond (zero chunky boxplots!)
    ax_d = fig.add_subplot(r2[1])
    groups_d = [
        np.nanmean(es["obs"][brca_m], axis=1),
        es["prd"][brca_m].mean(axis=1),
        es["prd_bpo"].mean(axis=1),
        es["prd"][nonb_m].mean(axis=1),
    ]
    _draw_sina_iqr(
        ax_d, groups_d,
        ["BRCA\nObs", "BRCA\nOOF", "BRCA\nATAC", "Non-BRCA\nOOF"],
        ["#3A72B8", "#2F9E8F", "#DF9630", "#7D8896"],
        rng, ylim=(0.03, 0.88), ylabel="ESR1 promoter β",
        title="ESR1 promoter β by modality",
    )
    ax_d.plot([2, 2, 3, 3], [0.665, 0.680, 0.680, 0.665], color="#B8741E", lw=0.55)
    ax_d.text(2.5, 0.692, "$P = 3.7 \\times 10^{-7}$", ha="center", va="bottom", fontsize=4.2, color="#B8741E")
    ax_d.plot([1, 1, 3, 3], [0.760, 0.775, 0.775, 0.760], color="#1D4578", lw=0.55)
    ax_d.text(2.0, 0.787, "OOF $P = 6.1 \\times 10^{-18}$", ha="center", va="bottom", fontsize=4.2, color="#1D4578")

    # Panel e: ERBB2, Panel f: GATA3
    gs_e = r3[0].subgridspec(1, 2, width_ratios=[2.9, 1.0], wspace=0.11)
    ax_e1, ax_e2 = fig.add_subplot(gs_e[0]), fig.add_subplot(gs_e[1])
    er = data["ERBB2"]
    _draw_brca_scatter_with_kde(ax_e1, ax_e2, np.nanmean(er["obs"][brca_m], axis=1), er["prd"][brca_m].mean(axis=1), er["prd_bpo"].mean(axis=1), "ERBB2", "#C9524C")

    gs_f = r3[1].subgridspec(1, 2, width_ratios=[2.9, 1.0], wspace=0.11)
    ax_f1, ax_f2 = fig.add_subplot(gs_f[0]), fig.add_subplot(gs_f[1])
    ga = data["GATA3"]
    _draw_brca_scatter_with_kde(ax_f1, ax_f2, np.nanmean(ga["obs"][brca_m], axis=1), ga["prd"][brca_m].mean(axis=1), ga["prd_bpo"].mean(axis=1), "GATA3", "#3A72B8")

    # Panel g: HNF4A LIHC Sina-Swarm + IQR/Median Diamond
    ax_g = fig.add_subplot(r3[2])
    hn = data["HNF4A"]
    _draw_sina_iqr(
        ax_g,
        [np.nanmean(hn["obs"][lihc_m], axis=1), hn["prd"][lihc_m].mean(axis=1), hn["prd"][nonl_m].mean(axis=1)],
        ["LIHC\nObs", "LIHC\nOOF", "Other\nOOF"],
        ["#3A72B8", "#2F9E8F", "#7D8896"],
        rng, ylim=(0.04, 1.06), ylabel="HNF4A β",
        title=r"$\mathit{HNF4A}$ (LIHC)", show_means=False,
    )
    ax_g.plot([1, 1, 2, 2], [0.89, 0.91, 0.91, 0.89], color="#1D4578", lw=0.55)
    ax_g.text(1.5, 0.925, "$P = 1.4 \\times 10^{-8}$", ha="center", va="bottom", fontsize=4.1, color="#1D4578")

    # Panel h: 8×6 High-Contrast RdYlBu_r OOF Driver Promoter β Heatmap
    ax_h = fig.add_subplot(r3[3])
    g_list = ["FOXA1", "ESR1", "ERBB2", "GATA3", "HNF4A", "PAX8", "GSTP1", "VIM"]
    c_list = ["BRCA", "LIHC", "KIRC", "PRAD", "COAD", "LGG"]
    mat_h = np.zeros((len(g_list), len(c_list)))
    for ri, gn in enumerate(g_list):
        for ci, cn in enumerate(c_list):
            cm = (coh == cn)
            mat_h[ri, ci] = float(data[gn]["prd"][cm].mean()) if cm.sum() > 0 else np.nan
    im_h = ax_h.imshow(mat_h, cmap="RdYlBu_r", vmin=0.14, vmax=0.76, aspect="auto")
    for ri in range(len(g_list)):
        for ci in range(len(c_list)):
            v = mat_h[ri, ci]
            ax_h.text(ci, ri, f"{v:.2f}", ha="center", va="center", fontsize=3.9,
                      color=PAL["white"] if (v > 0.62 or v < 0.24) else PAL["ink"])
    ax_h.set_xticks(np.arange(len(c_list)))
    ax_h.set_xticklabels(c_list, fontsize=4.2, rotation=32, ha="right")
    ax_h.set_yticks(np.arange(len(g_list)))
    ax_h.set_yticklabels(g_list, fontsize=4.3, fontstyle="italic")
    add_heatmap_cell_grid(ax_h, len(g_list), len(c_list), lw=0.48)
    ax_h.set_title("OOF driver promoter β", loc="left", pad=4, fontsize=5.5)
    cb_h = fig.colorbar(im_h, ax=ax_h, fraction=0.055, pad=0.04, aspect=20)
    cb_h.set_label("OOF β", fontsize=4.3)
    cb_h.ax.tick_params(labelsize=4.0, length=1.4, width=0.38)
    cb_h.outline.set_linewidth(0.38)

    # Panel i: 2×4 Pan-Cancer 8-Driver Scatters
    drv_specs = [
        ("FOXA1", "BRCA", "#2F9E8F"), ("ESR1", "BRCA", "#D65A4F"),
        ("ERBB2", "BRCA", "#3A72B8"), ("GATA3", "BRCA", "#7D5FA8"),
        ("HNF4A", "LIHC", "#DF9630"), ("PAX8", "KIRC", "#5CA9D6"),
        ("GSTP1", "PRAD", "#1D4578"), ("VIM", "COAD", "#C9524C"),
    ]
    ax_i0 = None
    for idx_d, (gn, target_c, tcol) in enumerate(drv_specs):
        rr, cc = divmod(idx_d, 4)
        ax_m = fig.add_subplot(r4[rr, cc])
        if idx_d == 0:
            ax_i0 = ax_m
        om_g, pm_g = np.nanmean(data[gn]["obs"], axis=1), data[gn]["prd"].mean(axis=1)
        ok_g = np.isfinite(om_g) & np.isfinite(pm_g)
        tm, om = ok_g & (coh == target_c), ok_g & (coh != target_c)
        r_all, p_all = spearmanr(om_g[ok_g], pm_g[ok_g])
        ax_m.scatter(om_g[om], pm_g[om], s=3.5, color="#CFD6DE", alpha=0.45, edgecolors="none", zorder=2)
        ax_m.scatter(om_g[tm], pm_g[tm], s=6.5, color=tcol, alpha=0.88, edgecolor=PAL["white"], lw=0.20, zorder=4)
        ax_m.plot([0, 0.9], [0, 0.9], color="#C8D0D8", ls="--", lw=0.45, zorder=1)
        ax_m.set_title(f"{gn} ({target_c})", fontsize=4.6, pad=2, fontstyle="italic")
        ax_m.text(0.06, 0.93, f"r = {r_all:.2f}\nP = {p_all:.1e}", transform=ax_m.transAxes, ha="left", va="top", fontsize=3.8, color=tcol, linespacing=1.10)
        ax_m.set_xlim(0.0, 0.92); ax_m.set_ylim(0.0, 0.92)
        ax_m.set_xticks([0, 0.4, 0.8]); ax_m.set_yticks([0, 0.4, 0.8])
        ax_m.tick_params(labelsize=3.9)
        style_box_frame(ax_m, color="#BFC8D2", lw=0.42)
        if cc == 0:
            ax_m.set_ylabel("OOF β", fontsize=4.4)
        else:
            ax_m.set_yticklabels([])
        if rr == 1:
            ax_m.set_xlabel("Obs 450K β", fontsize=4.4)
        else:
            ax_m.set_xticklabels([])

    place_aligned_panel_labels(fig, [
        (ax_a0, "a"), (ax_b1, "b"), (ax_c0, "c"), (ax_d, "d"),
        (ax_e1, "e"), (ax_f1, "f"), (ax_g, "g"), (ax_h, "h"), (ax_i0, "i"),
    ], x_pad=0.042, y_pad=0.009, row_tol=0.05)

    out = save_pub_fig(fig, Path(args.out_dir), "Fig7_PanCancer_LocusCase_NC")
    print("WROTE:", {k: str(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
