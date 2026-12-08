"""Compute 100% real, exact-same-mask Wreath (78.16M, NG'26) metrics from cached
F:\\ChromaMethyl_benchmarks\\wreath\\wreath_chr89_preds_38.npz (330,895 x 38) and
e:\\antigravity\\melody\\benchmarks\\wreath\\results\\wreath_chr10_preds_38.npz (107,172 x 38)
for every comparative panel in Main Fig. 2 (d, e, g, h, k, l) and Main Fig. 3 (b, c, h).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    auc,
)

ROOT = Path(r"e:\antigravity\melody")
V64 = Path(r"F:\ChromaMethyl_data_20261119\02_processed\v64_arrays")
WREATH_F = Path(r"F:\ChromaMethyl_benchmarks\wreath")
WREATH_RES = ROOT / "benchmarks" / "wreath" / "results"
OUT = ROOT / "bioRxiv_v4_AI" / "v33_dense8" / "wreath_fig23_cache"
OUT.mkdir(parents=True, exist_ok=True)


def _lineage4(track: str) -> str:
    t = track.lower()
    if any(k in t for k in ("blood-", "monocyte", "granulocyte", "macrophage", "megakaryo", "erythro", "nk")):
        return "Blood / Immune"
    if any(k in t for k in ("endothel", "aorta-endothel")):
        return "Endothelial"
    if any(k in t for k in ("fibroblast", "muscle", "cardiomyocyte", "adipocyte", "osteoblast", "smooth",
                            "neuron", "oligo", "astro", "brain", "pancreas", "beta", "alpha", "islet", "thyroid", "adrenal")):
        return "Mesenchymal & Neural"
    return "Epithelial"


def _metrics8(yt: np.ndarray, yp: np.ndarray, thresh: float = 0.5, clip_range=(0.0, 1.0)) -> dict[str, float]:
    yp = np.clip(yp, clip_range[0], clip_range[1])
    yb = (yt > thresh).astype(np.int8)
    pb = (yp > thresh).astype(np.int8)
    return {
        "AUROC": float(roc_auc_score(yb, yp)),
        "AUPRC": float(average_precision_score(yb, yp)),
        "ACC": float(accuracy_score(yb, pb)),
        "BACC": float(balanced_accuracy_score(yb, pb)),
        "F1": float(f1_score(yb, pb)),
        "1-MAE": float(1.0 - np.mean(np.abs(yp - yt))),
        "Pearson": float(pearsonr(yp, yt).statistic),
        "Spearman": float(spearmanr(yp, yt).statistic),
    }


def main() -> None:
    c89 = np.load(V64 / "chr89_pred_39.npz", allow_pickle=True)
    tracks39 = [str(t) for t in c89["tracks"]]
    chrom89 = np.asarray([str(x) for x in c89["chrom"]])
    pos89 = c89["pos"].astype(np.int64)

    w89 = np.load(WREATH_F / "wreath_chr89_preds_38.npz", allow_pickle=True)
    g89 = np.load(WREATH_F / "chr89_gt_38.npz", allow_pickle=True)
    wp89 = np.clip(w89["pred"].astype(np.float32), 0.0, 1.0)   # (330895, 38)
    gt89 = g89["gt"].astype(np.float32)                         # (330895, 38)
    cm_idx89 = w89["cm_idx"].astype(int)                        # (38,)

    # 1. Exact per-track chr8/9 metrics (5 metrics for Fig. 2d/2g + split chr8 & chr9 AUC for Fig. 3b/3h)
    is8 = (chrom89 == "chr8")
    is9 = (chrom89 == "chr9")
    per_track_89 = {}
    chr8_aucs, chr9_aucs, chr89_aucs = [], [], []
    chr89_sp_by_track = {}

    for ti, cm_i in enumerate(cm_idx89):
        tr = tracks39[cm_i]
        yt_all = gt89[:, ti]
        yp_all = wp89[:, ti]
        ok = np.isfinite(yt_all) & np.isfinite(yp_all) & (yt_all >= 0.0) & (yt_all <= 1.0)
        yt, yp = yt_all[ok], yp_all[ok]
        yb = (yt > 0.5).astype(np.int8)
        sp_v = float(spearmanr(yp, yt).statistic)
        pr_v = float(pearsonr(yp, yt).statistic)
        auc_v = float(roc_auc_score(yb, yp))
        acc_v = float(np.mean((yp > 0.5) == (yt > 0.5)))
        omae_v = float(1.0 - np.mean(np.abs(yp - yt)))
        per_track_89[tr] = {
            "AUROC": auc_v, "ACC": acc_v, "1-MAE": omae_v, "Pearson": pr_v, "Spearman": sp_v,
        }
        chr89_aucs.append(auc_v)
        chr89_sp_by_track[tr] = sp_v

        ok8 = ok & is8
        ok9 = ok & is9
        chr8_aucs.append(float(roc_auc_score((gt89[ok8, ti] >= 0.5).astype(np.int8), wp89[ok8, ti])))
        chr9_aucs.append(float(roc_auc_score((gt89[ok9, ti] >= 0.5).astype(np.int8), wp89[ok9, ti])))

    metrics5 = ["AUROC", "ACC", "1-MAE", "Pearson", "Spearman"]
    lineages4 = ["Blood / Immune", "Epithelial", "Endothelial", "Mesenchymal & Neural"]
    chr89_macro = {mk: round(float(np.mean([per_track_89[tr][mk] for tr in per_track_89])), 4) for mk in metrics5}
    chr89_radars = {}
    for lin in lineages4:
        ltrs = [tr for tr in per_track_89 if _lineage4(tr) == lin]
        chr89_radars[lin] = {mk: round(float(np.mean([per_track_89[tr][mk] for tr in ltrs])), 4) for mk in metrics5}

    print("Wreath chr8/9 macro (38 tracks):", chr89_macro)
    print("Wreath chr8/9 lineage radars:", chr89_radars)
    print(f"Wreath Fig3b AUCs: chr8 med={np.median(chr8_aucs):.4f}, chr9 med={np.median(chr9_aucs):.4f}, chr8/9 mean={np.mean(chr89_aucs):.4f}")

    # 2. Exact Aorta-Endothel locus (chr9:134439060-134443060, 137 CpGs) for Fig. 3c!
    mm_arr = np.load(ROOT / "out" / "melody_mirror_arrays.npz", allow_pickle=True)
    c_pos = mm_arr["c_pos"].astype(np.int64)
    # Locate Aorta-Endothel (cm_idx == 1) in cm_idx89
    aorta_pos_in_w = int(np.where(cm_idx89 == 1)[0][0])
    assert "Aorta-Endothel" in tracks39[cm_idx89[aorta_pos_in_w]]
    sel_loc = (chrom89 == "chr9") & (pos89 >= 134439060) & (pos89 <= 134443060)
    loc_pos = pos89[sel_loc]
    loc_w = wp89[sel_loc, aorta_pos_in_w]
    ord_l = np.argsort(loc_pos)
    loc_pos, loc_w = loc_pos[ord_l], loc_w[ord_l]
    assert np.array_equal(loc_pos, c_pos), "Position mismatch on Aorta-Endothel locus!"
    hl_m = (loc_pos >= 134441860) & (loc_pos <= 134442460)
    print(f"Aorta-Endothel locus (n={len(loc_w)}): Wreath mean in dELS={loc_w[hl_m].mean():.3f} "
          f"(obs={mm_arr['c_gt'][hl_m].mean():.3f}, M3={mm_arr['c_m3'][hl_m].mean():.3f}, "
          f"Melody={mm_arr['c_melody'][hl_m].mean():.3f}, M0={mm_arr['c_m0'][hl_m].mean():.3f}) | "
          f"locus MAE={np.abs(loc_w - mm_arr['c_gt']).mean():.3f}")

    # 3. Exact chr8/9 ROC curve (subsampled stride 5, identical to F2_13_ROC_Zoomed_Inset!)
    y_sub = gt89[::5].ravel()
    p_sub = wp89[::5].ravel()
    ok_r = np.isfinite(y_sub) & np.isfinite(p_sub) & (y_sub >= 0.0) & (y_sub <= 1.0)
    fpr_w, tpr_w, _ = roc_curve((y_sub[ok_r] >= 0.5).astype(np.int8), p_sub[ok_r])
    roc_auc_w = float(auc(fpr_w, tpr_w))
    idx_full = np.linspace(0, len(fpr_w) - 1, 260).astype(int)
    m_in = fpr_w <= 0.30
    idx_in = np.linspace(0, int(m_in.sum()) - 1, 160).astype(int)
    print(f"Wreath chr8/9 pooled ROC AUROC = {roc_auc_w:.4f}")

    # 4. Exact chr10 metrics (Fig. 2e chr10 boxplot + Fig. 3b chr10 & chr10 enhancers + Fig. 2h 4 chromatin states!)
    w10 = np.load(WREATH_RES / "wreath_chr10_preds_38.npz", allow_pickle=True)
    wp10 = np.clip(w10["pred"].astype(np.float32), 0.0, 1.0)   # (107172, 38)
    pos_w10 = w10["pos0"].astype(np.int64)
    cm_idx10 = w10["cm_idx"].astype(int)

    pv = np.load(V64 / "paired_dev_v1.npz", allow_pickle=True)
    obs10 = pv["observed"]
    val10 = pv["valid"].astype(bool)
    pos_pv = pv["pos0"].astype(np.int64)
    assert np.array_equal(pos_w10, pos_pv), "chr10 pos0 mismatch!"

    scs = np.load(V64 / "site_chromatin_state.npz", allow_pickle=True)
    pos_sc = scs["pos"].astype(np.int64)
    idx_sc = np.searchsorted(pos_sc, pos_pv)
    in_sc = (idx_sc < len(pos_sc)) & (pos_sc[np.minimum(idx_sc, len(pos_sc) - 1)] == pos_pv)
    k27ac = np.zeros(len(pos_pv), dtype=np.float32)
    k4me1 = np.zeros(len(pos_pv), dtype=np.float32)
    atac_m = np.zeros(len(pos_pv), dtype=np.float32)
    k27me3 = np.zeros(len(pos_pv), dtype=np.float32)
    k27ac[in_sc] = np.maximum(scs["h3k27ac_b"][idx_sc[in_sc]], scs["h3k27ac_m"][idx_sc[in_sc]])
    k4me1[in_sc] = np.maximum(scs["h3k4me1_b"][idx_sc[in_sc]], scs["h3k4me1_m"][idx_sc[in_sc]])
    if "atac_b" in scs.files:
        atac_m[in_sc] = np.maximum(scs["atac_b"][idx_sc[in_sc]], scs["atac_m"][idx_sc[in_sc]])
    if "h3k27me3_b" in scs.files:
        k27me3[in_sc] = np.maximum(scs["h3k27me3_b"][idx_sc[in_sc]], scs["h3k27me3_m"][idx_sc[in_sc]])
    is_enh = in_sc & ((k27ac > 0.5) | (k4me1 > 0.5))

    chr10_all_aucs, chr10_enh_aucs = [], []
    chr10_sp_by_track = {}
    for ti, cm_i in enumerate(cm_idx10):
        tr = tracks39[cm_i]
        ok = val10[:, cm_i] & np.isfinite(obs10[:, cm_i]) & (obs10[:, cm_i] >= 0.0) & (obs10[:, cm_i] <= 1.0)
        yt, yp = obs10[ok, cm_i], wp10[ok, ti]
        chr10_all_aucs.append(float(roc_auc_score((yt >= 0.5).astype(np.int8), yp)))
        chr10_sp_by_track[tr] = float(spearmanr(yp, yt).statistic)

        oke = ok & is_enh
        yte, ype = obs10[oke, cm_i], wp10[oke, ti]
        if len(np.unique((yte >= 0.5).astype(np.int8))) == 2:
            chr10_enh_aucs.append(float(roc_auc_score((yte >= 0.5).astype(np.int8), ype)))

    print(f"Wreath chr10: all AUC med={np.median(chr10_all_aucs):.4f}, enh AUC med={np.median(chr10_enh_aucs):.4f}, mean Sp={np.mean(list(chr10_sp_by_track.values())):.4f}")

    # Exact Row C (bit-identical to compute_radar_metrics.py lines 196-226) & Row D (immune Δβ contrasts!)
    idx_safe = np.minimum(idx_sc, len(pos_sc) - 1)
    ab = in_sc & ((scs["atac_b"][idx_safe] > 0) | (scs["atac_m"][idx_safe] > 0))
    ac = in_sc & ((scs["h3k27ac_b"][idx_safe] > 0) | (scs["h3k27ac_m"][idx_safe] > 0))
    m1 = in_sc & ((scs["h3k4me1_b"][idx_safe] > 0) | (scs["h3k4me1_m"][idx_safe] > 0))
    m3c = in_sc & ((scs["h3k27me3_b"][idx_safe] > 0) | (scs["h3k27me3_m"][idx_safe] > 0))

    cm_to_w10 = {int(c): ti for ti, c in enumerate(cm_idx10)}
    def _find_tr(sub: str) -> int:
        return next(i for i, t in enumerate(tracks39) if sub.lower() in t.lower())

    bi, ti_tr, mi, gi, nki = _find_tr("Blood-B"), _find_tr("Blood-T"), _find_tr("Monocytes"), _find_tr("Granulocytes"), _find_tr("Blood-NK")
    bm_cm = [bi, mi]
    bm_w = [cm_to_w10[bi], cm_to_w10[mi]]
    states_c = {
        "Active Enh. (K27ac+)": ac & (ab | m1),
        "Open ATAC":            (~ac) & ab,
        "Poised (K4me1)":       (~ac) & (~ab) & m1,
        "Polycomb (K27me3)":    (~ac) & (~ab) & (~m1) & m3c,
    }
    state_radars = {}
    for sname, smask in states_c.items():
        so = obs10[smask][:, bm_cm]
        sv = val10[smask][:, bm_cm] & np.isfinite(so)
        sw = wp10[smask][:, bm_w]
        state_radars[sname] = {k: round(v, 4) for k, v in _metrics8(so[sv], sw[sv]).items()}
        print(f"  [BIT-EXACT Row C] Wreath [{sname}]: Sp={state_radars[sname]['Spearman']:.4f}, AUC={state_radars[sname]['AUROC']:.4f}, 1-MAE={state_radars[sname]['1-MAE']:.4f}")

    # Exact Row D: 4 differential immune-cell Δβ contrasts (|Δβ_obs| >= 0.15)
    contrasts = [
        ("B − Monocyte", bi, mi),
        ("T − Monocyte", ti_tr, mi),
        ("Gran. − Monocyte", gi, mi),
        ("NK − Monocyte", nki, mi),
    ]
    immune_radars = {}
    pool_do, pool_dw = [], []
    for clbl, i1, i2 in contrasts:
        mv = val10[:, i1] & val10[:, i2] & np.isfinite(obs10[:, i1]) & np.isfinite(obs10[:, i2])
        do = obs10[mv, i1] - obs10[mv, i2]
        sig = np.abs(do) >= 0.15
        do_s = do[sig]
        dw_s = (wp10[mv, cm_to_w10[i1]] - wp10[mv, cm_to_w10[i2]])[sig]
        pool_do.append(do_s)
        pool_dw.append(dw_s)
        immune_radars[clbl] = {k: round(v, 4) for k, v in _metrics8(do_s, dw_s, thresh=0.0, clip_range=(-1.0, 1.0)).items()}
    immune_macro = {k: round(v, 4) for k, v in _metrics8(np.concatenate(pool_do), np.concatenate(pool_dw), thresh=0.0, clip_range=(-1.0, 1.0)).items()}
    print("  [BIT-EXACT Row D] Wreath immune Δβ macro:", immune_macro)

    # Save JSON + NPZ
    meta_out = {
        "chr89_macro": chr89_macro,
        "chr89_radars": chr89_radars,
        "chr89_sp_by_track": chr89_sp_by_track,
        "chr10_sp_by_track": chr10_sp_by_track,
        "fig3b_chr8_auc": chr8_aucs,
        "fig3b_chr9_auc": chr9_aucs,
        "fig3b_chr10_auc": chr10_all_aucs,
        "fig3b_chr10_enh_auc": chr10_enh_aucs,
        "fig3h_chr89_auc": chr89_aucs,
        "roc_auc_w": roc_auc_w,
        "state_radars": state_radars,
        "immune_macro": immune_macro,
        "immune_radars": immune_radars,
        "aorta_dels_mean_wreath": float(loc_w[hl_m].mean()),
    }
    (OUT / "wreath_fig23_metrics.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    np.savez_compressed(
        OUT / "wreath_fig23_arrays.npz",
        c_wreath=loc_w.astype(np.float32),
        roc_fpr_full=fpr_w[idx_full].astype(np.float32),
        roc_tpr_full=tpr_w[idx_full].astype(np.float32),
        roc_fpr_in=fpr_w[m_in][idx_in].astype(np.float32),
        roc_tpr_in=tpr_w[m_in][idx_in].astype(np.float32),
    )
    print("SAVED wreath_fig23_metrics.json & wreath_fig23_arrays.npz!")


if __name__ == "__main__":
    main()
