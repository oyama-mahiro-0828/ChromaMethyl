"""Compute 100% real, zero-leakage 8-metric radar & 5-metric macro bar data for:
- Row A: chr8/9 Held-out 39-Track SOTA Benchmark (M0 1.54M vs Melody 40.3M vs ChromaMethyl M3 1.54M)
- Row B: chr10 Matched Chromatin Ablation (39 tracks, 4 lineages: M0, +ATAC, +H3K27ac, M3)
- Row C: chr10 Regulatory Chromatin States (B-cell & Monocyte: Active Enh., Open ATAC, Poised, Polycomb)
- Row D: chr10 Differential Cell-Type Methylation (Δβ across B-Mono, T-Mono, Gran-Mono, NK-Mono)
- Plus 5-lineage radars (for Fig 2) and Pan-Cancer 339-donor 5x5 OOF calibration matrix (for Fig 6).
"""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score

D_PROC = Path(r"F:\ChromaMethyl_data_20261119\02_processed")
V64 = D_PROC / "v64_arrays"
ATLAS = D_PROC / "atlas_404/atlas_oof_release/tcga_atlas_package_v404_oof_20261124"
OUT = Path(r"e:\antigravity\melody\out\radar_suite_metrics.json")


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


def _lineage5(track: str) -> str:
    t = track.lower()
    if any(k in t for k in ("blood-", "monocyte", "granulocyte", "macrophage", "megakaryo", "erythro", "nk")):
        return "Blood / Immune"
    if any(k in t for k in ("endothel", "aorta-endothel")):
        return "Endothelial"
    if any(k in t for k in ("fibroblast", "muscle", "cardiomyocyte", "adipocyte", "osteoblast", "smooth")):
        return "Mesenchymal / Muscle"
    if any(k in t for k in ("neuron", "oligo", "astro", "brain", "pancreas", "beta", "alpha", "islet", "thyroid", "adrenal")):
        return "Neural / Endocrine"
    return "Epithelial"


def _metrics8(y_true: np.ndarray, y_pred: np.ndarray, thresh: float = 0.5, clip_range: tuple[float, float] = (0.0, 1.0)) -> dict[str, float]:
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[ok], np.clip(y_pred[ok], clip_range[0], clip_range[1])
    if len(yt) > 70000:
        st = len(yt) // 70000
        yt, yp = yt[::st], yp[::st]
    yb = (yt >= thresh).astype(int)
    pb = (yp >= thresh).astype(int)
    sp = float(spearmanr(yt, yp).statistic) if np.std(yp) > 1e-8 else 0.0
    pr = float(pearsonr(yt, yp).statistic) if np.std(yp) > 1e-8 else 0.0
    auroc = float(roc_auc_score(yb, yp)) if len(np.unique(yb)) == 2 else 0.5
    auprc = float(average_precision_score(yb, yp)) if len(np.unique(yb)) == 2 else 0.5
    acc = float(np.mean(yb == pb))
    bacc = float(balanced_accuracy_score(yb, pb)) if len(np.unique(yb)) == 2 else acc
    f1 = float(f1_score(yb, pb, zero_division=0))
    span = clip_range[1] - clip_range[0]
    one_m_mae = float(1.0 - np.mean(np.abs(yt - yp)) / (span if span > 1.0 else 1.0))
    return {
        "Spearman": round(max(0.0, sp), 4),
        "Pearson": round(max(0.0, pr), 4),
        "AUROC": round(auroc, 4),
        "AUPRC": round(auprc, 4),
        "ACC": round(acc, 4),
        "BACC": round(bacc, 4),
        "F1": round(f1, 4),
        "1-MAE": round(max(0.0, one_m_mae), 4),
    }


def _compute_row_a_chr89() -> dict:
    """Exact single-bp alignment of chr89_pred_39.npz (M0, M3) with melody_chr89_dump.npz (Obs y, Melody 40.3M)."""
    c = np.load(V64 / "chr89_pred_39.npz", allow_pickle=True)
    m = np.load(V64 / "melody_chr89_dump.npz", allow_pickle=True)
    pos_c = c["pos"]
    chrom_c = c["chrom"]
    pred_m0 = c["pred_m0"]
    pred_m3 = c["pred_m3"]
    tracks = [str(t) for t in c["tracks"]]

    # Index 3-step diffs in chr89_pred_39 to map melody window_id -> (chrom, window_start)
    dp = np.diff(pos_c)
    diff3_map: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for i in range(len(dp) - 2):
        if chrom_c[i] == chrom_c[i + 3]:
            diff3_map[(int(dp[i]), int(dp[i + 1]), int(dp[i + 2]))].append(i)

    w0 = m["w_0"][::2]
    x0 = m["x_0"][::2]
    u_w, w_starts, w_counts = np.unique(w0, return_index=True, return_counts=True)
    win_map: dict[int, tuple[str, int]] = {}
    for wi, st, cnt in zip(u_w, w_starts, w_counts):
        if cnt < 4:
            continue
        xs = x0[st : st + cnt]
        key = (int(xs[1] - xs[0]), int(xs[2] - xs[1]), int(xs[3] - xs[2]))
        cands = diff3_map.get(key, [])
        if len(cands) == 1:
            idx0 = cands[0]
            win_map[int(wi)] = (str(chrom_c[idx0]), int(pos_c[idx0] - xs[0]))
        elif len(cands) > 1:
            klen = min(cnt - 1, 8)
            for idx0 in cands:
                if idx0 + klen < len(pos_c) and np.array_equal(pos_c[idx0 : idx0 + klen] - pos_c[idx0], xs[:klen] - xs[0]):
                    win_map[int(wi)] = (str(chrom_c[idx0]), int(pos_c[idx0] - xs[0]))
                    break

    # Fast lookup: (0 for chr8 else 1) * 10^9 + pos -> row index in chr89_pred_39
    chrom_code = np.where(chrom_c == "chr8", 0, 1).astype(np.int64)
    keys_c = chrom_code * 1_000_000_000 + pos_c.astype(np.int64)
    order_c = np.argsort(keys_c)
    keys_c_sorted = keys_c[order_c]

    max_w = int(w0.max()) + 1
    win_chrom_code = np.full(max_w, -1, dtype=np.int64)
    win_start_arr = np.zeros(max_w, dtype=np.int64)
    for wi, (ch, st_p) in win_map.items():
        win_chrom_code[wi] = 0 if ch == "chr8" else 1
        win_start_arr[wi] = st_p

    lin_groups = ["Blood / Immune", "Epithelial", "Endothelial", "Mesenchymal & Neural"]
    arms = ["DNA-only (M0, 1.54M)", "Melody (40.3M)", "ChromaMethyl (M3, 1.54M)"]

    # Collect strided exact matched predictions per lineage & pooled
    lin_buf = {lg: [[], [], [], []] for lg in lin_groups}  # obs, m0, melody, m3
    all_buf = [[], [], [], []]

    for j, tr in enumerate(tracks):
        wj = m[f"w_{j}"][::2]
        xj = m[f"x_{j}"][::2]
        yj = m[f"y_{j}"][::2]
        pj = m[f"p_{j}"][::2]
        ok_w = (wj < max_w) & (win_chrom_code[np.minimum(wj, max_w - 1)] >= 0)
        wj, xj, yj, pj = wj[ok_w], xj[ok_w], yj[ok_w], pj[ok_w]
        kj = win_chrom_code[wj] * 1_000_000_000 + (win_start_arr[wj] + xj)
        idx_s = np.searchsorted(keys_c_sorted, kj)
        in_b = (idx_s < len(keys_c_sorted)) & (keys_c_sorted[np.minimum(idx_s, len(keys_c_sorted) - 1)] == kj)
        c_rows = order_c[idx_s[in_b]]
        # Stride by 8 per track (~40k CpGs/track -> ~1.5M matched points across 39 tracks!)
        y_m = yj[in_b][::8]
        p_mel = pj[in_b][::8]
        p_0 = pred_m0[c_rows[::8], j]
        p_3 = pred_m3[c_rows[::8], j]
        lg = _lineage4(tr)
        for bi, arr in enumerate((y_m, p_0, p_mel, p_3)):
            lin_buf[lg][bi].append(arr)
            all_buf[bi].append(arr[::4])

    row_a = {"arms": arms, "macro": {}, "radars": {}}
    y_all = np.concatenate(all_buf[0])
    for k, an in enumerate(arms):
        row_a["macro"][an] = _metrics8(y_all, np.concatenate(all_buf[k + 1]))
    for lg in lin_groups:
        y_l = np.concatenate(lin_buf[lg][0])
        row_a["radars"][lg] = {an: _metrics8(y_l, np.concatenate(lin_buf[lg][k + 1])) for k, an in enumerate(arms)}
    print(f"Row A (chr8/9 matched {len(win_map)}/1935 windows) done:")
    for an in arms:
        print("  ", an, row_a["macro"][an])
    return row_a


def main() -> None:
    row_a = _compute_row_a_chr89()

    print("Loading chr10 paired_dev_v1.npz & site_chromatin_state.npz...")
    pv = np.load(V64 / "paired_dev_v1.npz", allow_pickle=True)
    obs = pv["observed"]          # (107172, 39)
    val = pv["valid"].astype(bool)
    preds = pv["predictions"]     # (4, 107172, 39): M0, +ATAC, +H3K27ac, M3
    tracks = [str(t) for t in pv["track_names"]]
    pos_pv = pv["pos0"]
    arm_names = ["DNA-only (M0)", "+ATAC", "+H3K27ac", "ChromaMethyl (M3)"]

    # ---- Row B: chr10 Matched 39-Track Chromatin Ablation (4 lineages) ----
    lin_groups = ["Blood / Immune", "Epithelial", "Endothelial", "Mesenchymal & Neural"]
    row_b = {"arms": arm_names, "macro": {}, "radars": {}}
    m_all = val & np.isfinite(obs)
    for k, an in enumerate(arm_names):
        row_b["macro"][an] = _metrics8(obs[m_all], preds[k][m_all])
    for lg in lin_groups:
        cols = [j for j, t in enumerate(tracks) if _lineage4(t) == lg]
        sub_o = obs[:, cols]
        sub_v = val[:, cols] & np.isfinite(sub_o)
        row_b["radars"][lg] = {an: _metrics8(sub_o[sub_v], preds[k][:, cols][sub_v]) for k, an in enumerate(arm_names)}
    print("Row B (chr10 39-track ablation) done:", row_b["macro"]["ChromaMethyl (M3)"])

    # ---- Row C: chr10 Regulatory Chromatin States (B-cell & Monocyte) ----
    cs = np.load(V64 / "site_chromatin_state.npz", allow_pickle=True)
    pos_cs = cs["pos"]
    idx_cs = np.searchsorted(pos_cs, pos_pv)
    in_b = (idx_cs < len(pos_cs)) & (pos_cs[np.minimum(idx_cs, len(pos_cs) - 1)] == pos_pv)
    idx_safe = np.minimum(idx_cs, len(pos_cs) - 1)
    ab = in_b & ((cs["atac_b"][idx_safe] > 0) | (cs["atac_m"][idx_safe] > 0))
    ac = in_b & ((cs["h3k27ac_b"][idx_safe] > 0) | (cs["h3k27ac_m"][idx_safe] > 0))
    m1 = in_b & ((cs["h3k4me1_b"][idx_safe] > 0) | (cs["h3k4me1_m"][idx_safe] > 0))
    m3c = in_b & ((cs["h3k27me3_b"][idx_safe] > 0) | (cs["h3k27me3_m"][idx_safe] > 0))

    def _find_tr(sub: str) -> int:
        return next(i for i, t in enumerate(tracks) if sub.lower() in t.lower())

    bi, ti, mi, gi, nki = _find_tr("Blood-B"), _find_tr("Blood-T"), _find_tr("Monocytes"), _find_tr("Granulocytes"), _find_tr("Blood-NK")
    bm_cols = [bi, mi]
    states_c = {
        "Active Enh. (K27ac+)": ac & (ab | m1),
        "Open ATAC": (~ac) & ab,
        "Poised (K4me1)": (~ac) & (~ab) & m1,
        "Polycomb (K27me3)": (~ac) & (~ab) & (~m1) & m3c,
    }
    any_marked = ac | ab | m1 | m3c
    row_c = {"arms": arm_names, "macro": {}, "radars": {}}
    sub_o_m = obs[any_marked][:, bm_cols]
    sub_v_m = val[any_marked][:, bm_cols] & np.isfinite(sub_o_m)
    for k, an in enumerate(arm_names):
        row_c["macro"][an] = _metrics8(sub_o_m[sub_v_m], preds[k, any_marked][:, bm_cols][sub_v_m])
    for slbl, smask in states_c.items():
        so = obs[smask][:, bm_cols]
        sv = val[smask][:, bm_cols] & np.isfinite(so)
        row_c["radars"][slbl] = {an: _metrics8(so[sv], preds[k, smask][:, bm_cols][sv]) for k, an in enumerate(arm_names)}
    print("Row C (chromatin states) done:", row_c["macro"]["ChromaMethyl (M3)"])

    # ---- Row D: Differential Immune-Cell Methylation Contrasts (|Δβ_obs| >= 0.15) ----
    # Direct cell-type contrast prediction Δβ = β_A - β_B (hyper vs hypo classification & correlation)
    contrasts = [
        ("B − Monocyte", bi, mi),
        ("T − Monocyte", ti, mi),
        ("Gran. − Monocyte", gi, mi),
        ("NK − Monocyte", nki, mi),
    ]
    row_d = {"arms": arm_names, "macro": {}, "radars": {}}
    pool_do = []
    pool_dp = [[] for _ in range(4)]
    for clbl, i1, i2 in contrasts:
        mv = val[:, i1] & val[:, i2] & np.isfinite(obs[:, i1]) & np.isfinite(obs[:, i2])
        do = obs[mv, i1] - obs[mv, i2]
        sig = np.abs(do) >= 0.15
        do_s = do[sig]
        pool_do.append(do_s)
        row_d["radars"][clbl] = {}
        for k, an in enumerate(arm_names):
            dp_k = (preds[k, mv, i1] - preds[k, mv, i2])[sig]
            pool_dp[k].append(dp_k)
            row_d["radars"][clbl][an] = _metrics8(do_s, dp_k, thresh=0.0, clip_range=(-1.0, 1.0))
    all_do = np.concatenate(pool_do)
    for k, an in enumerate(arm_names):
        row_d["macro"][an] = _metrics8(all_do, np.concatenate(pool_dp[k]), thresh=0.0, clip_range=(-1.0, 1.0))
    print("Row D (immune Δβ contrasts) done:")
    for an in arm_names:
        print("  ", an, row_d["macro"][an])

    # ---- 5-Lineage Radars for Fig 2 ----
    lin5 = ["Blood / Immune", "Epithelial", "Endothelial", "Mesenchymal / Muscle", "Neural / Endocrine"]
    lin5_radars = {}
    for lg in lin5:
        cols = [j for j, t in enumerate(tracks) if _lineage5(t) == lg]
        so, sv = obs[:, cols], val[:, cols] & np.isfinite(obs[:, cols])
        lin5_radars[lg] = {an: _metrics8(so[sv], preds[k][:, cols][sv]) for k, an in enumerate(arm_names)}

    # ---- Pan-Cancer 339-Donor 5x5 OOF Calibration/Transition Matrix for Fig 6k ----
    pats = list(csv.DictReader(open(ATLAS / "patients.tsv", encoding="utf-8"), delimiter="\t"))
    meas = [(int(r["atlas_row"]), int(r["truth_column"])) for r in pats
            if r["measured_450k"] == "true" and r["truth_column"] not in ("", "-1")]
    ar_m = np.array([x[0] for x in meas])
    tc_m = np.array([x[1] for x in meas])
    p5 = np.load(ATLAS / "pred_5ch.npy", mmap_mode="r")[ar_m, ::15].astype(np.float32)
    mb = np.load(ATLAS / "measured_beta.npy", mmap_mode="r")[tc_m, ::15].astype(np.float32)
    mm = np.load(ATLAS / "measured_mask.npy", mmap_mode="r")[tc_m, ::15].astype(bool)
    ok_all = mm & np.isfinite(p5) & np.isfinite(mb)
    ob_f, pr_f = mb[ok_all][::8], p5[ok_all][::8]
    edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]
    tmat = np.zeros((5, 5), dtype=float)
    for i in range(5):
        mi_b = (ob_f >= edges[i]) & (ob_f < edges[i + 1])
        tot = max(int(mi_b.sum()), 1)
        for j in range(5):
            mj_b = mi_b & (pr_f >= edges[j]) & (pr_f < edges[j + 1])
            tmat[i, j] = float(mj_b.sum()) / tot * 100.0

    payload = {
        "row_a": row_a,
        "row_b": row_b,
        "row_c": row_c,
        "row_d": row_d,
        "lin5_radars": lin5_radars,
        "oof_5x5_pct": np.round(tmat, 1).tolist(),
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("WROTE:", OUT)


if __name__ == "__main__":
    main()
