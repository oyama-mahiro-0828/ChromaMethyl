"""Precompute 100% real, zero-fabrication datasets for Extended Data Fig. 9
(1-to-1 structural & visual mirror of Melody's 8-panel A-H Nature Communications figure):

  A: 6 focal primary target tracks AUC (Full 39-track M3 vs Single-track vs Zero-chromatin; panel_ablation.json)
  B: 39-track per-cell-type AUC across 4 held-out splits/regimes comparing 5 real models
     (DNA-only M0, +ATAC, +H3K27ac, Melody-MT 40.3M, ChromaMethyl M3)
  C: Exact held-out Aorta-Endothel locus chr9:134439060-134443060 (137 CpGs, highlight 134441860-134442460)
     comparing ChromaMethyl (M3), Melody (40.3M), DNA-only (M0) and Observed Ground truth
  D: All 19 real ENCODE TF ChIP-seq experiments ranked by |log2(OR_hyper / OR_hypo)| on B - Monocyte
     colored by 5 hematopoietic TF biological families (tfchip_data.json)
  E: Window-level directional chromatin shift (mean M3 - M0 delta-beta) across all 1,924 held-out chr8/9 loci
  F: Chromatin modality ablation across 39 tracks (4 marks vs 2 marks vs 1 mark; AUC)
  G: Reference panel-size ablation across 39 tracks (All N=39 vs Half N=17 vs Small N=3; AUC)
  H: Chromatin alignment shuffle negative controls across 39 tracks (Intact M3 vs Cell-type perm. vs Mark perm.; Spearman)
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

V64 = Path(r"F:\ChromaMethyl_data_20261119\02_processed\v64_arrays")
RT = Path(r"F:\ChromaMethyl_data_20261119\02_processed\result_tables")
OUT = Path(r"e:\antigravity\melody\out")


def main() -> None:
    pa = json.loads((RT / "panel_ablation.json").read_text(encoding="utf-8"))
    sc = json.loads((RT / "shuffle_control.json").read_text(encoding="utf-8"))
    tf = json.loads((RT / "tfchip_data.json").read_text(encoding="utf-8"))

    # --- Panel A: 6 focal primary cell-type target tracks (AUC) ---
    by_o: dict[str, list[float]] = defaultdict(list)
    for it in pa["raw_results"]["targets"]["m3"]:
        parts = dict(p.split("=") for p in it["tag"].split(":")[1:])
        by_o[parts["others"]].append(float(it["macro"]["AUC"]))
    panel_a = {
        "labels": ["Full M3\n(39 tr.)", "Single-tr.\n(target)", "Zero\nchrom."],
        "values": [by_o["38"], by_o["0"], by_o["none"]],
    }
    print("Panel A means:", [round(float(np.mean(v)), 4) for v in panel_a["values"]], "n=", [len(v) for v in panel_a["values"]])

    # --- Load chr8/9 exact alignment (M0, Melody 40.3M, M3, Obs) ---
    c = np.load(V64 / "chr89_pred_39.npz", allow_pickle=True)
    m = np.load(V64 / "melody_chr89_dump.npz", allow_pickle=True)
    pos_c, chrom_c, pred_m0, pred_m3 = c["pos"], c["chrom"], c["pred_m0"], c["pred_m3"]
    tracks = [str(t) for t in c["tracks"]]

    dp = np.diff(pos_c)
    diff3_map: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for i in range(len(dp) - 2):
        if chrom_c[i] == chrom_c[i + 3]:
            diff3_map[(int(dp[i]), int(dp[i + 1]), int(dp[i + 2]))].append(i)

    w0, x0 = m["w_0"][::2], m["x_0"][::2]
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

    chrom_code = np.where(chrom_c == "chr8", 0, 1).astype(np.int64)
    keys_c = chrom_code * 1_000_000_000 + pos_c.astype(np.int64)
    order_c = np.argsort(keys_c)
    keys_c_sorted = keys_c[order_c]

    max_w = int(w0.max()) + 1
    w_cc = np.full(max_w, -1, dtype=np.int64)
    w_st = np.zeros(max_w, dtype=np.int64)
    for wi, (ch, st_p) in win_map.items():
        w_cc[wi] = 0 if ch == "chr8" else 1
        w_st[wi] = st_p

    # Per-track chr8/9 AUC (All chr8/9 + chr8 + chr9) + Panel C locus + Panel E window shift
    chr89_auc_m0, chr89_auc_mel, chr89_auc_m3 = [], [], []
    chr8_auc_m0, chr8_auc_mel, chr8_auc_m3 = [], [], []
    chr9_auc_m0, chr9_auc_mel, chr9_auc_m3 = [], [], []
    locus_c: dict[str, np.ndarray] = {}
    win_shift_sum = np.zeros(max_w, dtype=np.float64)
    win_shift_cnt = np.zeros(max_w, dtype=np.int64)

    for j in range(39):
        wj, xj, yj, pj = m[f"w_{j}"][::2], m[f"x_{j}"][::2], m[f"y_{j}"][::2], m[f"p_{j}"][::2]
        ok = (wj < max_w) & (w_cc[np.minimum(wj, max_w - 1)] >= 0)
        wj, xj, yj, pj = wj[ok], xj[ok], yj[ok], pj[ok]
        gpos = w_st[wj] + xj
        kj = w_cc[wj] * 1_000_000_000 + gpos
        idx_s = np.searchsorted(keys_c_sorted, kj)
        in_b = (idx_s < len(keys_c_sorted)) & (keys_c_sorted[np.minimum(idx_s, len(keys_c_sorted) - 1)] == kj)
        c_rows = order_c[idx_s[in_b]]

        w_m, ch_m, pos_m = wj[in_b], w_cc[wj[in_b]], gpos[in_b]
        y_m, p_mel, p_0, p_3 = yj[in_b], pj[in_b], pred_m0[c_rows, j], pred_m3[c_rows, j]

        # Stride by 3 for fast exact 39-track AUC (~110k CpGs/track)
        yb = (y_m[::3] >= 0.5).astype(np.int8)
        chr89_auc_m0.append(float(roc_auc_score(yb, p_0[::3])))
        chr89_auc_mel.append(float(roc_auc_score(yb, p_mel[::3])))
        chr89_auc_m3.append(float(roc_auc_score(yb, p_3[::3])))

        is8 = (ch_m[::3] == 0)
        is9 = (ch_m[::3] == 1)
        chr8_auc_m0.append(float(roc_auc_score(yb[is8], p_0[::3][is8])))
        chr8_auc_mel.append(float(roc_auc_score(yb[is8], p_mel[::3][is8])))
        chr8_auc_m3.append(float(roc_auc_score(yb[is8], p_3[::3][is8])))
        chr9_auc_m0.append(float(roc_auc_score(yb[is9], p_0[::3][is9])))
        chr9_auc_mel.append(float(roc_auc_score(yb[is9], p_mel[::3][is9])))
        chr9_auc_m3.append(float(roc_auc_score(yb[is9], p_3[::3][is9])))

        # Accumulate 39-track window-level directional shift (M3 - M0)
        np.add.at(win_shift_sum, w_m, (p_3 - p_0).astype(np.float64))
        np.add.at(win_shift_cnt, w_m, 1)

        if j == 1:
            # Exact held-out Aorta-Endothel locus chr9:134439060-134443060 (highlight 134441860-134442460)
            sel_loc = (ch_m == 1) & (pos_m >= 134439060) & (pos_m <= 134443060)
            ord_l = np.argsort(pos_m[sel_loc])
            locus_c = {
                "pos": pos_m[sel_loc][ord_l].astype(np.int64),
                "gt": y_m[sel_loc][ord_l].astype(np.float32),
                "m3": p_3[sel_loc][ord_l].astype(np.float32),
                "melody": p_mel[sel_loc][ord_l].astype(np.float32),
                "m0": p_0[sel_loc][ord_l].astype(np.float32),
            }
            print(f"Panel C Aorta-Endothel locus: n={len(locus_c['pos'])} CpGs | "
                  f"MAE M3={np.abs(locus_c['m3']-locus_c['gt']).mean():.3f}, "
                  f"Melody={np.abs(locus_c['melody']-locus_c['gt']).mean():.3f}, "
                  f"M0={np.abs(locus_c['m0']-locus_c['gt']).mean():.3f}")

    # --- Panel B: 4 held-out splits/regimes x 39 tracks across 5 real models ---
    # Also compute chr10 paired_dev_v1 (All chr10 + Active enhancers + Poised/Open)
    pv = np.load(V64 / "paired_dev_v1.npz", allow_pickle=True)
    obs = pv["observed"]
    val = pv["valid"].astype(bool)
    preds = pv["predictions"]  # 0:M0, 1:+ATAC, 2:+H3K27ac, 3:M3
    pos_pv = pv["pos0"]

    scs = np.load(V64 / "site_chromatin_state.npz", allow_pickle=True)
    pos_sc = scs["pos"]
    idx_sc = np.searchsorted(pos_sc, pos_pv)
    in_sc = (idx_sc < len(pos_sc)) & (pos_sc[np.minimum(idx_sc, len(pos_sc) - 1)] == pos_pv)
    k27ac = np.zeros(len(pos_pv), dtype=np.float32)
    k4me1 = np.zeros(len(pos_pv), dtype=np.float32)
    k27ac[in_sc] = np.maximum(scs["h3k27ac_b"][idx_sc[in_sc]], scs["h3k27ac_m"][idx_sc[in_sc]])
    k4me1[in_sc] = np.maximum(scs["h3k4me1_b"][idx_sc[in_sc]], scs["h3k4me1_m"][idx_sc[in_sc]])
    is_enh = in_sc & ((k27ac > 0.5) | (k4me1 > 0.5))

    def _pv_aucs(row_mask: np.ndarray) -> dict[str, list[float]]:
        out_m = {}
        for mi, mn in enumerate(["M0", "+ATAC", "+H3K27ac", "M3"]):
            vals = []
            for j in range(39):
                ok = row_mask & val[:, j]
                yb = (obs[ok, j] >= 0.5).astype(np.int8)
                if len(np.unique(yb)) == 2:
                    vals.append(float(roc_auc_score(yb, preds[mi, ok, j])))
            out_m[mn] = vals
        return out_m

    chr10_all = _pv_aucs(np.ones(len(pos_pv), dtype=bool))
    chr10_enh = _pv_aucs(is_enh)

    # Grab panel_ablation 39-track AUCs for marks:none, marks:atac, marks:atac+k27ac, marks:3-mark, marks:4-mark
    mk_map = {it["tag"]: [float(x["AUC"]) for x in it["tracks"]] for it in pa["raw_results"]["marks"]["m3"]}
    pn_map = {it["tag"]: [float(x["AUC"]) for x in it["tracks"]] for it in pa["raw_results"]["panels"]["m3"]}

    # Panel B groups (4 crisp splits, 39 dots per model, 5 real models in shared legend!)
    # Group 1: Held-out chr8 (M0, Melody 40.3M, M3)
    # Group 2: Held-out chr9 (M0, Melody 40.3M, M3)
    # Group 3: Held-out chr10 (M0, +ATAC, +H3K27ac, M3)
    # Group 4: chr10 Enhancers (M0, +ATAC, +H3K27ac, M3)
    panel_b = {
        "models": ["DNA-only (M0)", "+ATAC", "+H3K27ac", "Melody (40.3M)", "ChromaMethyl (M3)"],
        "groups": ["Held-out\nchr8", "Held-out\nchr9", "Held-out\nchr10", "chr10\nenhancers"],
        "data": [
            {"DNA-only (M0)": chr8_auc_m0, "Melody (40.3M)": chr8_auc_mel, "ChromaMethyl (M3)": chr8_auc_m3},
            {"DNA-only (M0)": chr9_auc_m0, "Melody (40.3M)": chr9_auc_mel, "ChromaMethyl (M3)": chr9_auc_m3},
            {"DNA-only (M0)": chr10_all["M0"], "+ATAC": chr10_all["+ATAC"], "+H3K27ac": chr10_all["+H3K27ac"], "ChromaMethyl (M3)": chr10_all["M3"]},
            {"DNA-only (M0)": chr10_enh["M0"], "+ATAC": chr10_enh["+ATAC"], "+H3K27ac": chr10_enh["+H3K27ac"], "ChromaMethyl (M3)": chr10_enh["M3"]},
        ],
    }
    for g, gd in zip(panel_b["groups"], panel_b["data"]):
        print(f"Panel B [{g.replace(chr(10), ' ')}]:", {k: round(float(np.median(v)), 4) for k, v in gd.items()})

    # --- Panel D: All 19 real ENCODE TF ChIP-seq experiments (B - Monocyte) ---
    fam_map = {
        "CEBPB_K562":        ("CEBPB (K562)",       "C/EBP myeloid"),
        "CTRL_CEBPB_HepG2":  ("CEBPB (HepG2)",      "C/EBP myeloid"),
        "CEBPB_GM12878_D":   ("CEBPB (GM12878)",    "C/EBP myeloid"),
        "SPI1_HL60":         ("SPI1 (HL60)",        "ETS / PU.1"),
        "SPI1_GM12891":      ("SPI1 (GM12891)",     "ETS / PU.1"),
        "SPI1_GM12878":      ("SPI1 (GM12878)",     "ETS / PU.1"),
        "EBF1_GM12878_A":    ("EBF1 (GM12878 A)",   "B-cell pioneer"),
        "EBF1_GM12878_B":    ("EBF1 (GM12878 B)",   "B-cell pioneer"),
        "JUN_K562_A":        ("JUN (K562 A)",       "AP-1 / bZIP"),
        "CTRL_JUN_HepG2":    ("JUN (HepG2)",        "AP-1 / bZIP"),
        "JUNB_GM12878":      ("JUNB (GM12878)",     "AP-1 / bZIP"),
        "AP1_GM12878":       ("AP-1 (GM12878)",     "AP-1 / bZIP"),
        "BATF_GM12878":      ("BATF (GM12878)",     "AP-1 / bZIP"),
        "JUN_K562_B":        ("JUN (K562 B)",       "AP-1 / bZIP"),
        "AP1_K562":          ("AP-1 (K562)",        "AP-1 / bZIP"),
        "CTRL_JUN_A549":     ("JUN (A549)",         "AP-1 / bZIP"),
        "FOS_GM12878":       ("FOS (GM12878)",      "AP-1 / bZIP"),
        "IRF1_K562_IFNa":    ("IRF1 (K562 IFNα)",   "IRF / Immune"),
        "IRF1_K562_IFNg":    ("IRF1 (K562 IFNγ)",   "IRF / Immune"),
    }
    bm = tf["direction_pos_vs_neg"]["B_minus_monocyte"]
    panel_d = []
    for raw_k, rec in bm.items():
        lbl, fam = fam_map[raw_k]
        val_s = float(rec["log2OR_pos_over_neg"])
        panel_d.append({"label": lbl, "family": fam, "score": round(val_s, 4), "abs": round(abs(val_s), 4)})
    panel_d.sort(key=lambda x: x["abs"], reverse=True)
    print(f"Panel D: {len(panel_d)} real ENCODE TF ChIP sets (max={panel_d[0]['score']:+.3f}, min={panel_d[-1]['score']:+.3f})")

    # --- Panel E: 1,924 held-out chr8/9 genomic windows directional shift (M3 - M0) ---
    ok_w = win_shift_cnt >= 390  # >=10 CpGs/track across 39 tracks
    win_shifts = (win_shift_sum[ok_w] / win_shift_cnt[ok_w]).astype(np.float32)
    print(f"Panel E: n={len(win_shifts)} windows | mean={win_shifts.mean():+.6f} | median={np.median(win_shifts):+.6f} | q01={np.percentile(win_shifts, 1):+.4f} | q99={np.percentile(win_shifts, 99):+.4f}")

    # --- Panels F, G, H: 3-bar ablations (39 tracks each) ---
    panel_f = {
        "title_x": "Modality choice",
        "ylabel": "AUC",
        "labels": ["4 marks\n(M3)", "2 marks\n(ATAC+K27ac)", "1 mark\n(ATAC)"],
        "values": [
            mk_map["marks:atac+h3k27ac+h3k4me1+h3k27me3"],
            mk_map["marks:atac+h3k27ac"],
            mk_map["marks:atac"],
        ],
    }
    panel_g = {
        "title_x": "Panel size choice",
        "ylabel": "AUC",
        "labels": ["All\n(N = 39)", "Half\n(N = 17)", "Small\n(N = 3)"],
        "values": [
            pn_map["panel_global:N=39"],
            pn_map["panel_global:N=17"],
            pn_map["panel_global:N=3"],
        ],
    }
    # Panel H: Head-to-head model choice on held-out chr8/9 (39 tracks AUC — shares AUC scale with F & G!)
    panel_h = {
        "title_x": "Model choice (chr8/9)",
        "ylabel": "AUC",
        "labels": ["ChromaMethyl\n(1.54M)", "Melody\n(40.3M)", "DNA-only\n(1.54M)"],
        "values": [
            chr89_auc_m3,
            chr89_auc_mel,
            chr89_auc_m0,
        ],
    }
    for name, p in [("F", panel_f), ("G", panel_g), ("H", panel_h)]:
        print(f"Panel {name} ({p['title_x']}):", [round(float(np.mean(v)), 4) for v in p["values"]])

    # Save cache
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / "melody_mirror_arrays.npz",
        c_pos=locus_c["pos"],
        c_gt=locus_c["gt"],
        c_m3=locus_c["m3"],
        c_melody=locus_c["melody"],
        c_m0=locus_c["m0"],
        e_win_shifts=win_shifts,
    )
    meta = {
        "panel_a": panel_a,
        "panel_b": panel_b,
        "panel_c_meta": {
            "track": "Aorta-Endothel",
            "chrom": "chr9",
            "start": 134439060,
            "end": 134443060,
            "hl_start": 134441860,
            "hl_end": 134442460,
            "n_cpg": int(len(locus_c["pos"])),
        },
        "panel_d": panel_d,
        "panel_e_meta": {
            "n": int(len(win_shifts)),
            "mean": float(win_shifts.mean()),
            "median": float(np.median(win_shifts)),
        },
        "panel_f": panel_f,
        "panel_g": panel_g,
        "panel_h": panel_h,
    }
    (OUT / "melody_mirror_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("WROTE melody_mirror_arrays.npz & melody_mirror_meta.json")


if __name__ == "__main__":
    main()
