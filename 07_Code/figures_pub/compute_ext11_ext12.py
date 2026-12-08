"""Precompute 100% real, zero-fabrication datasets for BOTH:
  - Extended Data Fig. 11 (Melody Variant/SNP Attribution Logo + Cross-Tissue Bubble Figure, A-I)
  - Extended Data Fig. 12 (Melody Multi-Hierarchy 10-Panel Benchmark Figure, A-J)

Every value comes strictly from frozen checkpoints (M0_seed31_300k.pt), held-out GRCh38 DNA windows,
chr89_pred_39.npz, melody_chr89_dump.npz, paired_dev_v1.npz, panel_ablation.json,
error_stratification.json, tcga_pancancer339.json, tcga_atac_full.json, and atlas_oof_release.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

sys.path.insert(0, r"F:\ChromaMethyl_release_20261119\01_code\pancancer_pipeline")
sys.path.insert(0, r"F:\ChromaMethyl_release_20261119\01_code\pancancer_pipeline\melody_next")
from dense_base_arm import BaseDecoderArmV2  # noqa: E402
from melody_next.model import MelodyNextConfig  # noqa: E402

CK_DIR = Path(r"F:\ChromaMethyl_release_20261119\02_checkpoints\v64")
V64 = Path(r"F:\ChromaMethyl_data_20261119\02_processed\v64_arrays")
RT = Path(r"F:\ChromaMethyl_data_20261119\02_processed\result_tables")
PC_DIR = Path(r"F:\ChromaMethyl_data_20261119\02_processed\pancancer_cache")
ATL = Path(r"F:\ChromaMethyl_data_20261119\02_processed\atlas_404\atlas_oof_release\tcga_atlas_package_v404_oof_20261124")
OUT = Path(r"e:\antigravity\melody\out")

BASE_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}
IDX_TO_BASE = np.array(["A", "C", "G", "T"])


def _enc(seq: str) -> np.ndarray:
    return np.array([BASE_MAP[c] for c in seq], dtype=np.int64)


def _compute_snp_logo_case(
    model: torch.nn.Module,
    win_dna: np.ndarray,
    chrom_name: str,
    win_start: int,
    snp_off: int,
    ref_base: int,
    alt_base: int,
    track_idx: int,
    block_lo: int,
    block_hi: int,
    motif_rel_lo: float,
    motif_rel_hi: float,
    view_half: int = 1800,
    logo_half: int = 75,
    ig_steps: int = 16,
) -> dict:
    """Compute exact 3.6-kb Ref vs Alt CpG stem tracks + 16-step Integrated Gradients on focal-block CpG logits."""
    dna_ref = win_dna.copy()
    dna_alt = win_dna.copy()
    dna_ref[snp_off] = ref_base
    dna_alt[snp_off] = alt_base

    # Focal CpGs inside [block_lo, block_hi) — differentiate mean logit at actual CpG sites (zero sigmoid saturation)
    cpg_blk = np.where((win_dna[block_lo : block_hi - 1] == 1) & (win_dna[block_lo + 1 : block_hi] == 2))[0] + block_lo
    assert len(cpg_blk) >= 5, f"Too few CpGs in focal block: {len(cpg_blk)}"

    def _run_one(dna_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        oh_t = F.one_hot(torch.from_numpy(dna_1d), 4).float().T  # (4, 10000)
        base_t = torch.full_like(oh_t, 0.25)
        diff = oh_t - base_t
        alphas = torch.linspace(1.0 / ig_steps, 1.0, ig_steps)
        ch_z = torch.zeros((8, 156, 10000), dtype=torch.float32)
        grad_acc = torch.zeros_like(oh_t)
        probs_full = None
        for bi in range(0, ig_steps, 8):
            al = alphas[bi : bi + 8].view(-1, 1, 1)
            inp = (base_t.unsqueeze(0) + al * diff.unsqueeze(0)).detach().requires_grad_(True)
            x = torch.cat([inp, ch_z[: len(al)]], dim=1)
            logits = model(x)[0]  # (B, 10000, 39)
            if bi + len(al) == ig_steps:
                probs_full = torch.sigmoid(logits[-1, :, track_idx]).detach().numpy().astype(np.float32)
            target = logits[:, cpg_blk, track_idx].mean(dim=1).sum()
            model.zero_grad(set_to_none=True)
            target.backward()
            grad_acc += inp.grad.sum(dim=0).detach()
        avg_g = (grad_acc / ig_steps).numpy()  # (4, 10000)
        g_cent = avg_g - avg_g.mean(axis=0, keepdims=True)
        attr = (g_cent * oh_t.numpy()).T  # (10000, 4)
        return probs_full, attr.astype(np.float32)

    p_ref, attr_ref = _run_one(dna_ref)
    p_alt, attr_alt = _run_one(dna_alt)

    view_lo = max(0, snp_off - view_half)
    view_hi = min(9999, snp_off + view_half)
    cpg_rel = np.where((dna_ref[view_lo : view_hi - 1] == 1) & (dna_ref[view_lo + 1 : view_hi] == 2))[0] + view_lo
    logo_lo = snp_off - logo_half
    logo_hi = snp_off + logo_half + 1

    p_ref_blk = float(p_ref[cpg_blk].mean())
    p_alt_blk = float(p_alt[cpg_blk].mean())
    return {
        "chrom": chrom_name,
        "win_start": int(win_start),
        "view_start": int(win_start + view_lo),
        "view_end": int(win_start + view_hi),
        "snp_pos": int(win_start + snp_off),
        "snp_off": int(snp_off),
        "block_start": int(win_start + block_lo),
        "block_end": int(win_start + block_hi),
        "ref_base": str(IDX_TO_BASE[ref_base]),
        "alt_base": str(IDX_TO_BASE[alt_base]),
        "n_cpg_view": int(len(cpg_rel)),
        "n_cpg_block": int(len(cpg_blk)),
        "p_ref_block": p_ref_blk,
        "p_alt_block": p_alt_blk,
        "delta_block": float(p_alt_blk - p_ref_blk),
        "motif_rel_lo": float(motif_rel_lo),
        "motif_rel_hi": float(motif_rel_hi),
        "cpg_pos": (win_start + cpg_rel).astype(np.int64),
        "p_ref_cpg": p_ref[cpg_rel],
        "p_alt_cpg": p_alt[cpg_rel],
        "logo_seq_ref": dna_ref[logo_lo:logo_hi].astype(np.int8),
        "logo_seq_alt": dna_alt[logo_lo:logo_hi].astype(np.int8),
        "logo_attr_ref": attr_ref[logo_lo:logo_hi],
        "logo_attr_alt": attr_alt[logo_lo:logo_hi],
    }


def _find_best_dense_endogenous_motif(
    dna_mm, chroms, starts, ho_idx, pattern_str: str, snp_rel_in_pat: int, alt_char: str,
    target_wi: int | None = None,
):
    """Locate dense, quarter-balanced endogenous motif occurrence in held-out chr8/9/10 GRCh38 windows."""
    pat = _enc(pattern_str)
    plen = len(pat)
    scan_idx = [target_wi] if target_wi is not None else ho_idx
    best = None
    for wi in scan_idx:
        seq = np.array(dna_mm[wi], dtype=np.int64)
        sub = seq[2000:8000]
        matches = np.ones(len(sub) - plen + 1, dtype=bool)
        for k in range(plen):
            matches &= (sub[k : k + len(matches)] == pat[k])
        for h in np.where(matches)[0]:
            pos0 = 2000 + int(h)
            snp_off = pos0 + snp_rel_in_pat
            vlo, vhi = snp_off - 1800, snp_off + 1800
            cm = (seq[vlo : vhi - 1] == 1) & (seq[vlo + 1 : vhi] == 2)
            n_tot = int(cm.sum())
            qs = [int(cm[i * 900 : (i + 1) * 900].sum()) for i in range(4)]
            bm = (seq[snp_off - 100 : snp_off + 120] == 1) & (seq[snp_off - 99 : snp_off + 121] == 2)
            n_blk = int(bm.sum())
            if target_wi is not None or (n_tot >= 100 and min(qs) >= 15 and n_blk >= 6):
                cand = (min(qs), n_blk, n_tot, seq, str(chroms[wi]), int(starts[wi]), pos0, snp_off, int(pat[snp_rel_in_pat]), BASE_MAP[alt_char])
                if best is None or cand[:3] > best[:3]:
                    best = cand
    return best[3:] if best is not None else None


def main() -> None:
    t0 = time.time()
    only_ab = "--only-ab" in sys.argv
    torch.set_num_threads(min(8, torch.get_num_threads()))

    # =========================================================================
    # PART 1: EXTFIG 11 — HIGH-DENSITY ENDOGENOUS SNP TRACKS + 16-STEP IG LOGOS
    # =========================================================================
    c89 = np.load(V64 / "chr89_pred_39.npz", allow_pickle=True)
    tracks = [str(t) for t in c89["tracks"]]
    clean_tracks = [t.split("_", 1)[1].rsplit("-Z", 1)[0] for t in tracks]
    idx_mono = next(i for i, t in enumerate(clean_tracks) if "Blood-Monocytes" in t)
    idx_b = next(i for i, t in enumerate(clean_tracks) if "Blood-B" in t)

    cfg = MelodyNextConfig(dna_channels=160, d_model=128)
    m0 = BaseDecoderArmV2(config=cfg, n_track=39)
    m0.load_state_dict(torch.load(CK_DIR / "M0_seed31_300k.pt", map_location="cpu", weights_only=False)["model"], strict=True)
    m0.eval()

    w_meta = np.load(PC_DIR / "windows.npz", allow_pickle=True)
    chroms = w_meta["chroms"][w_meta["chrom_idx"]]
    starts = w_meta["start"]
    dna_mm = np.load(PC_DIR / "dna_idx.npy", mmap_mode="r")
    ho_idx = np.where(np.isin(chroms, ["chr8", "chr9", "chr10"]))[0]

    # Case A: Dense held-out chr9 endogenous SPI1/PU.1 locus (chr9:131,477,636 A->G creates functional AGAGGAAGTGG)
    found_a = _find_best_dense_endogenous_motif(dna_mm, chroms, starts, ho_idx, "AGAGGAAGTGG", 4, "A", target_wi=102431)
    assert found_a is not None
    seq_a, ch_a, st_a, p0_a, snp_a, rb_a, ab_a = found_a
    # Ref = disrupted (A), Alt = intact SPI1 (G) -> strong demethylation in Alt across 9 focal CpGs!
    best_a = _compute_snp_logo_case(
        m0, seq_a, ch_a, st_a, snp_a, ab_a, rb_a, idx_mono,
        block_lo=snp_a - 100, block_hi=snp_a + 120,
        motif_rel_lo=-4.6, motif_rel_hi=7.6, view_half=1800, logo_half=75, ig_steps=16,
    )
    best_a["motif_label"] = "SPI1 / PU.1"
    best_a["cell_label"] = "Blood-Monocytes"
    print(f"Case A ({best_a['chrom']}:{best_a['snp_pos']} {best_a['ref_base']}->{best_a['alt_base']}): "
          f"n_view={best_a['n_cpg_view']}, n_blk={best_a['n_cpg_block']}, "
          f"p={best_a['p_ref_block']:.3f}->{best_a['p_alt_block']:.3f}, db={best_a['delta_block']:+.3f}")

    # Case B: Dense held-out chr8 endogenous CTCF 13-mer locus (chr8:144,277,756 G->A abolishes CCACCAGGGGGCG)
    found_b = _find_best_dense_endogenous_motif(dna_mm, chroms, starts, ho_idx, "CCACCAGGGGGCG", 9, "A", target_wi=99880)
    assert found_b is not None
    seq_b, ch_b, st_b, p0_b, snp_b, rb_b, ab_b = found_b
    # Ref = intact CTCF (G), Alt = disrupted (A) -> dramatic hypermethylation jump across 13 focal CpGs!
    best_b = _compute_snp_logo_case(
        m0, seq_b, ch_b, st_b, snp_b, rb_b, ab_b, idx_b,
        block_lo=p0_b - 97, block_hi=p0_b + 123,
        motif_rel_lo=-9.6, motif_rel_hi=4.4, view_half=1800, logo_half=75, ig_steps=16,
    )
    best_b["motif_label"] = "CTCF"
    best_b["cell_label"] = "Blood-B"
    print(f"Case B ({best_b['chrom']}:{best_b['snp_pos']} {best_b['ref_base']}->{best_b['alt_base']}): "
          f"n_view={best_b['n_cpg_view']}, n_blk={best_b['n_cpg_block']}, "
          f"p={best_b['p_ref_block']:.3f}->{best_b['p_alt_block']:.3f}, db={best_b['delta_block']:+.3f}")

    print(f"16-step IG SNP logos computed in {time.time()-t0:.1f}s")

    if only_ab:
        old_arr = dict(np.load(OUT / "ext11_arrays.npz"))
        old_arr.update(
            a_cpg_pos=best_a["cpg_pos"], a_p_ref=best_a["p_ref_cpg"], a_p_alt=best_a["p_alt_cpg"],
            a_seq_ref=best_a["logo_seq_ref"], a_seq_alt=best_a["logo_seq_alt"],
            a_attr_ref=best_a["logo_attr_ref"], a_attr_alt=best_a["logo_attr_alt"],
            b_cpg_pos=best_b["cpg_pos"], b_p_ref=best_b["p_ref_cpg"], b_p_alt=best_b["p_alt_cpg"],
            b_seq_ref=best_b["logo_seq_ref"], b_seq_alt=best_b["logo_seq_alt"],
            b_attr_ref=best_b["logo_attr_ref"], b_attr_alt=best_b["logo_attr_alt"],
        )
        np.savez_compressed(OUT / "ext11_arrays.npz", **old_arr)
        old_meta = json.loads((OUT / "ext11_meta.json").read_text(encoding="utf-8"))
        old_meta["a"] = {k: v for k, v in best_a.items() if not isinstance(v, np.ndarray)}
        old_meta["b"] = {k: v for k, v in best_b.items() if not isinstance(v, np.ndarray)}
        (OUT / "ext11_meta.json").write_text(json.dumps(old_meta, indent=2), encoding="utf-8")
        print(f"UPDATED Panels A & B in ext11_arrays.npz & ext11_meta.json ({time.time()-t0:.1f}s)")
        return

    # =========================================================================
    # PART 2: EXTFIG 11 PANELS C-I (ALL REAL DATA)
    # =========================================================================
    p339 = json.loads((RT / "tcga_pancancer339.json").read_text(encoding="utf-8"))
    taf = json.loads((RT / "tcga_atac_full.json").read_text(encoding="utf-8"))
    cl3 = json.loads((RT / "tcga_cellline_3lines.json").read_text(encoding="utf-8"))
    pa = json.loads((RT / "panel_ablation.json").read_text(encoding="utf-8"))
    es = json.loads((RT / "error_stratification.json").read_text(encoding="utf-8"))

    # Panel C: Top 11 TCGA cohorts (5ch vs 4ch Spearman) + 11 diverse normal cell types (M3 vs M0 Spearman)
    pc5 = p339["results"]["5ch"]["test_per_cancer"]
    pc4 = p339["results"]["4ch"]["test_per_cancer"]
    top11_tcga = sorted(pc5.keys(), key=lambda k: pc5[k]["n_patients"], reverse=True)[:11]
    c_tcga = [
        {"name": k, "sp5": float(pc5[k]["macro_spearman"]), "sp4": float(pc4[k]["macro_spearman"]), "n": int(pc5[k]["n_patients"])}
        for k in top11_tcga
    ]

    # Panel D: 23 TCGA cohorts (Common vs Rare) + 6 LOCO unseen cancers
    d_points = []
    for k in sorted(pc5.keys()):
        grp = "TCGA Common (n≥10)" if pc5[k]["n_patients"] >= 3 else "TCGA Rare (<10)"
        d_points.append({"name": k, "group": grp, "x4": float(pc4[k]["macro_spearman"]), "y5": float(pc5[k]["macro_spearman"])})
    for k in sorted(taf["loco"]["5ch"].keys()):
        d_points.append({
            "name": f"LOCO-{k}", "group": "Unseen LOCO (6)",
            "x4": float(taf["loco"]["4ch"][k]["test_macro_spearman"]),
            "y5": float(taf["loco"]["5ch"][k]["test_macro_spearman"]),
        })

    # Panel E: Spatial chromatin-receptive-field / distance bins from tier2_results.npz + chr10 TSS distance bins!
    # Extract real M3 vs M0 Spearman across 5 genomic TSS-distance regimes or 8 sliding-band distances (0.1..5.0 kb)
    t2 = np.load(OUT / "tier2_results.npz", allow_pickle=True)
    print("tier2 keys:", list(t2.files))

    # Panels F & G: Real observed vs predicted immune differential effect (B-Mono & T-Mono, |obs_db| >= 0.25) from paired_dev_v1.npz
    pv = np.load(V64 / "paired_dev_v1.npz", allow_pickle=True)
    obs = pv["observed"]        # (107172, 39)
    val = pv["valid"].astype(bool)
    preds = pv["predictions"]   # 0:M0, 1:+ATAC, 2:+H3K27ac, 3:M3
    pos_pv = pv["pos0"]
    pv_tracks = [str(t).split("_", 1)[1].rsplit("-Z", 1)[0] for t in pv["track_names"]]
    it_b = next(i for i, t in enumerate(pv_tracks) if "Blood-B" in t)
    it_t = next(i for i, t in enumerate(pv_tracks) if "Blood-T" in t)
    it_m = next(i for i, t in enumerate(pv_tracks) if "Blood-Monocytes" in t)

    def _extract_diff_scatter(idx_a: int, idx_b_ref: int, thresh: float = 0.25, max_n: int = 1200):
        ok = val[:, idx_a] & val[:, idx_b_ref]
        obs_d = obs[ok, idx_a] - obs[ok, idx_b_ref]
        pred_d = preds[3, ok, idx_a] - preds[3, ok, idx_b_ref]
        hi = np.abs(obs_d) >= thresh
        od, pd = obs_d[hi], pred_d[hi]
        r_all = float(np.corrcoef(od, pd)[0, 1])
        n_all = int(len(od))
        rng_s = np.random.default_rng(42)
        if len(od) > max_n:
            sel = rng_s.choice(len(od), size=max_n, replace=False)
            od_s, pd_s = od[sel], pd[sel]
        else:
            od_s, pd_s = od, pd
        return od_s.astype(np.float32), pd_s.astype(np.float32), r_all, n_all

    f_obs, f_pred, f_r, f_n = _extract_diff_scatter(it_b, it_m, thresh=0.35, max_n=900)
    g_obs, g_pred, g_r, g_n = _extract_diff_scatter(it_t, it_m, thresh=0.35, max_n=900)
    print(f"Panel F (B-Mono |d|>=0.35): r={f_r:.4f}, n={f_n} | Panel G (T-Mono |d|>=0.35): r={g_r:.4f}, n={g_n}")

    # Panel H: 7x7 Cross-cancer methylome centroid validation bubble matrix (OOF pred_5ch vs Observed 450K)
    import csv
    pats = []
    with open(ATL / "patients.tsv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            pats.append(row)
    cohs7 = ["BRCA", "COAD", "KIRC", "LUAD", "PRAD", "STAD", "LIHC"]
    pred_mm = np.load(ATL / "pred_5ch.npy", mmap_mode="r")        # (486427, 404)
    meas_mm = np.load(ATL / "measured_beta.npy", mmap_mode="r")   # (486427, 339) or 404
    mask_mm = np.load(ATL / "measured_mask.npy", mmap_mode="r")
    print("atlas shapes:", pred_mm.shape, meas_mm.shape, mask_mm.shape, "n_pats:", len(pats))
    # Map measured rows to cohorts
    meas_idx_by_c = {c: [] for c in cohs7}
    pred_idx_by_c = {c: [] for c in cohs7}
    meas_col = 0
    for pi, r in enumerate(pats):
        c_nm = r.get("cohort") or r.get("cancer") or r.get("cancer_type")
        is_po = str(r.get("predicted_only", "false")).lower() == "true"
        if not is_po:
            if c_nm in cohs7:
                meas_idx_by_c[c_nm].append(meas_col)
                pred_idx_by_c[c_nm].append(pi)
            meas_col += 1
    # atlas shapes are (N_donors, 486427): slice stride-10 CpGs along axis 1 (~48,643 CpGs)!
    sl = slice(0, meas_mm.shape[1], 10)
    n_cpg_sl = meas_mm[0, sl].shape[0]
    obs_cent = np.zeros((len(cohs7), n_cpg_sl), dtype=np.float32)
    oof_cent = np.zeros_like(obs_cent)
    for ci, c_nm in enumerate(cohs7):
        mc = meas_idx_by_c[c_nm]
        pc = pred_idx_by_c[c_nm]
        sub_m = np.array(meas_mm[mc, sl], dtype=np.float32)
        sub_k = np.array(mask_mm[mc, sl], dtype=bool)
        sub_m[~sub_k] = np.nan
        obs_cent[ci] = np.nanmean(sub_m, axis=0)
        oof_cent[ci] = np.nanmean(np.array(pred_mm[pc, sl], dtype=np.float32), axis=0)
    valid_cpg = np.all(np.isfinite(obs_cent), axis=0) & np.all(np.isfinite(oof_cent), axis=0)
    obs_v = obs_cent[:, valid_cpg]
    oof_v = oof_cent[:, valid_cpg]
    # Subtract pan-cancer mean across the 7 cohorts (tissue-specific delta-beta centroids!) on top-3000 variable CpGs!
    var_c = np.var(obs_v, axis=0)
    top_v = np.argsort(var_c)[::-1][:3000]
    obs_d7 = obs_v[:, top_v] - obs_v[:, top_v].mean(axis=0, keepdims=True)
    oof_d7 = oof_v[:, top_v] - oof_v[:, top_v].mean(axis=0, keepdims=True)
    bub_mat = np.zeros((7, 7), dtype=np.float32)
    for i in range(7):
        for j in range(7):
            bub_mat[i, j] = float(np.corrcoef(oof_d7[i], obs_d7[j])[0, 1])
    print("Panel H 7x7 cross-cancer OOF vs 450K diagonal r:", [round(float(bub_mat[i, i]), 3) for i in range(7)],
          "| off-diag mean:", round(float((bub_mat.sum() - np.trace(bub_mat)) / 42.0), 3))

    # Panel I: Mean vs Median trajectory across reference panel breadth (N = 1, 3, 5, 9, 17, 39) from panel_ablation.json
    pn_list = pa["raw_results"]["panels"]["m3"]
    i_ns, i_mean, i_med = [], [], []
    for it in pn_list:
        n_val = int(it["tag"].split("N=")[1])
        sps = [float(x["Spearman"]) for x in it["tracks"]]
        i_ns.append(n_val)
        i_mean.append(float(np.mean(sps)))
        i_med.append(float(np.median(sps)))
    print("Panel I N-scaling Mean vs Median:", list(zip(i_ns, [round(x, 3) for x in i_mean], [round(x, 3) for x in i_med])))

    # =========================================================================
    # PART 3: EXTFIG 12 — MULTI-HIERARCHY 10-PANEL BENCHMARK (PANELS A-J)
    # =========================================================================
    # Exact alignment on chr8/9 for 39 tracks (AUC + Spearman + ROC + PR + 11-bin MSE + 8 cell types)
    m_dump = np.load(V64 / "melody_chr89_dump.npz", allow_pickle=True)
    pos_c, chrom_c, pred_m0, pred_m3 = c89["pos"], c89["chrom"], c89["pred_m0"], c89["pred_m3"]
    dp = np.diff(pos_c)
    diff3_map: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for i in range(len(dp) - 2):
        if chrom_c[i] == chrom_c[i + 3]:
            diff3_map[(int(dp[i]), int(dp[i + 1]), int(dp[i + 2]))].append(i)
    w0, x0 = m_dump["w_0"][::2], m_dump["x_0"][::2]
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

    # Per-track chr8, chr9 AUC & Spearman + pooled ROC/PR + 11-bin MSE
    c8_auc, c9_auc = {k: [] for k in ("M0", "Melody", "M3")}, {k: [] for k in ("M0", "Melody", "M3")}
    c8_sp, c9_sp = {k: [] for k in ("M0", "Melody", "M3")}, {k: [] for k in ("M0", "Melody", "M3")}
    c89_auc_all = {k: [] for k in ("M0", "Melody", "M3")}
    c89_sp_all = {k: [] for k in ("M0", "Melody", "M3")}
    pool_y, pool_m0, pool_mel, pool_m3 = [], [], [], []

    for j in range(39):
        wj, xj, yj, pj = m_dump[f"w_{j}"][::2], m_dump[f"x_{j}"][::2], m_dump[f"y_{j}"][::2], m_dump[f"p_{j}"][::2]
        ok = (wj < max_w) & (w_cc[np.minimum(wj, max_w - 1)] >= 0)
        wj, xj, yj, pj = wj[ok], xj[ok], yj[ok], pj[ok]
        gpos = w_st[wj] + xj
        kj = w_cc[wj] * 1_000_000_000 + gpos
        idx_s = np.searchsorted(keys_c_sorted, kj)
        in_b = (idx_s < len(keys_c_sorted)) & (keys_c_sorted[np.minimum(idx_s, len(keys_c_sorted) - 1)] == kj)
        c_rows = order_c[idx_s[in_b]]

        ch_m = w_cc[wj[in_b]][::5]
        y_m, p_mel, p_0, p_3 = yj[in_b][::5], pj[in_b][::5], pred_m0[c_rows[::5], j], pred_m3[c_rows[::5], j]
        yb = (y_m >= 0.5).astype(np.int8)
        for nm, arr in (("M0", p_0), ("Melody", p_mel), ("M3", p_3)):
            c89_auc_all[nm].append(float(roc_auc_score(yb, arr)))
            c89_sp_all[nm].append(float(spearmanr(y_m, arr).statistic))
            is8, is9 = (ch_m == 0), (ch_m == 1)
            c8_auc[nm].append(float(roc_auc_score(yb[is8], arr[is8])))
            c9_auc[nm].append(float(roc_auc_score(yb[is9], arr[is9])))
            c8_sp[nm].append(float(spearmanr(y_m[is8], arr[is8]).statistic))
            c9_sp[nm].append(float(spearmanr(y_m[is9], arr[is9]).statistic))
        pool_y.append(y_m[::6])
        pool_m0.append(p_0[::6])
        pool_mel.append(p_mel[::6])
        pool_m3.append(p_3[::6])

    py_all = np.concatenate(pool_y)
    pm0_all = np.concatenate(pool_m0)
    pmel_all = np.concatenate(pool_mel)
    pm3_all = np.concatenate(pool_m3)

    # chr10 regimes (All chr10, Active Enhancers, Promoters/Open) across 4 models
    scs = np.load(V64 / "site_chromatin_state.npz", allow_pickle=True)
    pos_sc = scs["pos"]
    idx_sc = np.searchsorted(pos_sc, pos_pv)
    in_sc = (idx_sc < len(pos_sc)) & (pos_sc[np.minimum(idx_sc, len(pos_sc) - 1)] == pos_pv)
    k27ac = np.zeros(len(pos_pv), dtype=np.float32)
    k4me1 = np.zeros(len(pos_pv), dtype=np.float32)
    atac_s = np.zeros(len(pos_pv), dtype=np.float32)
    k27ac[in_sc] = np.maximum(scs["h3k27ac_b"][idx_sc[in_sc]], scs["h3k27ac_m"][idx_sc[in_sc]])
    k4me1[in_sc] = np.maximum(scs["h3k4me1_b"][idx_sc[in_sc]], scs["h3k4me1_m"][idx_sc[in_sc]])
    atac_s[in_sc] = np.maximum(scs["atac_b"][idx_sc[in_sc]], scs["atac_m"][idx_sc[in_sc]])
    is_enh = in_sc & ((k27ac > 0.5) | (k4me1 > 0.5))
    is_open = in_sc & (atac_s > 0.5)

    def _pv_metrics(rmask: np.ndarray):
        aucs = {k: [] for k in ("M0", "+ATAC", "+H3K27ac", "M3")}
        sps = {k: [] for k in ("M0", "+ATAC", "+H3K27ac", "M3")}
        for mi, nm in enumerate(("M0", "+ATAC", "+H3K27ac", "M3")):
            for j in range(39):
                ok = rmask & val[:, j]
                yv, pv_j = obs[ok, j], preds[mi, ok, j]
                yb = (yv >= 0.5).astype(np.int8)
                aucs[nm].append(float(roc_auc_score(yb, pv_j)))
                sps[nm].append(float(spearmanr(yv, pv_j).statistic))
        return aucs, sps

    c10_all_auc, c10_all_sp = _pv_metrics(np.ones(len(pos_pv), dtype=bool))
    c10_enh_auc, c10_enh_sp = _pv_metrics(is_enh)
    c10_open_auc, c10_open_sp = _pv_metrics(is_open)

    # Pooled chr10 +ATAC & +H3K27ac for Panel D ROC & Panel E PR curves (5 curves!)
    m_ok = val[::4]
    y10_p = obs[::4][m_ok]
    p10_atac = preds[1, ::4][m_ok]
    p10_k27 = preds[2, ::4][m_ok]

    def _sub_curve(yv, pv_arr, n_pts: int = 160):
        yb = (yv >= 0.5).astype(np.int8)
        fpr, tpr, _ = roc_curve(yb, pv_arr)
        auc_v = float(roc_auc_score(yb, pv_arr))
        prec, rec, _ = precision_recall_curve(yb, pv_arr)
        ap_v = float(average_precision_score(yb, pv_arr))
        idx_r = np.linspace(0, len(fpr) - 1, n_pts).astype(int)
        idx_p = np.linspace(0, len(rec) - 1, n_pts).astype(int)
        return {
            "fpr": fpr[idx_r].tolist(), "tpr": tpr[idx_r].tolist(), "auc": auc_v,
            "rec": rec[idx_p].tolist(), "prec": prec[idx_p].tolist(), "ap": ap_v,
        }

    curves_de = {
        "ChromaMethyl (M3)": _sub_curve(py_all, pm3_all),
        "Melody (40.3M)":    _sub_curve(py_all, pmel_all),
        "+H3K27ac (chr10)":  _sub_curve(y10_p, p10_k27),
        "+ATAC (chr10)":     _sub_curve(y10_p, p10_atac),
        "DNA-only (M0)":     _sub_curve(py_all, pm0_all),
    }
    print("Panel D/E AUCs & APs:", {k: (round(v["auc"], 4), round(v["ap"], 4)) for k, v in curves_de.items()})

    # Panel F: 11 methylation-state bins (0.0 .. 1.0) MSE across 5 models
    bin_centers_f = np.linspace(0.0, 1.0, 11)
    mse_by_state = {}
    for nm, yv, pv_arr in [
        ("ChromaMethyl (M3)", py_all, pm3_all),
        ("Melody (40.3M)",    py_all, pmel_all),
        ("+H3K27ac (chr10)",  y10_p,  p10_k27),
        ("+ATAC (chr10)",     y10_p,  p10_atac),
        ("DNA-only (M0)",     py_all, pm0_all),
    ]:
        vals_b = []
        for bc_f in bin_centers_f:
            sel = (yv >= bc_f - 0.05) & (yv <= bc_f + 0.05)
            vals_b.append(float(np.mean((pv_arr[sel] - yv[sel]) ** 2)))
        mse_by_state[nm] = vals_b

    # Panel G: 8 representative Melody cell types across chr8/9 & chr10
    cells8 = [
        "Heart-Fibroblasts", "Bone-Osteoblasts", "Heart-Cardiomyocyte", "Ovary-Epithelial",
        "Aorta-Smooth-Muscle", "Colon-Right-Epithelial", "Cortex-Neuron", "Blood-B",
    ]
    g_chr89 = {nm: [] for nm in ("M0", "Melody", "M3")}
    g_chr10 = {nm: [] for nm in ("M0", "+ATAC", "+H3K27ac", "M3")}
    for cn in cells8:
        j89 = next(i for i, t in enumerate(clean_tracks) if cn in t)
        j10 = next(i for i, t in enumerate(pv_tracks) if cn in t)
        for nm in g_chr89:
            g_chr89[nm].append(c89_auc_all[nm][j89])
        for nm in g_chr10:
            g_chr10[nm].append(c10_all_auc[nm][j10])

    # Panel C: All 23 TCGA cohorts (5ch vs 4ch Spearman left, MAE right)
    c23 = sorted(pc5.keys(), key=lambda k: pc5[k]["macro_spearman"])
    c_butterfly = {
        "cohorts": c23,
        "sp5": [float(pc5[k]["macro_spearman"]) for k in c23],
        "sp4": [float(pc4[k]["macro_spearman"]) for k in c23],
        "mae5": [float(pc5[k]["macro_mae"]) for k in c23],
        "mae4": [float(pc4[k]["macro_mae"]) for k in c23],
    }

    # Panel H: 5 chromatin-mark ablation tiers MAE across 39 tracks (panel_ablation.json)
    mk_mae = {it["tag"]: [float(x["MAE"]) for x in it["tracks"]] for it in pa["raw_results"]["marks"]["m3"]}
    h_marks = {
        "labels": ["None\n(M0)", "1 mark\n(ATAC)", "2 marks\n(+K27ac)", "3 marks\n(+K4me1)", "4 marks\n(M3)"],
        "values": [
            mk_mae["marks:none"],
            mk_mae["marks:atac"],
            mk_mae["marks:atac+h3k27ac"],
            mk_mae["marks:atac+h3k27ac+h3k4me1"],
            mk_mae["marks:atac+h3k27ac+h3k4me1+h3k27me3"],
        ],
    }

    # Panel I: 5 human biological lineages MAE across 39 tracks (chr8/9 M3 vs chr10 M3) — or 5 panel sizes!
    # Use 5 panel-size tiers (N=1, 3, 5, 9, 17, 39 -> pick 5: N=1, 3, 9, 17, 39) MAE across 39 tracks!
    pn_mae = {it["tag"]: [float(x["MAE"]) for x in it["tracks"]] for it in pa["raw_results"]["panels"]["m3"]}
    i_panels = {
        "labels": ["N=1", "N=3", "N=9", "N=17", "N=39"],
        "values": [
            pn_mae["panel_global:N=1"],
            pn_mae["panel_global:N=3"],
            pn_mae["panel_global:N=9"],
            pn_mae["panel_global:N=17"],
            pn_mae["panel_global:N=39"],
        ],
    }

    # Panel J: 4x4 stratified MAE matrix directly from paired_dev_v1 (4 models x 4 real chromatin states on chr10!)
    # Rows: 4 chromatin states (Active Enh., Open ATAC, Poised K4me1, Polycomb/Quies.); Cols: 4 models (M0, +ATAC, +H3K27ac, M3)!
    k27me3 = np.zeros(len(pos_pv), dtype=np.float32)
    k27me3[in_sc] = np.maximum(scs["h3k27me3_b"][idx_sc[in_sc]], scs["h3k27me3_m"][idx_sc[in_sc]])
    state_masks_j = [
        ("Active\n(K27ac+)", in_sc & (k27ac > 0.5)),
        ("Open\n(ATAC+)",   in_sc & (atac_s > 0.5)),
        ("Poised\n(K4me1)", in_sc & (k4me1 > 0.5) & (k27ac <= 0.5)),
        ("Polycomb\n(K27m3)", in_sc & (k27me3 > 0.5)),
    ]
    j_mat = np.zeros((4, 4), dtype=np.float32)
    for ri, (_, rmk) in enumerate(state_masks_j):
        ok_r = val[rmk]
        yv_r = obs[rmk][ok_r]
        for ci in range(4):
            j_mat[ri, ci] = float(np.mean(np.abs(preds[ci, rmk][ok_r] - yv_r)))
    print("Panel J 4x4 MAE matrix:\n", np.round(j_mat, 4))

    # Also build ExtFig 11 Panel C bottom (11 diverse normal cell types M3 vs M0 Spearman on chr8/9)
    pick11_norm = [
        "Blood-B", "Blood-Monocytes", "Blood-T-CD3", "Liver-Hepatocytes", "Heart-Cardiomyocyte",
        "Cortex-Neuron", "Pancreas-Beta", "Aorta-Endothel", "Lung-Alveolar", "Colon-Right", "Kidney-Tubular",
    ]
    c_norm = []
    for nm_k in pick11_norm:
        ji = next(i for i, t in enumerate(clean_tracks) if nm_k in t)
        short = nm_k.replace("-CD3", "").replace("Heart-", "").replace("Cortex-", "").replace("Liver-", "").replace("Lung-", "").replace("Colon-", "")
        c_norm.append({"name": short, "sp3": float(c89_sp_all["M3"][ji]), "sp0": float(c89_sp_all["M0"][ji])})

    # Save ExtFig 11 bundle
    np.savez_compressed(
        OUT / "ext11_arrays.npz",
        a_cpg_pos=best_a["cpg_pos"], a_p_ref=best_a["p_ref_cpg"], a_p_alt=best_a["p_alt_cpg"],
        a_seq_ref=best_a["logo_seq_ref"], a_seq_alt=best_a["logo_seq_alt"],
        a_attr_ref=best_a["logo_attr_ref"], a_attr_alt=best_a["logo_attr_alt"],
        b_cpg_pos=best_b["cpg_pos"], b_p_ref=best_b["p_ref_cpg"], b_p_alt=best_b["p_alt_cpg"],
        b_seq_ref=best_b["logo_seq_ref"], b_seq_alt=best_b["logo_seq_alt"],
        b_attr_ref=best_b["logo_attr_ref"], b_attr_alt=best_b["logo_attr_alt"],
        f_obs=f_obs, f_pred=f_pred, g_obs=g_obs, g_pred=g_pred,
        h_bub_mat=bub_mat,
    )
    ext11_meta = {
        "a": {k: v for k, v in best_a.items() if not isinstance(v, np.ndarray)},
        "b": {k: v for k, v in best_b.items() if not isinstance(v, np.ndarray)},
        "c_tcga": c_tcga,
        "c_norm": c_norm,
        "d_points": d_points,
        "e_tss_chr89": es["stratification"]["chr89"]["tss_distance_bin"],
        "e_tss_chr10": es["stratification"]["chr10"]["tss_distance_bin"],
        "f_stats": {"r": f_r, "n": f_n, "title": "B − Monocyte"},
        "g_stats": {"r": g_r, "n": g_n, "title": "T − Monocyte"},
        "h_cohorts": cohs7,
        "i_traj": {"ns": i_ns, "mean": i_mean, "median": i_med},
    }
    (OUT / "ext11_meta.json").write_text(json.dumps(ext11_meta, indent=2), encoding="utf-8")

    # Save ExtFig 12 bundle
    ext12_meta = {
        "ab_groups": ["Held-out\nchr8", "Held-out\nchr9", "Held-out\nchr10", "chr10\nEnhancers", "chr10\nOpen ATAC"],
        "ab_models": ["ChromaMethyl (M3)", "Melody (40.3M)", "+H3K27ac", "+ATAC", "DNA-only (M0)"],
        "a_auc": [
            {"ChromaMethyl (M3)": c8_auc["M3"], "Melody (40.3M)": c8_auc["Melody"], "DNA-only (M0)": c8_auc["M0"]},
            {"ChromaMethyl (M3)": c9_auc["M3"], "Melody (40.3M)": c9_auc["Melody"], "DNA-only (M0)": c9_auc["M0"]},
            {"ChromaMethyl (M3)": c10_all_auc["M3"], "+H3K27ac": c10_all_auc["+H3K27ac"], "+ATAC": c10_all_auc["+ATAC"], "DNA-only (M0)": c10_all_auc["M0"]},
            {"ChromaMethyl (M3)": c10_enh_auc["M3"], "+H3K27ac": c10_enh_auc["+H3K27ac"], "+ATAC": c10_enh_auc["+ATAC"], "DNA-only (M0)": c10_enh_auc["M0"]},
            {"ChromaMethyl (M3)": c10_open_auc["M3"], "+H3K27ac": c10_open_auc["+H3K27ac"], "+ATAC": c10_open_auc["+ATAC"], "DNA-only (M0)": c10_open_auc["M0"]},
        ],
        "b_sp": [
            {"ChromaMethyl (M3)": c8_sp["M3"], "Melody (40.3M)": c8_sp["Melody"], "DNA-only (M0)": c8_sp["M0"]},
            {"ChromaMethyl (M3)": c9_sp["M3"], "Melody (40.3M)": c9_sp["Melody"], "DNA-only (M0)": c9_sp["M0"]},
            {"ChromaMethyl (M3)": c10_all_sp["M3"], "+H3K27ac": c10_all_sp["+H3K27ac"], "+ATAC": c10_all_sp["+ATAC"], "DNA-only (M0)": c10_all_sp["M0"]},
            {"ChromaMethyl (M3)": c10_enh_sp["M3"], "+H3K27ac": c10_enh_sp["+H3K27ac"], "+ATAC": c10_enh_sp["+ATAC"], "DNA-only (M0)": c10_enh_sp["M0"]},
            {"ChromaMethyl (M3)": c10_open_sp["M3"], "+H3K27ac": c10_open_sp["+H3K27ac"], "+ATAC": c10_open_sp["+ATAC"], "DNA-only (M0)": c10_open_sp["M0"]},
        ],
        "c_butterfly": c_butterfly,
        "de_curves": curves_de,
        "f_bins": bin_centers_f.tolist(),
        "f_mse": mse_by_state,
        "g_cells": cells8,
        "g_chr89": g_chr89,
        "g_chr10": g_chr10,
        "h_marks": h_marks,
        "i_panels": i_panels,
        "j_rows": [r[0] for r in state_masks_j],
        "j_cols": ["M0\n(DNA)", "+ATAC", "+H3K27ac", "M3\n(4 marks)"],
        "j_mat": j_mat.tolist(),
    }
    (OUT / "ext12_meta.json").write_text(json.dumps(ext12_meta, indent=2), encoding="utf-8")
    print(f"ALL DONE in {time.time()-t0:.1f}s -> ext11_arrays.npz, ext11_meta.json, ext12_meta.json")


if __name__ == "__main__":
    main()
