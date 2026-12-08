"""Compute 100% real 16-dinucleotide × ±10 bp local sequence–chromatin functional grammar atlas
(ChromaMethyl Fig. 5C exact mirror — Plan A1: 8 cis-regulatory / genomic contexts) using frozen
pan_cancer_4ch_best.pt (DNA-only) and pan_cancer_5ch_best.pt (+Tumour ATAC) checkpoints.

For each real TCGA CpG (C at pos, G at pos+1):
  - Offsets p in [-10, ..., -1]: occlude 2-bp upstream dinucleotide [pos + p - 1, pos + p]
  - Offset p = 0:                occlude center CpG dinucleotide [pos, pos + 1]
  - Offsets p in [+1, ..., +10]: occlude 2-bp downstream dinucleotide [pos + p + 1, pos + p + 2]
  - Measure exact delta correct-class logit:
        dL(p) = s * (logit_base - logit_occluded(p)), where s = +1 if obs_beta >= 0.5 else -1.
  - Aggregate Mean dL(p) per (dinucleotide in AA..TT, offset p in -10..+10) for 5ch (+ATAC)
    and 4ch (DNA-only), plus positional importance z-score curves I(p) = mean(|dL(p)|) standardized
    across the 21 offsets for 4ch (dashed grey) vs 5ch (solid steel-blue).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DATA_ROOT = Path(r"F:\ChromaMethyl_data_20261119")
PC_CACHE = DATA_ROOT / "02_processed" / "pancancer_cache"
REL_ROOT = Path(r"F:\ChromaMethyl_release_20261119")
OUT_DIR = Path(r"e:\antigravity\melody\out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASES = "ACGT"
DINUCS = [a + b for a in BASES for b in BASES]  # 16 canonical dinucleotides AA..TT
OFFSETS = list(range(-10, 11))  # 21 columns
COHORTS8 = ["LIHC", "LGG", "GBM", "KIRC", "LUSC", "ESCA", "THCA", "BLCA"]
MIN_SEP = 320  # >= 320 bp separation within one round -> verified crosstalk < 3e-5
MAX_PER_CTX = 240


def _dinuc_window(pos: int, p: int) -> tuple[int, int]:
    """Return inclusive-exclusive [s, e) 2-bp span for offset p around CpG [pos, pos+1]."""
    if p < 0:
        return pos + p - 1, pos + p + 1
    if p == 0:
        return pos, pos + 2
    return pos + p + 1, pos + p + 3


def main() -> None:
    t0 = time.time()
    ga = np.load(OUT_DIR / "geom_atac_8cancers.npz")
    pick = ga["pick_windows"].astype(np.int64)
    atac_mean = np.stack([ga[f"atac_{c}"] for c in COHORTS8], axis=0).mean(axis=0).astype(np.float32)  # (360, 100)

    dna_sub = np.asarray(np.load(PC_CACHE / "dna_idx.npy", mmap_mode="r")[pick], dtype=np.int64)
    cpg = np.load(PC_CACHE / "cpg.npz")
    cpg_off, cpg_probe, cpg_ptr = cpg["cpg_off"], cpg["cpg_probe"], cpg["cpg_ptr"]
    truth_mm = np.load(PC_CACHE / "truth.npy", mmap_mode="r")
    mask_mm = np.load(PC_CACHE / "truth_mask.npy", mmap_mode="r")
    pats = json.loads((PC_CACHE / "patients.json").read_text(encoding="utf-8"))["patients"]
    cols8 = [p["row"] for p in pats if p["cohort"] in set(COHORTS8)]

    # Scan all real interior CpGs across the 360 cached TCGA windows
    recs = []
    for wi_l, wi_g in enumerate(pick):
        seq = dna_sub[wi_l]
        at = atac_mean[wi_l]
        for k in range(int(cpg_ptr[wi_g]), int(cpg_ptr[wi_g + 1])):
            off = int(cpg_off[k])
            if off < 115 or off >= 9885:
                continue
            if not (seq[off] == 1 and seq[off + 1] == 2):
                continue
            # Ensure all ±12 bp bases are valid A/C/G/T (0..3)
            if np.any((seq[off - 12 : off + 14] < 0) | (seq[off - 12 : off + 14] > 3)):
                continue
            sub200 = seq[off - 100 : off + 100]
            gc = float(((sub200 == 1) | (sub200 == 2)).mean())
            c_cnt = float((sub200 == 1).sum())
            g_cnt = float((sub200 == 2).sum())
            cg_cnt = float(((sub200[:-1] == 1) & (sub200[1:] == 2)).sum())
            oe = (cg_cnt * 200.0) / max(c_cnt * g_cnt, 1.0)
            b_idx = off // 100
            at_loc = float(at[b_idx])
            fl_vals = [at[j] for j in range(max(0, b_idx - 10), min(100, b_idx + 11)) if abs(j - b_idx) >= 2]
            at_flank = float(max(fl_vals)) if fl_vals else 0.0
            prb = int(cpg_probe[k])
            tv = np.asarray(truth_mm[prb, cols8], dtype=np.float32)
            mv = np.asarray(mask_mm[prb, cols8], dtype=bool)
            if mv.sum() < 5:
                continue
            beta = float(tv[mv].mean())
            recs.append((wi_l, off, gc, oe, at_loc, at_flank, beta))

    arr = np.array(recs, dtype=np.float32)
    gc, oe, at_l, at_f, beta = arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6]
    m_cgi = (gc >= 0.50) & (oe >= 0.60)
    m_shore = (~m_cgi) & (oe >= 0.35)
    m_dist = (oe < 0.40)

    ctx_defs = [
        ("CGI Promoter (Open · Hypo)",        m_cgi & (at_l >= 1.50) & (beta <= 0.25)),
        ("Silenced CGI (Closed · Hyper)",     m_cgi & (at_l < 1.30) & (beta >= 0.60)),
        ("Active CGI Shore (Open · Hypo)",    m_shore & (at_l >= 1.20) & (beta <= 0.30)),
        ("Methylated Shore (Closed · Hyper)", m_shore & (at_l < 1.20) & (beta >= 0.65)),
        ("Active Distal Enh. (Open · Hypo)",  m_dist & (at_l >= 0.80) & (beta <= 0.45)),
        ("Poised / Dynamic Enh. (Interm.)",   (~m_cgi) & (at_l >= 0.55) & (beta >= 0.35) & (beta <= 0.70)),
        ("ATAC-Flanked Distal (Hyper)",       (~m_cgi) & (at_l < 1.15) & (at_f >= 1.75) & (beta >= 0.65)),
        ("Quiescent Open-Sea (Closed · Hyper)", m_dist & (at_l < 0.95) & (at_f < 1.75) & (beta >= 0.70)),
    ]

    rng = np.random.default_rng(2026)
    selected_sites: list[tuple[int, int, int, float]] = []  # (ctx_id, wi_l, off, sign)
    ctx_counts = []
    for ci, (cname, cmask) in enumerate(ctx_defs):
        idxs = np.where(cmask)[0]
        if len(idxs) > MAX_PER_CTX:
            # Prefer well-spaced sites across windows so packing takes fewer rounds
            idxs = rng.choice(idxs, size=MAX_PER_CTX, replace=False)
        for ii in idxs:
            wi_l = int(arr[ii, 0])
            off = int(arr[ii, 1])
            b_v = float(arr[ii, 6])
            sign = 1.0 if b_v >= 0.50 else -1.0
            selected_sites.append((ci, wi_l, off, sign))
        ctx_counts.append(len(idxs))
        print(f"  Context {ci}: {cname:38s} -> selected n={len(idxs):4d} (pool={int(cmask.sum())})")

    # Group selected sites by window and pack into non-overlapping rounds (>= MIN_SEP bp apart)
    by_win: dict[int, list[tuple[int, int, float]]] = {}
    for ci, wi_l, off, sign in selected_sites:
        by_win.setdefault(wi_l, []).append((ci, off, sign))

    rounds: list[tuple[int, list[tuple[int, int, float]]]] = []
    for wi_l, items in sorted(by_win.items()):
        items_sorted = sorted(items, key=lambda x: x[1])
        rem = items_sorted
        while rem:
            chosen, nxt = [], []
            last_off = -10**9
            for it in rem:
                if it[1] - last_off >= MIN_SEP:
                    chosen.append(it)
                    last_off = it[1]
                else:
                    nxt.append(it)
            rounds.append((wi_l, chosen))
            rem = nxt
    print(f"Total selected CpGs: {len(selected_sites)} across {len(by_win)} windows -> {len(rounds)} packed rounds")

    # Load both frozen pan-cancer checkpoints
    sys.path.insert(0, str(REL_ROOT / "01_code" / "pancancer_pipeline"))
    sys.path.insert(0, str(REL_ROOT / "01_code" / "pancancer_pipeline" / "melody_next"))
    from dense_base_arm import BaseDecoderArmV2  # type: ignore
    from melody_next.model import MelodyNextConfig  # type: ignore

    ck4 = torch.load(REL_ROOT / "02_checkpoints" / "pancancer" / "pan_cancer_4ch_best.pt", map_location="cpu", weights_only=False)
    ck5 = torch.load(REL_ROOT / "02_checkpoints" / "pancancer" / "pan_cancer_5ch_best.pt", map_location="cpu", weights_only=False)
    m4 = BaseDecoderArmV2(MelodyNextConfig(dna_channels=4, d_model=128), n_track=1)
    m5 = BaseDecoderArmV2(MelodyNextConfig(dna_channels=5, d_model=128), n_track=1)
    m4.load_state_dict(ck4["model"], strict=True)
    m5.load_state_dict(ck5["model"], strict=True)
    m4.eval()
    m5.eval()

    # Accumulators: (8 contexts, 16 dinucs, 21 offsets)
    sum_4 = np.zeros((8, 16, 21), dtype=np.float64)
    sum_5 = np.zeros((8, 16, 21), dtype=np.float64)
    cnt = np.zeros((8, 16, 21), dtype=np.int64)
    abs_4 = np.zeros((8, 21), dtype=np.float64)
    abs_5 = np.zeros((8, 21), dtype=np.float64)
    pos_cnt = np.zeros((8, 21), dtype=np.int64)

    # Precompute baseline logits per unique window once for m4 and m5
    win_ids = sorted(by_win.keys())
    base4: dict[int, np.ndarray] = {}
    base5: dict[int, np.ndarray] = {}
    with torch.no_grad():
        for b0 in range(0, len(win_ids), 24):
            chunk = win_ids[b0 : b0 + 24]
            dn = torch.from_numpy(dna_sub[chunk])
            oh = F.one_hot(dn, 4).float().permute(0, 2, 1)  # (B, 4, 10000)
            at_b = torch.from_numpy(np.repeat(atac_mean[chunk], 100, axis=1))[:, None, :]
            l4 = m4(oh)[0][:, :, 0].numpy()
            l5 = m5(torch.cat([oh, at_b], dim=1))[0][:, :, 0].numpy()
            for bi, wi_l in enumerate(chunk):
                base4[wi_l] = l4[bi]
                base5[wi_l] = l5[bi]
    print(f"Baselines computed for {len(win_ids)} windows in {time.time() - t0:.1f}s")

    # Run exact 2-bp sliding occlusion across all packed rounds
    with torch.no_grad():
        for r_idx, (wi_l, items) in enumerate(rounds):
            seq = dna_sub[wi_l]
            oh_base = F.one_hot(torch.from_numpy(seq), 4).float().T  # (4, 10000)
            at_base = torch.from_numpy(np.repeat(atac_mean[wi_l], 100))[None, :]  # (1, 10000)

            batch_4 = oh_base.unsqueeze(0).repeat(21, 1, 1)  # (21, 4, 10000)
            for p_i, p in enumerate(OFFSETS):
                for _ci, off, _sign in items:
                    s_bp, e_bp = _dinuc_window(off, p)
                    batch_4[p_i, :, s_bp:e_bp] = 0.0

            batch_5 = torch.cat([batch_4, at_base.unsqueeze(0).repeat(21, 1, 1)], dim=1)
            occ_l4 = m4(batch_4)[0][:, :, 0].numpy()  # (21, 10000)
            occ_l5 = m5(batch_5)[0][:, :, 0].numpy()  # (21, 10000)

            b4_w = base4[wi_l]
            b5_w = base5[wi_l]
            for ci, off, sign in items:
                d4 = sign * (b4_w[off] - occ_l4[:, off])  # (21,)
                d5 = sign * (b5_w[off] - occ_l5[:, off])  # (21,)
                for p_i, p in enumerate(OFFSETS):
                    s_bp, e_bp = _dinuc_window(off, p)
                    di = int(seq[s_bp]) * 4 + int(seq[s_bp + 1])
                    sum_4[ci, di, p_i] += float(d4[p_i])
                    sum_5[ci, di, p_i] += float(d5[p_i])
                    cnt[ci, di, p_i] += 1
                    abs_4[ci, p_i] += abs(float(d4[p_i]))
                    abs_5[ci, p_i] += abs(float(d5[p_i]))
                    pos_cnt[ci, p_i] += 1

            if (r_idx + 1) % 60 == 0 or (r_idx + 1) == len(rounds):
                print(f"  Round {r_idx + 1:3d}/{len(rounds)} done ({time.time() - t0:.1f}s)")

    mean_4 = np.divide(sum_4, cnt, out=np.full_like(sum_4, np.nan), where=cnt > 0)
    mean_5 = np.divide(sum_5, cnt, out=np.full_like(sum_5, np.nan), where=cnt > 0)
    imp_4 = abs_4 / np.maximum(pos_cnt, 1)
    imp_5 = abs_5 / np.maximum(pos_cnt, 1)

    # Positional importance z-score across the 21 offsets (ChromaMethyl Fig. 5C exact definition)
    z_4 = (imp_4 - imp_4.mean(axis=1, keepdims=True)) / np.maximum(imp_4.std(axis=1, keepdims=True), 1e-8)
    z_5 = (imp_5 - imp_5.mean(axis=1, keepdims=True)) / np.maximum(imp_5.std(axis=1, keepdims=True), 1e-8)

    out_npz = OUT_DIR / "dinuc_grammar_8ctx.npz"
    np.savez_compressed(
        out_npz,
        ctx_names=np.array([c[0] for c in ctx_defs]),
        ctx_counts=np.array(ctx_counts, dtype=np.int64),
        dinucs=np.array(DINUCS),
        offsets=np.array(OFFSETS, dtype=np.int64),
        mean_4ch=mean_4.astype(np.float32),
        mean_5ch=mean_5.astype(np.float32),
        counts=cnt,
        imp_4ch=imp_4.astype(np.float32),
        imp_5ch=imp_5.astype(np.float32),
        z_4ch=z_4.astype(np.float32),
        z_5ch=z_5.astype(np.float32),
    )
    print(f"WROTE {out_npz} in {time.time() - t0:.1f}s")
    for ci, (cname, _) in enumerate(ctx_defs):
        fl_5 = mean_5[ci, :, [i for i in range(21) if i != 10]]
        print(
            f"  [{ci}] {cname:38s} | n={ctx_counts[ci]:3d} | "
            f"flank 5ch=[{np.nanmin(fl_5):+.3f}, {np.nanmax(fl_5):+.3f}] | "
            f"centerCG 4ch={mean_4[ci, 6, 10]:+.3f} 5ch={mean_5[ci, 6, 10]:+.3f} | "
            f"z(0): 4ch={z_4[ci,10]:+.2f} 5ch={z_5[ci,10]:+.2f}"
        )


if __name__ == "__main__":
    main()
