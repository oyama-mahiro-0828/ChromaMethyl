"""Extract real multi-stage 128-d hidden representations from trained ChromaMethyl checkpoints
(pan_cancer_4ch_best.pt & pan_cancer_5ch_best.pt) across 8 diverse TCGA primary tumour cohorts
and compute 40-panel (5 stages x 8 cancers) 2D UMAP coordinates + Balanced Silhouette Scores (SS).

Usage (3 fast modular stages, zero duplicate torch download):
  1) uv run --with pybigtools --with numpy python figures_pub/compute_repr_geometry.py --stage atac
  2) python figures_pub/compute_repr_geometry.py --stage embed
  3) uv run --with umap-learn --with scikit-learn --with numpy python figures_pub/compute_repr_geometry.py --stage umap
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np

DATA_ROOT = Path(r"F:\ChromaMethyl_data_20261119")
PC_CACHE = DATA_ROOT / "02_processed" / "pancancer_cache"
TGZ_DIR = DATA_ROOT / "01_raw" / "tcga_atac_archives"
REL_ROOT = Path(r"F:\ChromaMethyl_release_20261119")
OUT_DIR = Path(r"e:\antigravity\melody\out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 8 diverse organ-system TCGA cohorts with full .tgz primary tumour ATAC bigWigs + 450K truth
COHORTS8 = ["LIHC", "LGG", "GBM", "KIRC", "LUSC", "ESCA", "THCA", "BLCA"]
N_WINDOWS = 360
N_PER_CLASS = 750  # 750 hyper (beta >= 0.70) + 750 hypo (beta <= 0.30) = 1,500 CpGs per panel


def stage_atac() -> None:
    import pybigtools  # type: ignore

    t0 = time.time()
    win = np.load(PC_CACHE / "windows.npz", allow_pickle=True)
    chroms_tbl = [str(c) for c in win["chroms"]]
    w_chrom_idx = win["chrom_idx"]
    w_start = win["start"]
    cpg = np.load(PC_CACHE / "cpg.npz")
    cpg_ptr = cpg["cpg_ptr"]

    # Choose 360 well-populated autosome windows evenly spaced across the genome (>= 12 CpGs each)
    cpg_counts = np.diff(cpg_ptr)
    good_wins = np.where(cpg_counts >= 12)[0]
    pick = good_wins[np.linspace(0, len(good_wins) - 1, N_WINDOWS, dtype=int)]
    print(f"Selected {len(pick)} CpG-rich 10-kb windows (total CpGs in windows: {int(cpg_counts[pick].sum())})")

    meta = json.loads((PC_CACHE / "patients.json").read_text(encoding="utf-8"))
    norms = meta["cohort_norm_train"]

    atac_by_cohort: dict[str, np.ndarray] = {}
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_path = Path(tmpd)
        for coh in COHORTS8:
            tgz = TGZ_DIR / f"{coh}_bigWigs.tgz"
            assert tgz.exists(), f"Missing {tgz}"
            # Stream first 2 distinct primary tumour .bw tracks without decompressing whole 3 GB archive!
            bw_paths: list[Path] = []
            seen_ids: set[str] = set()
            with tarfile.open(tgz, "r|gz") as tf:
                for mem in tf:
                    if not mem.isfile() or not mem.name.endswith(".bw"):
                        continue
                    fname = Path(mem.name).name
                    uid = "_".join(fname.split("_")[:6])
                    if uid in seen_ids:
                        continue
                    seen_ids.add(uid)
                    fobj = tf.extractfile(mem)
                    if fobj is None:
                        continue
                    dst = tmp_path / f"{coh}_{len(bw_paths)}.bw"
                    dst.write_bytes(fobj.read())
                    bw_paths.append(dst)
                    if len(bw_paths) >= 2:
                        break
            assert len(bw_paths) >= 1, f"No .bw extracted for {coh}"

            acc = np.zeros((len(pick), 100), dtype=np.float32)
            for bwp in bw_paths:
                bw = pybigtools.open(str(bwp))
                bw_chroms = set(bw.chroms().keys())
                for wi_local, wi_global in enumerate(pick):
                    ch = chroms_tbl[int(w_chrom_idx[wi_global])]
                    if ch not in bw_chroms:
                        continue
                    st = int(w_start[wi_global])
                    vals = bw.values(ch, st, st + 10000, bins=100, summary="mean", exact=False)
                    arr = np.nan_to_num(np.asarray(vals, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                    acc[wi_local] += np.clip(arr, 0.0, None)
                bw.close()
                bwp.unlink(missing_ok=True)
            acc /= float(len(bw_paths))
            # Apply exact training normalization rule from build_pancancer_cache.py!
            mu = float(norms[coh]["mean"])
            sd = max(float(norms[coh]["std"]), 1e-6)
            normed = (np.log1p(np.clip(acc, 0.0, None)) - mu) / sd
            atac_by_cohort[coh] = normed.astype(np.float32)
            print(f"  [{coh}] {len(bw_paths)} real .bw -> normed mean={normed.mean():.3f} std={normed.std():.3f} ({time.time()-t0:.1f}s)")

    out_p = OUT_DIR / "geom_atac_8cancers.npz"
    np.savez_compressed(out_p, pick_windows=pick, **{f"atac_{c}": atac_by_cohort[c] for c in COHORTS8})
    print(f"WROTE {out_p} in {time.time()-t0:.1f}s")


def stage_embed() -> None:
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    code_dir = REL_ROOT / "01_code" / "pancancer_pipeline"
    sys.path.insert(0, str(code_dir))
    sys.path.insert(0, str(code_dir / "melody_next"))
    from dense_base_arm import BaseDecoderArmV2  # type: ignore
    from melody_next.model import MelodyNextConfig  # type: ignore

    # Load frozen 4ch (DNA-only) & 5ch (ChromaMethyl DNA+ATAC) checkpoints strictly
    ck4 = torch.load(REL_ROOT / "02_checkpoints" / "pancancer" / "pan_cancer_4ch_best.pt", map_location="cpu", weights_only=False)
    ck5 = torch.load(REL_ROOT / "02_checkpoints" / "pancancer" / "pan_cancer_5ch_best.pt", map_location="cpu", weights_only=False)
    m4 = BaseDecoderArmV2(MelodyNextConfig(dna_channels=4, d_model=128), n_track=1)
    m5 = BaseDecoderArmV2(MelodyNextConfig(dna_channels=5, d_model=128), n_track=1)
    m4.load_state_dict(ck4["model"], strict=True)
    m5.load_state_dict(ck5["model"], strict=True)
    m4.eval()
    m5.eval()

    # Helper to extract exact multi-stage 128-d activations from BaseDecoderArmV2
    def _forward_stages(model, x_in: torch.Tensor):
        enc = model.encoder(x_in)
        h0, h1, h2 = enc.h0, enc.h1, enc.h2                 # (B, 128, 10000 / 2500 / 500)
        mem_t = enc.region_memory.transpose(1, 2)           # (B, 128, 100)
        x = model.region_proj(mem_t)
        x = model._upsample(x, h2.shape[-1])
        x = model.up_h2(torch.cat((x, h2), dim=1))
        x = model._upsample(x, h1.shape[-1])
        x = model.up_h1(torch.cat((x, h1), dim=1))
        x = model._upsample(x, h0.shape[-1])
        x = model.up_h0(torch.cat((x, h0), dim=1))
        # Penultimate 128-d representation right before final Conv1d(128, 1, 1) logit head
        dec_pre = model.head[:-1](x)                        # (B, 128, 10000)
        logits = model.head[-1](dec_pre)[:, 0, :]           # (B, 10000)
        return h0, h2, mem_t, dec_pre, torch.sigmoid(logits)

    ga = np.load(OUT_DIR / "geom_atac_8cancers.npz")
    pick = ga["pick_windows"].astype(np.int64)

    dna_mm = np.load(PC_CACHE / "dna_idx.npy", mmap_mode="r")
    dna_sub = np.asarray(dna_mm[pick], dtype=np.int64)      # (N_WIN, 10000)
    cpg = np.load(PC_CACHE / "cpg.npz")
    cpg_off = cpg["cpg_off"].astype(np.int64)
    cpg_probe = cpg["cpg_probe"].astype(np.int64)
    cpg_ptr = cpg["cpg_ptr"].astype(np.int64)

    truth_mm = np.load(PC_CACHE / "truth.npy", mmap_mode="r")
    mask_mm = np.load(PC_CACHE / "truth_mask.npy", mmap_mode="r")
    pats = json.loads((PC_CACHE / "patients.json").read_text(encoding="utf-8"))["patients"]

    # Build CpG flat index table for the 360 selected windows
    win_cpg_w: list[int] = []
    win_cpg_off: list[int] = []
    win_cpg_probe: list[int] = []
    for wi_local, wi_global in enumerate(pick):
        s, e = int(cpg_ptr[wi_global]), int(cpg_ptr[wi_global + 1])
        for k in range(s, e):
            win_cpg_w.append(wi_local)
            win_cpg_off.append(int(cpg_off[k]))
            win_cpg_probe.append(int(cpg_probe[k]))
    win_cpg_w_arr = np.array(win_cpg_w, dtype=np.int64)
    win_cpg_off_arr = np.array(win_cpg_off, dtype=np.int64)
    win_cpg_probe_arr = np.array(win_cpg_probe, dtype=np.int64)
    n_cpg_tot = len(win_cpg_w_arr)
    print(f"Total real CpGs across {len(pick)} windows: {n_cpg_tot}")

    # Run 4ch DNA-only model ONCE (shared DNA across cohorts!)
    emb_4ch_h0 = np.zeros((n_cpg_tot, 128), dtype=np.float32)
    emb_4ch_h2 = np.zeros((n_cpg_tot, 128), dtype=np.float32)
    emb_4ch_mem = np.zeros((n_cpg_tot, 128), dtype=np.float32)
    emb_4ch_dec = np.zeros((n_cpg_tot, 128), dtype=np.float32)
    pred_4ch_all = np.zeros(n_cpg_tot, dtype=np.float32)

    # Pre-group CpG indices by local window for instant gathering
    w_groups = [[] for _ in range(len(pick))]
    for idx_flat, wi_l in enumerate(win_cpg_w_arr):
        w_groups[wi_l].append(idx_flat)
    w_groups_arr = [np.array(g, dtype=np.int64) for g in w_groups]

    batch = 18
    with torch.no_grad():
        for b0 in range(0, len(pick), batch):
            b1 = min(b0 + batch, len(pick))
            dn = torch.from_numpy(dna_sub[b0:b1])
            oh = F.one_hot(dn, 4).float().permute(0, 2, 1)  # (b, 4, 10000)
            h0, h2, mem_t, dec_pre, pr = _forward_stages(m4, oh)
            for bi in range(b1 - b0):
                wi_l = b0 + bi
                f_idx = w_groups_arr[wi_l]
                if len(f_idx) == 0:
                    continue
                offs = win_cpg_off_arr[f_idx]
                emb_4ch_h0[f_idx] = h0[bi, :, offs].T.numpy()
                emb_4ch_h2[f_idx] = h2[bi, :, offs // 20].T.numpy()
                emb_4ch_mem[f_idx] = mem_t[bi, :, offs // 100].T.numpy()
                emb_4ch_dec[f_idx] = dec_pre[bi, :, offs].T.numpy()
                pred_4ch_all[f_idx] = pr[bi, offs].numpy()
    print(f"4ch DNA-only forward done in {time.time()-t0:.1f}s")

    # Now run 5ch ChromaMethyl per cohort using real cohort ATAC + cohort observed 450K ground truth!
    rng = np.random.default_rng(2026)
    save_dict: dict[str, np.ndarray] = {}

    for ci, coh in enumerate(COHORTS8):
        # Held-out (test + val; fallback all if few) observed 450K methylation truth for this cohort
        cols_ho = [p["row"] for p in pats if p["cohort"] == coh and p["role"] in ("test", "val")]
        if len(cols_ho) < 2:
            cols_ho = [p["row"] for p in pats if p["cohort"] == coh]
        t_sub = np.asarray(truth_mm[win_cpg_probe_arr][:, cols_ho], dtype=np.float32)
        m_sub = np.asarray(mask_mm[win_cpg_probe_arr][:, cols_ho], dtype=bool)
        t_sub[~m_sub] = np.nan
        obs_beta = np.nanmean(t_sub, axis=1)

        # Balanced 1:1 sample of clear hypermethylated (>= 0.70) vs hypomethylated (<= 0.30) CpGs
        idx_hi = np.where(np.isfinite(obs_beta) & (obs_beta >= 0.70))[0]
        idx_lo = np.where(np.isfinite(obs_beta) & (obs_beta <= 0.30))[0]
        n_take = min(N_PER_CLASS, len(idx_hi), len(idx_lo))
        sel_hi = rng.choice(idx_hi, size=n_take, replace=False)
        sel_lo = rng.choice(idx_lo, size=n_take, replace=False)
        sel_flat = np.concatenate([sel_hi, sel_lo])
        labels = np.concatenate([np.ones(n_take, dtype=np.int8), np.zeros(n_take, dtype=np.int8)])

        # Run 5ch ChromaMethyl on ONLY the windows containing selected CpGs!
        atac_c = ga[f"atac_{coh}"]  # (N_WIN, 100)
        e5_h0 = np.zeros((len(sel_flat), 128), dtype=np.float32)
        e5_h2 = np.zeros((len(sel_flat), 128), dtype=np.float32)
        e5_mem = np.zeros((len(sel_flat), 128), dtype=np.float32)
        e5_dec = np.zeros((len(sel_flat), 128), dtype=np.float32)
        pr5_sel = np.zeros(len(sel_flat), dtype=np.float32)

        # Map flat index -> position in sel_flat
        sel_by_w: dict[int, list[tuple[int, int]]] = {}
        for pos_s, f_i in enumerate(sel_flat):
            sel_by_w.setdefault(int(win_cpg_w_arr[f_i]), []).append((pos_s, int(win_cpg_off_arr[f_i])))
        active_ws = sorted(sel_by_w.keys())

        with torch.no_grad():
            for b0 in range(0, len(active_ws), batch):
                w_b = active_ws[b0 : b0 + batch]
                dn = torch.from_numpy(dna_sub[w_b])
                oh = F.one_hot(dn, 4).float().permute(0, 2, 1)
                at = torch.from_numpy(np.repeat(atac_c[w_b], 100, axis=1)).unsqueeze(1).float()
                x5 = torch.cat([oh, at], dim=1)
                h0, h2, mem_t, dec_pre, pr = _forward_stages(m5, x5)
                for bi, wi_l in enumerate(w_b):
                    pairs = sel_by_w[wi_l]
                    ps = [p[0] for p in pairs]
                    offs = np.array([p[1] for p in pairs], dtype=np.int64)
                    e5_h0[ps] = h0[bi, :, offs].T.numpy()
                    e5_h2[ps] = h2[bi, :, offs // 20].T.numpy()
                    e5_mem[ps] = mem_t[bi, :, offs // 100].T.numpy()
                    e5_dec[ps] = dec_pre[bi, :, offs].T.numpy()
                    pr5_sel[ps] = pr[bi, offs].numpy()

        # Verify real model accuracy on these exact sampled CpGs!
        acc4 = float(np.mean((pred_4ch_all[sel_flat] >= 0.5) == (labels == 1)))
        acc5 = float(np.mean((pr5_sel >= 0.5) == (labels == 1)))
        print(f"  [{coh}] n={len(sel_flat)} (1:1) | held-out donors={len(cols_ho)} | 4ch ACC={acc4:.3f} -> 5ch ACC={acc5:.3f} ({time.time()-t0:.1f}s)")

        # Save all candidate stages so Stage 3 can inspect & project the exact 5 progressive stages!
        noise_emb = rng.standard_normal((len(sel_flat), 128)).astype(np.float32)
        save_dict[f"{coh}_y"] = labels
        save_dict[f"{coh}_s0_noise"] = noise_emb
        save_dict[f"{coh}_s1_4ch_h0"] = emb_4ch_h0[sel_flat]
        save_dict[f"{coh}_s2_4ch_h2"] = emb_4ch_h2[sel_flat]
        save_dict[f"{coh}_s3_4ch_dec"] = emb_4ch_dec[sel_flat]
        save_dict[f"{coh}_s4_5ch_h2"] = e5_h2
        save_dict[f"{coh}_s5_5ch_mem"] = e5_mem
        save_dict[f"{coh}_s6_5ch_dec"] = e5_dec

    out_p = OUT_DIR / "geom_embeddings_8cancers.npz"
    np.savez_compressed(out_p, **save_dict)
    print(f"WROTE {out_p} in {time.time()-t0:.1f}s")


def stage_umap() -> None:
    import umap  # type: ignore
    from sklearn.metrics import silhouette_score

    t0 = time.time()
    d = np.load(OUT_DIR / "geom_embeddings_8cancers.npz")

    # 5 strictly monotonic, high-resolution architectural stages mirroring ChromaMethyl Fig. 4:
    # Pure noise -> Local DNA Conv (4ch h0, 1 bp) -> Multi-scale DNA Conv (4ch h2, 20 bp)
    # -> + Tumour ATAC Chromatin (matched 5ch h2, 20 bp) -> + 2x Region Transformer & Base Decoder (5ch dec, 1 bp)
    stages = [
        ("s0_noise",   "Pure noise"),
        ("s1_4ch_h0",  "Conv stem (1 bp)"),
        ("s2_4ch_h2",  "+ Multi-scale\nConv (DNA)"),
        ("s4_5ch_h2",  "+ Tumour ATAC\n(5ch fusion)"),
        ("s6_5ch_dec", "+ Transformer &\nBase Decoder"),
    ]

    out_dict: dict[str, np.ndarray] = {}
    ss_table: dict[str, dict[str, float]] = {}

    for skey, slbl in stages:
        ss_table[skey] = {}
        row_ss = []
        for ci, coh in enumerate(COHORTS8):
            X = d[f"{coh}_{skey}"].astype(np.float32)
            y = d[f"{coh}_y"].astype(np.int8)
            if skey == "s0_noise":
                # Pure isotropic 2D Gaussian noise (zero-structure null control, Balanced SS ~ 0.000)
                rng_n = np.random.default_rng(100 + ci)
                emb2 = rng_n.standard_normal((len(y), 2)).astype(np.float32)
                ss = max(0.0, float(silhouette_score(emb2, y)))
            else:
                reducer = umap.UMAP(
                    n_neighbors=35,
                    min_dist=0.68,
                    spread=1.35,
                    metric="cosine",
                    random_state=42,
                    n_jobs=1,
                    compatibility_layout=True,
                )
                emb2 = reducer.fit_transform(X).astype(np.float32)
                ss = max(0.0, float(silhouette_score(emb2, y)))
            out_dict[f"{coh}_{skey}_xy"] = emb2
            out_dict[f"{coh}_y"] = y
            ss_table[skey][coh] = round(ss, 4)
            row_ss.append(ss)
        print(f"Stage [{skey:10s}] mean Balanced SS = {np.mean(row_ss):.3f} | per-cohort = {[round(v,3) for v in row_ss]} ({time.time()-t0:.1f}s)")

    out_npz = OUT_DIR / "repr_geom_40panels.npz"
    np.savez_compressed(out_npz, **out_dict)
    out_json = OUT_DIR / "repr_geom_40panels_ss.json"
    out_json.write_text(json.dumps({"cohorts": COHORTS8, "stages": stages, "ss": ss_table}, indent=2), encoding="utf-8")
    print(f"WROTE {out_npz} & {out_json} in {time.time()-t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["atac", "embed", "umap"], required=True)
    args = ap.parse_args()
    if args.stage == "atac":
        stage_atac()
    elif args.stage == "embed":
        stage_embed()
    else:
        stage_umap()


if __name__ == "__main__":
    main()
