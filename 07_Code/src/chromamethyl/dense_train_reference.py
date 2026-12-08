"""Train the E-dense arm with the paper's dense (base-resolution) supervision.

Data: 39 BigWig tracks read at base resolution for each 10-kb window (NaN -> 0,
valid = truth >= 0), 20 training chromosomes, batch 32.
Loss: masked Huber (delta 0.15) over all valid base positions
      + 1.0 * regional-mean MSE (100 bp bins) + 0.1 * CpG-count MSE.
Validation: author SAMPLE_VALID chr10 windows scored with the author TrackMetrics
(C and G ends, 300k reservoir Spearman, 20,480-bin AUC).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
import traceback
from pathlib import Path

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch
import pyBigWig
import torch.nn.functional as F

PROJECT = Path("/root/rivermind-data/melody")
HERE = PROJECT / "experiments/paper_alignment_20261023"
MS = PROJECT / "sources/Melody_manuscript_1620e540"
OFFICIAL = PROJECT / "official_melody"
sys.path[:0] = [str(HERE), str(PROJECT / "code/Melody_repro"),
                str(PROJECT / "experiments/eref_pool_chr89_paperstyle_20261022"),
                str(MS), str(PROJECT / "development/melody_next/code/melody_next"),
                str(OFFICIAL)]

from paper_batch_loader import PaperAlignedBatcher  # noqa: E402
from scope import cpg_c_positions  # noqa: E402
from figure2_benchmark import TrackMetrics  # noqa: E402
from core import atomic_json  # noqa: E402
from dense_arm import DenseArm  # noqa: E402
from dense_objectives import aux_count_loss, nan_fraction, targets_from_raw  # noqa: E402
from determinism import DeterminismIndex, restrict_window  # noqa: E402
from variance import VarianceIndex, variable_window, variance_window  # noqa: E402
from hypo_select import HypoSelector, selection_window  # noqa: E402
from rc_transform import rc_window  # noqa: E402

WINDOW = 10000
BATCH = 32
SEED = 5
TRAIN = {f"chr{i}" for i in range(1, 8)} | {f"chr{i}" for i in range(11, 23)} | {"chrX"}
FORBIDDEN = {"chr8", "chr9", "chr10", "chrY"}
ASSETS = PROJECT / "development/melody_next/configs/project_assets_20261022.json"
ORDERED39 = PROJECT / "development/melody_next/configs/mt39_strong_baselines_v1/ordered39.json"
INDEX_MANIFEST = Path("/root/rivermind-data/melody/index/paper_cpg_index_v2_full/manifest.json")
SAMPLE = PROJECT / "data/sample.csv"
FAI = Path("/mnt/d/Melody_integrated/Melody/data/fasta/Homo_sapiens.GRCh38.dna.primary_assembly.fa.fai")
CONS_BW = None
ATAC_ARR = None
ATAC_META = None
ATAC_MODE = "normal"
RNA_EMBED = None
WINDOW_PROVIDER = None
ATAC_TRACK_PERM = None
HISTONE_TRACK_PERM = None
HISTONE_ARR = None
HISTONE_META = None
HISTONE2_ARR = None
HISTONE2_META = None
HISTONE3_ARR = None
HISTONE3_META = None
TRACKS = [Path(r["path"]).name.replace(".hg38.bigwig", "")
          for r in json.loads(ORDERED39.read_text(encoding="utf-8-sig"))]


class BudgetStop(Exception):
    pass


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_seq(genome, chrom, start, end):
    seq = np.asarray(genome.get_encoding_from_coords(chrom, start, end), dtype=np.float32)
    if seq.shape[0] == 0:
        return np.full((WINDOW, 4), 0.25, dtype=np.float32)
    if seq.shape[0] < WINDOW:
        seq = np.pad(seq, ((0, WINDOW - seq.shape[0]), (0, 0)), constant_values=0.25)
    return seq


def read_raw_sample(batcher, chrom, start, end):
    """Read one window without deciding how missing values are handled."""
    seq = get_seq(batcher.genome, chrom, start, end)
    raw = np.asarray(
        batcher.features.get_feature_data(chrom, start, end, nan_as_zero=False),
        dtype=np.float32,
    )
    cpos = np.asarray(cpg_c_positions(seq), dtype=np.int64)
    cpg = np.zeros(WINDOW, dtype=bool)
    if cpos.size:
        cpg[cpos] = True
        cpg[np.minimum(cpos + 1, WINDOW - 1)] = True
    return seq, raw, cpos, cpg


class ThreadedLoader:
    """Load windows on a thread pool while the main thread stays on the GPU.

    Every worker thread owns an independent PaperAlignedBatcher (pyBigWig and
    pyfaidx handles are not shared), while window *sampling* stays in the main
    thread so the coordinate stream remains bit-identical to the serial path.
    """

    def __init__(self, workers: int, missing_policy: str, seed: int = SEED):
        self.missing_policy = missing_policy
        self.seed = seed
        self._local = threading.local()
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="winload")

    def _batcher(self):
        batcher = getattr(self._local, "batcher", None)
        if batcher is None:
            batcher = PaperAlignedBatcher(ASSETS, ORDERED39, mode="train", seed=self.seed)
            self._local.batcher = batcher
        return batcher

    def _load(self, window):
        return load_sample(self._batcher(), window.chrom, window.start, window.end,
                           self.missing_policy)

    def map(self, windows):
        return list(self._pool.map(self._load, windows))

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)


def load_sample(batcher, chrom, start, end, missing_policy="zero"):
    seq, raw, cpos, cpg = read_raw_sample(batcher, chrom, start, end)
    if CONS_BW is not None:
        vals = CONS_BW.values(chrom, int(start), int(end))
        arr = np.asarray(vals, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        arr = np.clip(arr, -10.0, 10.0) / 10.0
        seq = np.concatenate([seq, arr[:, None]], axis=1)
    if ATAC_ARR is not None:
        n = max(1, (int(end) - int(start) + 99) // 100)
        if chrom not in ATAC_META["offsets"]:
            feat = np.zeros((ATAC_ARR.shape[0], n), dtype=np.float32)
        else:
            off = ATAC_META["offsets"][chrom] + int(start) // 100
            feat = np.asarray(ATAC_ARR[:, off:off + n], dtype=np.float32)   # (39,n)
        feat = np.repeat(feat, 100, axis=1)[:, : int(end) - int(start)]
        if ATAC_MODE == "zero":
            feat = np.zeros_like(feat)
        elif ATAC_MODE == "track_shuffle" and ATAC_TRACK_PERM is not None:
            feat = feat[ATAC_TRACK_PERM]
        elif ATAC_MODE == "bin_shuffle" and feat.shape[1] > 1:
            feat = feat[:, np.random.default_rng(1234 + int(start)).permutation(feat.shape[1])]
        seq = np.concatenate([seq, feat.T], axis=1)
    if HISTONE_ARR is not None:
        n = max(1, (int(end) - int(start) + 99) // 100)
        if chrom not in HISTONE_META["offsets"]:
            feat = np.zeros((HISTONE_ARR.shape[0], n), dtype=np.float32)
        else:
            off = HISTONE_META["offsets"][chrom] + int(start) // 100
            feat = np.asarray(HISTONE_ARR[:, off:off + n], dtype=np.float32)
        feat = np.repeat(feat, 100, axis=1)[:, : int(end) - int(start)]
        if HISTONE_TRACK_PERM is not None:
            feat = feat[HISTONE_TRACK_PERM]
        seq = np.concatenate([seq, feat.T], axis=1)
    if HISTONE2_ARR is not None:
        n = max(1, (int(end) - int(start) + 99) // 100)
        if chrom not in HISTONE2_META["offsets"]:
            feat2 = np.zeros((HISTONE2_ARR.shape[0], n), dtype=np.float32)
        else:
            off = HISTONE2_META["offsets"][chrom] + int(start) // 100
            feat2 = np.asarray(HISTONE2_ARR[:, off:off + n], dtype=np.float32)
        feat2 = np.repeat(feat2, 100, axis=1)[:, : int(end) - int(start)]
        if HISTONE_TRACK_PERM is not None:
            feat2 = feat2[HISTONE_TRACK_PERM]
        seq = np.concatenate([seq, feat2.T], axis=1)
    if HISTONE3_ARR is not None:
        n = max(1, (int(end) - int(start) + 99) // 100)
        if chrom not in HISTONE3_META["offsets"]:
            feat3 = np.zeros((HISTONE3_ARR.shape[0], n), dtype=np.float32)
        else:
            off = HISTONE3_META["offsets"][chrom] + int(start) // 100
            feat3 = np.asarray(HISTONE3_ARR[:, off:off + n], dtype=np.float32)
        feat3 = np.repeat(feat3, 100, axis=1)[:, : int(end) - int(start)]
        if HISTONE_TRACK_PERM is not None:
            feat3 = feat3[HISTONE_TRACK_PERM]
        seq = np.concatenate([seq, feat3.T], axis=1)
    truth, valid = targets_from_raw(raw, missing_policy)
    return seq, truth, valid, cpos, cpg


def audit_nan(batcher, windows):
    """Aggregate missing-value fractions over a fixed list of windows.

    This is a read-only diagnostic; it does not touch the optimizer, the
    sampler or the model.  It is meant to answer whether ``valid`` is masking
    anything at all under the current BigWig coverage.
    """
    total = 0
    missing = 0
    cpg_total = 0
    cpg_missing = 0
    cpg_positions = 0
    per_track_missing = np.zeros(39, dtype=np.int64)
    per_track_total = 0
    for w in windows:
        _seq, raw, _cpos, cpg = read_raw_sample(
            batcher, w["chrom"], w["start"], w["end"]
        )
        stats = nan_fraction(raw, cpg)
        total += stats["total"]
        missing += stats["missing"]
        cpg_total += stats["cpg_total"]
        cpg_missing += stats["cpg_missing"]
        cpg_positions += int(cpg.sum())
        per_track_missing += (~np.isfinite(raw) | (raw < 0.0)).sum(axis=1)
        per_track_total += raw.shape[1]
    return {
        "windows": len(windows),
        "total_bases": int(total),
        "missing_bases": int(missing),
        "missing_fraction": float(missing / max(total, 1)),
        "cpg_positions": int(cpg_positions),
        "cpg_track_bases": int(cpg_total),
        "cpg_missing_bases": int(cpg_missing),
        "cpg_missing_fraction": float(cpg_missing / max(cpg_total, 1)),
        "per_track_missing_fraction": [
            float(v / max(per_track_total, 1)) for v in per_track_missing
        ],
    }


def region_targets(truth, valid, cpos):
    """100 bp bin means (39,100) and CpG counts per bin (100,)."""
    t = truth.reshape(39, 100, 100)
    v = valid.reshape(39, 100, 100)
    cnt = v.sum(axis=2)
    ssum = (t * v).sum(axis=2)
    mean = np.divide(ssum, np.maximum(cnt, 1), out=np.zeros_like(ssum), where=cnt > 0)
    cpg_count = np.bincount((cpos // 100).clip(0, 99), minlength=100).astype(np.float32)
    return mean, cnp_mask(cnt), cpg_count


def cnp_mask(cnt):
    return cnt > 0


def bce_masked(logits, target, valid, weight=None, mean_over_valid=False):
    """Binary cross entropy with soft targets, masked and weighted.

    mean_over_valid=True reproduces the paper's loss.mean(): divide by the number of
    valid elements instead of by the sum of weights.
    """
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    w = valid.to(loss.dtype) if weight is None else weight * valid.to(loss.dtype)
    denom = valid.sum() if mean_over_valid else w.sum()
    return (loss * w).sum() / denom.clamp_min(1.0)


def sanitize(obj):
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def _build_arm(arm, d_model=128, dilated=False):
    if arm == "e_dense":
        return DenseArm()
    if arm == "e_base":
        from dense_base_arm import BaseDecoderArm
        from melody_next.model import MelodyNextConfig
        cfg = MelodyNextConfig(d_model=d_model)
        return BaseDecoderArm(cfg, dilations=(1, 2, 4, 8) if dilated else None)
    if arm == "e_base_v2":
        from dense_base_arm import BaseDecoderArmV2
        from melody_next.model import MelodyNextConfig
        cfg = MelodyNextConfig(d_model=d_model)
        return BaseDecoderArmV2(cfg, dilations=(1, 2, 4, 8) if dilated else None)
    if arm == "e_base_v3":
        from dense_base_arm import BaseDecoderArmV3
        from melody_next.model import MelodyNextConfig
        cfg = MelodyNextConfig(d_model=d_model)
        return BaseDecoderArmV3(cfg, dilations=(1, 2, 4, 8) if dilated else None)
    if arm == "e_base_atac":
        from dense_base_arm import BaseDecoderArmV2
        from melody_next.model import MelodyNextConfig
        cfg = MelodyNextConfig(d_model=d_model, dna_channels=43)
        return BaseDecoderArmV2(cfg, dilations=(1, 2, 4, 8) if dilated else None)
    if arm == "e_base_rna":
        from dense_base_arm import BaseDecoderArmRNA
        from melody_next.model import MelodyNextConfig
        return BaseDecoderArmRNA(MelodyNextConfig(d_model=d_model), dilations=None,
                                 rna_embedding=RNA_EMBED)
    if arm == "e_base_gated":
        from dense_base_arm import BaseDecoderArmGated
        from melody_next.model import MelodyNextConfig
        return BaseDecoderArmGated(MelodyNextConfig(d_model=d_model),
                                   dilations=(1, 2, 4, 8) if dilated else None)
    if arm == "e_base_fusion":
        from dense_base_arm import BaseDecoderArmFusion
        from melody_next.model import MelodyNextConfig
        return BaseDecoderArmFusion(MelodyNextConfig(d_model=d_model),
                                    dilations=(1, 2, 4, 8) if dilated else None)
    if arm == "e_base_atac_histone3":
        from dense_base_arm import BaseDecoderArmV2
        from melody_next.model import MelodyNextConfig
        return BaseDecoderArmV2(MelodyNextConfig(d_model=d_model, dna_channels=160),
                                dilations=(1, 2, 4, 8) if dilated else None)
    if arm == "e_base_atac_histone2":
        from dense_base_arm import BaseDecoderArmV2
        from melody_next.model import MelodyNextConfig
        return BaseDecoderArmV2(MelodyNextConfig(d_model=d_model, dna_channels=121),
                                dilations=(1, 2, 4, 8) if dilated else None)
    if arm == "e_base_atac_histone":
        from dense_base_arm import BaseDecoderArmV2
        from melody_next.model import MelodyNextConfig
        cfg = MelodyNextConfig(d_model=d_model, dna_channels=82)
        return BaseDecoderArmV2(cfg, dilations=(1, 2, 4, 8) if dilated else None)
    if arm == "e_base_sparse":
        from dense_base_arm import BaseDecoderArmSparse
        from melody_next.model import MelodyNextConfig
        cfg = MelodyNextConfig(d_model=d_model)
        return BaseDecoderArmSparse(cfg, dilations=(1, 2, 4, 8) if dilated else None)
    if arm == "e_base_mm":
        from dense_base_arm import BaseDecoderArmV2
        from melody_next.model import MelodyNextConfig
        cfg = MelodyNextConfig(d_model=d_model, dna_channels=5)
        return BaseDecoderArmV2(cfg, dilations=(1, 2, 4, 8) if dilated else None)
    if arm == "e_base_v4":
        from dense_base_arm import BaseDecoderArmV4
        from melody_next.model import MelodyNextConfig
        cfg = MelodyNextConfig(d_model=d_model)
        return BaseDecoderArmV4(cfg, dilations=(1, 2, 4, 8) if dilated else None)
    if arm == "e_base_v2_gate":
        from dense_base_arm import BaseDecoderArmV2Gate
        from melody_next.model import MelodyNextConfig
        cfg = MelodyNextConfig(d_model=d_model)
        return BaseDecoderArmV2Gate(cfg, dilations=(1, 2, 4, 8) if dilated else None)
    if arm in {"e_base_v3_res", "e_base_v3_dil", "e_base_v3_lin"}:
        from dense_base_arm import BaseDecoderArm
        from melody_next.model import MelodyNextConfig
        cfg = MelodyNextConfig(d_model=d_model)
        variants = {
            "e_base_v3_res": dict(use_residual_shortcut=True, upsample_mode="nearest",
                                  encoder_dilations=(1, 1, 1, 1)),
            "e_base_v3_dil": dict(use_residual_shortcut=False, upsample_mode="nearest",
                                  encoder_dilations=(1, 2, 2, 4)),
            "e_base_v3_lin": dict(use_residual_shortcut=False, upsample_mode="linear",
                                  encoder_dilations=(1, 1, 1, 1)),
        }
        return BaseDecoderArm(cfg, use_norm=True, aux_count_channels=1, **variants[arm])
    if arm == "m_dense":
        from paper_arm import MelodyDenseArm
        return MelodyDenseArm(PROJECT / "code/Melody_repro")
    raise ValueError(f"unknown arm {arm}")


def _aux_count_channels(model) -> int | None:
    """Return the aux-count output width without assuming the arm."""
    head = getattr(model, "aux_count", None)
    if head is not None:
        return int(head.out_channels)
    inner = getattr(model, "model", None)
    head = getattr(inner, "final_100_cg_count", None)
    if head is not None:
        return int(head[-1].out_channels)
    return None


def huber(pred, target, valid, delta=0.15, weight=None, mean_over_valid=False):
    diff = pred - target
    absd = diff.abs()
    hub = torch.where(absd <= delta, 0.5 * diff ** 2, delta * (absd - 0.5 * delta))
    w = valid.to(hub.dtype) if weight is None else weight * valid.to(hub.dtype)
    denom = valid.sum() if mean_over_valid else w.sum()
    return (hub * w).sum() / denom.clamp_min(1.0)


class ZoneProvider:
    def __init__(self, zones, cst, window=10000, seed=7):
        import bisect
        self.rng = np.random.default_rng(seed)
        self.window = window
        self.zones = [(c, ch, int(s), int(e)) for c, ch, s, e in zones]
        self.excl = {}
        for cell, regs in cst.items():
            for ch, s, e in regs:
                self.excl.setdefault(ch, []).append((int(s) - window, int(e) + window))
        for ch in self.excl:
            self.excl[ch].sort()
        self._keys = {ch: [x[0] for x in v] for ch, v in self.excl.items()}
        import bisect
        self._bisect = bisect

    def _blocked(self, ch, a, b):
        arr = self.excl.get(ch, [])
        if not arr:
            return False
        i = self._bisect.bisect_right(self._keys[ch], b) - 1
        while i >= 0 and arr[i][1] > a:
            if arr[i][0] <= b and arr[i][1] >= a:
                return True
            i -= 1
        return False

    def sample(self):
        while True:
            _cell, ch, s, e = self.zones[self.rng.integers(len(self.zones))]
            mid = (s + e) // 2
            start = max(0, mid - self.window // 2)
            if not self._blocked(ch, start, start + self.window):
                return SimpleNamespace(chrom=ch, start=start, end=start + self.window)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--wall", type=float, default=8 * 3600.0)
    ap.add_argument("--cap", type=int, default=10 ** 9)
    ap.add_argument("--curriculum-steps", type=int, default=0,
                    help="restrict the loss to cross-track invariant CpGs for the first N steps")
    ap.add_argument("--curriculum-var", type=float, default=0.01,
                    help="variance threshold that defines an invariant CpG")
    ap.add_argument("--variance-weight", type=float, default=0.0,
                    help="up-weight CpGs by 1 + k*cross_track_variance")
    ap.add_argument("--hypo-variable-only", action="store_true",
                    help="apply the hypomethylated weight only at tissue-variable CpGs")
    ap.add_argument("--variance-thr", type=float, default=0.01,
                    help="variance threshold for --hypo-variable-only")
    ap.add_argument("--hypo-select", choices=["none", "variable", "perm", "reverse"],
                    default="none",
                    help="where the hypomethylated weight applies: none=everywhere, variable=real variance rule, random=stratified matched control")
    ap.add_argument("--hypo-select-seed", type=int, default=12345)
    ap.add_argument("--rc-aug", type=float, default=0.0,
                    help="probability of reverse-complementing a training window")
    ap.add_argument("--shift-aug", type=int, default=0,
                    help="random +/- bp shift of each training window start")
    ap.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant")
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--lr-steps", type=int, default=0,
                    help="cosine horizon in steps counted from the resume point")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="sampler / RNG seed; change it when resuming so the data order is new")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="paper default is 1e-3 (run.py --lr)")
    ap.add_argument("--arm", choices=["e_dense", "e_base", "e_base_v2", "e_base_v2_gate", "e_base_v3", "e_base_v4", "e_base_mm", "e_base_sparse", "e_base_atac", "e_base_atac_histone", "e_base_atac_histone2", "e_base_atac_histone3", "e_base_fusion", "e_base_gated", "e_base_rna",
                                      "e_base_v3_res", "e_base_v3_dil", "e_base_v3_lin",
                                      "m_dense"], default="e_dense")
    ap.add_argument("--micro", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0,
                    help="thread-pool window loaders; 0 keeps the serial path")
    ap.add_argument("--d-model", type=int, default=128,
                    help="E-base width; 192 gives ~2.7M params (V1) or slightly more (V2)")
    ap.add_argument("--dilated", action="store_true",
                    help="add a 1/2/4/8 dilated conv stack at base resolution")
    ap.add_argument("--missing-policy", choices=["zero", "mask"], default="zero",
                    help="zero: paper nan_as_zero=True; mask: exclude NaN/negative targets")
    ap.add_argument("--conservation-bw", type=Path, default=None,
                    help="optional phyloP BigWig; adds a 5th input channel")
    ap.add_argument("--atac-path", type=Path, default=None,
                    help="39 x 100bp ENCODE ATAC peak matrix; adds 39 input channels")
    ap.add_argument("--histone-path", type=Path, default=None,
                    help="39 x 100bp H3K27ac peak matrix; adds 39 input channels")
    ap.add_argument("--rna-embedding", type=Path, default=None,
                    help="39 x 32 RNA PCA embedding for an RNA-conditioned track head")
    ap.add_argument("--histone2-path", type=Path, default=None,
                    help="second 39-channel histone mark; adds 39 channels")
    ap.add_argument("--histone3-path", type=Path, default=None,
                    help="third 39-channel histone mark; adds 39 channels")
    ap.add_argument("--train-zones", type=Path, default=None,
                    help="cell_zones/train_data.json for CST-aware training")
    ap.add_argument("--cst-zones", type=Path, default=None,
                    help="cell_zones/test_data_dict.json; windows overlapping these are rejected")
    ap.add_argument("--aux-count-mode", choices=["auto", "regression", "ce"], default="auto",
                    help="auto: 7-channel Melody head -> CE, 1/39-channel E-base -> regression")
    ap.add_argument("--audit-nan-windows", type=int, default=0,
                    help="read-only audit of the first N validation windows before training")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="paper uses Adam without weight decay")
    ap.add_argument("--loss-mean", action="store_true",
                    help="normalise by the number of valid elements (paper: loss.mean())")
    ap.add_argument("--w-cpg", type=float, default=9.0,
                    help="paper alpha = 1 + any_cpg_focal_weight(8) = 9")
    ap.add_argument("--w-hypo", type=float, default=32.0)
    ap.add_argument("--w-bg", type=float, default=1.0)
    ap.add_argument("--no-weight", action="store_true")
    ap.add_argument("--cpg-mask", action="store_true",
                    help="compute the dense loss only at CpG positions")
    ap.add_argument("--huber", action="store_true",
                    help="Huber on raw logits instead of the default BCE")
    ap.add_argument("--w-region", type=float, default=1.0)
    ap.add_argument("--w-count", type=float, default=0.1)
    ap.add_argument("--aux-scales", default="",
                    help="comma-separated regional-mean scales, e.g. 200,500,1000")
    ap.add_argument("--w-multiscale", type=float, default=0.0,
                    help="weight for multi-scale regional-mean MSE")
    ap.add_argument("--teacher-checkpoint", type=Path, default=None,
                    help="official Melody checkpoint used only as a training-time teacher")
    ap.add_argument("--w-distill", type=float, default=0.0,
                    help="teacher soft-label distillation weight at CpGs")
    ap.add_argument("--w-gate", type=float, default=0.0,
                    help="L1 penalty on per-track modality gates")
    ap.add_argument("--resume", type=Path, default=None,
                    help="checkpoint to resume from; the output dir must already exist")
    ap.add_argument("--resume-loose", action="store_true",
                    help="allow new parameters / skip optimizer state when the architecture grew")
    args = ap.parse_args()
    global CONS_BW
    if args.conservation_bw is not None:
        CONS_BW = pyBigWig.open(str(args.conservation_bw))
        log(f"conservation channel: {args.conservation_bw}")
    global ATAC_ARR, ATAC_META
    if args.atac_path is not None:
        ATAC_ARR = np.load(args.atac_path, mmap_mode="r")
        ATAC_META = json.loads(args.atac_path.with_suffix(".json").read_text())
        log(f"ATAC channels: {args.atac_path} shape={ATAC_ARR.shape}")
    global HISTONE_ARR, HISTONE_META, RNA_EMBED
    if args.histone_path is not None:
        HISTONE_ARR = np.load(args.histone_path, mmap_mode="r")
        HISTONE_META = json.loads(args.histone_path.with_suffix(".json").read_text())
        log(f"histone channels: {args.histone_path} shape={HISTONE_ARR.shape}")
    if args.rna_embedding is not None:
        RNA_EMBED = np.load(args.rna_embedding)
        log(f"RNA embedding: {args.rna_embedding} shape={RNA_EMBED.shape}")
    global HISTONE2_ARR, HISTONE2_META
    if args.histone2_path is not None:
        HISTONE2_ARR = np.load(args.histone2_path, mmap_mode="r")
        HISTONE2_META = json.loads(args.histone2_path.with_suffix(".json").read_text())
        log(f"histone2 channels: {args.histone2_path} shape={HISTONE2_ARR.shape}")
    global HISTONE3_ARR, HISTONE3_META
    if args.histone3_path is not None:
        HISTONE3_ARR = np.load(args.histone3_path, mmap_mode="r")
        HISTONE3_META = json.loads(args.histone3_path.with_suffix(".json").read_text())
        log(f"histone3 channels: {args.histone3_path} shape={HISTONE3_ARR.shape}")
    global WINDOW_PROVIDER
    if args.train_zones is not None:
        zones = json.loads(args.train_zones.read_text())
        zones = [z for z in zones if z[1] in TRAIN]
        cst = json.loads(args.cst_zones.read_text()) if args.cst_zones else {}
        WINDOW_PROVIDER = ZoneProvider(zones, cst, WINDOW, seed=args.seed)
        log(f"cell-zone provider: {len(zones)} train zones, {sum(len(v) for v in cst.values())} CST intervals")
    aux_scales = [int(x) for x in str(args.aux_scales).split(",") if x.strip()]
    for s in aux_scales:
        if s <= 0 or WINDOW % s:
            raise SystemExit(f"--aux-scales must divide {WINDOW}, got {s}")
    if args.w_multiscale and not aux_scales:
        raise SystemExit("--w-multiscale requires --aux-scales")
    if args.audit_nan_windows < 0:
        ap.error("--audit-nan-windows must be non-negative")

    out = args.output
    resume = args.resume is not None
    out.mkdir(parents=True, exist_ok=resume)
    started = time.monotonic()
    deadline = started + args.wall
    signal.signal(signal.SIGTERM, lambda s, f: (_ for _ in ()).throw(BudgetStop("SIGTERM")))

    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    batcher = PaperAlignedBatcher(ASSETS, ORDERED39, mode="train", seed=args.seed)
    chrom_lens = dict(batcher.genome.get_chr_lens())
    if set(batcher.sampler.active_chromosomes) != TRAIN:
        raise RuntimeError("training chromosome mismatch")
    loader = ThreadedLoader(args.workers, args.missing_policy, args.seed) if args.workers > 0 else None
    variance_index = None
    hypo_sel = None
    if args.hypo_select != "none":
        hypo_sel = HypoSelector(INDEX_MANIFEST, mode=args.hypo_select,
                                var_thr=args.variance_thr, seed=args.hypo_select_seed)
        for _c in TRAIN:
            hypo_sel.selection_for(_c)
        log(f"hypo-select {args.hypo_select}: selection preloaded for {len(TRAIN)} chroms")
    if args.variance_weight > 0 or args.hypo_variable_only:
        variance_index = VarianceIndex(INDEX_MANIFEST)
        for _c in TRAIN:
            variance_index.variance_for(_c)
        log(f"variance index preloaded for {len(TRAIN)} chroms")
    if args.rc_aug > 0 and args.hypo_select != "none":
        raise SystemExit("--rc-aug cannot be combined with --hypo-select (site lookups assume forward coordinates)")
    rc_rng = np.random.default_rng(args.seed * 100003 + 17)
    shift_rng = np.random.default_rng(args.seed * 100019 + 23)
    if args.shift_aug:
        log(f"shift augmentation: +/-{args.shift_aug} bp")
    if args.rc_aug > 0:
        log(f"RC augmentation enabled: p={args.rc_aug} (independent RNG stream)")
    curriculum = None
    if args.curriculum_steps > 0:
        curriculum = DeterminismIndex(INDEX_MANIFEST, var_max=args.curriculum_var)
        for _c in TRAIN:
            curriculum.mask_for(_c)
        log(f"curriculum: first {args.curriculum_steps} steps on invariant CpGs "
            f"(var<{args.curriculum_var}, preloaded {len(TRAIN)} chroms)")
    if loader is not None:
        log(f"threaded window loader: {args.workers} workers")

    # validation set: author SAMPLE_VALID chr10 windows
    sys.path.insert(0, str(HERE))
    from sampling_scope import test_windows
    vw = test_windows(SAMPLE, FAI, test_chromosomes=("chr10",))
    log(f"validation windows {len(vw)}")

    if args.audit_nan_windows:
        n_audit = min(int(args.audit_nan_windows), len(vw))
        audit = audit_nan(batcher, vw[:n_audit])
        audit["windows_used"] = n_audit
        atomic_json(out / "nan_audit.json", sanitize(audit))
        log(f"NaN audit: missing={audit['missing_fraction']:.6f} "
            f"cpg_missing={audit['cpg_missing_fraction']:.6f}")

    model = _build_arm(args.arm, args.d_model, args.dilated).to("cuda")
    n_all = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.weight_decay)
    log(f"parameters {n_all:,}")

    teacher = None
    if args.teacher_checkpoint is not None:
        from official_melody_model import Melody
        tck = torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=False)
        teacher = Melody(SimpleNamespace(cpg_cls_n=7), n_track=39)
        tmissing, tunexpected = teacher.load_state_dict(tck["model_state_dict"], strict=False)
        if tmissing or tunexpected:
            log(f"teacher load missing={len(tmissing)} unexpected={len(tunexpected)}")
        teacher = teacher.to("cuda").eval().requires_grad_(False)
        log(f"teacher loaded {args.teacher_checkpoint}")

    start_step = 0
    if resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if args.arm == "e_base_fusion":
            old = ckpt["model"]
            new = model.state_dict()
            for k, v in new.items():
                if k == "encoder.stem.weight":
                    v.copy_(old[k][:, :4])
                elif k in old and old[k].shape == v.shape:
                    v.copy_(old[k])
                else:
                    log(f"fusion load: random/unmatched {k}")
            model.load_state_dict(new, strict=True)
            log("fusion load: DNA stem sliced; modality encoders random; optimizer not restored")
        elif args.arm in ("e_base_mm", "e_base_atac", "e_base_atac_histone", "e_base_atac_histone2", "e_base_atac_histone3"):
            old = ckpt["model"]
            new = model.state_dict()
            for k, v in new.items():
                if k == "encoder.stem.weight":
                    n = min(old[k].shape[1], v.shape[1])
                    v[:, :n].copy_(old[k][:, :n])
                    v[:, n:].zero_()
                elif k in old and old[k].shape == v.shape:
                    v.copy_(old[k])
                else:
                    log(f"mm load: random/unmatched {k}")
            model.load_state_dict(new, strict=True)
            log("mm load: stem adapted for extra input channels; optimizer state not restored")
        else:
            loaded = model.load_state_dict(ckpt["model"], strict=not args.resume_loose)
            if args.resume_loose:
                log(f"loose load: missing={len(loaded.missing_keys)} unexpected={len(loaded.unexpected_keys)}")
                log(f"missing keys: {loaded.missing_keys[:8]}")
                # New parameters may not be represented in the old optimizer state.
                log("loose load: optimizer state not restored")
            elif ckpt.get("optimizer"):
                opt.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        log(f"resumed from {args.resume} at step {start_step}")
        atomic_json(out / "resume_note.json", {"resumed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                               "from_step": start_step, "checkpoint": str(args.resume)})

    count_channels = _aux_count_channels(model)
    if args.aux_count_mode == "ce" and count_channels not in (7, None):
        raise ValueError(
            f"--aux-count-mode ce requires a 7-channel head, got {count_channels}"
        )
    resolved_count_mode = (
        "ce" if count_channels == 7 else "regression"
    ) if args.aux_count_mode == "auto" else args.aux_count_mode
    contract = {"format": f"dense_arm_{args.arm}_v1", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "arm": args.arm, "parameters": n_all, "batch": BATCH, "window": WINDOW,
                "d_model": args.d_model, "dilated": bool(args.dilated),
                "decoder_norm": bool(getattr(model, "use_norm", False)),
                "aux_count_channels": count_channels,
                "aux_count_mode": args.aux_count_mode,
                "aux_count_mode_resolved": resolved_count_mode,
                "aux_scales": aux_scales,
                "w_multiscale": args.w_multiscale,
                "missing_policy": args.missing_policy, "loader_workers": args.workers,
                "conservation_bw": str(args.conservation_bw) if args.conservation_bw else None,
                "atac_path": str(args.atac_path) if args.atac_path else None,
                "histone_path": str(args.histone_path) if args.histone_path else None,
                "lr_schedule": args.lr_schedule, "lr_min": args.lr_min,
                "lr_steps": args.lr_steps, "resume_loose": bool(args.resume_loose),
                "hypo_select": args.hypo_select, "hypo_select_seed": args.hypo_select_seed,
                "rc_aug": args.rc_aug, "shift_aug": args.shift_aug,
                "training_chromosomes": sorted(TRAIN), "forbidden": sorted(FORBIDDEN),
                "supervision": ("base resolution, NaN->0 valid" if args.missing_policy == "zero"
                                else "base resolution, NaN/negative masked"),
                "loss": (f"{'huber' if args.huber else 'bce'} on logits; "
                         f"aux region_mean x{args.w_region:g} + cpg_count x{args.w_count:g} "
                         f"({args.aux_count_mode}); "
                         f"mask={'cpg_only' if args.cpg_mask else 'all_bases'}"),
                "lr": args.lr, "weight_decay": args.weight_decay,
                "loss_normalisation": ("mean_over_valid" if args.loss_mean else "weight_sum"),
                "wall_cap_seconds": args.wall, "seed": args.seed,
                "validation": "author SAMPLE_VALID chr10, author TrackMetrics",
                "objective": ("huber_raw" if args.huber else "bce_soft"),
                "loss_mask": ("cpg_only" if args.cpg_mask else "all_bases"),
                "loss_weights": ("uniform" if args.no_weight else
                                 {"bg": args.w_bg, "cpg": args.w_cpg, "hypo_cpg": args.w_hypo})}
    atomic_json(out / "contract.json", contract)

    def within(reserve=0):
        if time.monotonic() > deadline - reserve:
            raise BudgetStop("wall cap")

    checkpoints, validations = [], []
    if resume and (out / "checkpoint_index.json").exists():
        checkpoints = json.loads((out / "checkpoint_index.json").read_text(encoding="utf-8"))["checkpoints"]
    if resume and (out / "validation_index.json").exists():
        validations = json.loads((out / "validation_index.json").read_text(encoding="utf-8"))["steps"]

    def evaluate(step):
        model.eval()
        accs = {t: TrackMetrics(seed=1000 + i) for i, t in enumerate(TRACKS)}
        t0 = time.monotonic()
        with torch.inference_mode():
            for w in vw:
                chrom, start, end = w["chrom"], w["start"], w["end"]
                seq, truth, valid, cpos, _cpg = load_sample(
                    batcher, chrom, start, end, args.missing_policy
                )
                keep = cpos < WINDOW - 1
                cpos = cpos[keep]
                if cpos.size == 0:
                    continue
                dna = torch.from_numpy(seq.T.copy())[None].to("cuda")
                raw = torch.sigmoid(model(dna)[0][0])
                pred = raw.cpu().numpy()                       # (10000,39) probabilities
                for ti, name in enumerate(TRACKS):
                    p = np.repeat(pred[cpos, ti], 2)
                    idx = np.repeat(cpos, 2) + np.tile(np.array([0, 1]), len(cpos))
                    y = truth[ti][idx]
                    if args.missing_policy == "mask":
                        keep_valid = valid[ti][idx]
                        p, y = p[keep_valid], y[keep_valid]
                        if not len(y):
                            continue
                    accs[name].update(p, y)
        rows = [{"track": n, "n": int(m.n), "Spearman": m.spearman(), "AUC": m.auc(),
                 "MAE": m.mae()} for n, m in accs.items()]
        sp = [r["Spearman"] for r in rows if np.isfinite(r["Spearman"])]
        au = [r["AUC"] for r in rows if np.isfinite(r["AUC"])]
        res = {"format": "dense_arm_validation_v1", "step": step,
               "macro": {"Spearman": float(np.mean(sp)), "AUC": float(np.mean(au)),
                         "MAE": float(np.nanmean([r["MAE"] for r in rows])),
                         "tracks_defined": len(sp)},
               "tracks": rows, "elapsed_seconds": time.monotonic() - t0}
        atomic_json(out / f"validation_{step:06d}.json", sanitize(res))
        validations.append(step)
        atomic_json(out / "validation_index.json", {"steps": validations})
        log(f"val step {step}: Spearman {res['macro']['Spearman']:.4f} AUC {res['macro']['AUC']:.4f} "
            f"({res['elapsed_seconds']:.0f}s)")
        model.train()
        return res

    def save(step):
        within()
        path = out / f"checkpoint_{step:06d}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save({"format": "dense_arm_checkpoint_v1", "step": step,
                    "model": model.state_dict(), "optimizer": opt.state_dict(),
                    "parameters": n_all}, tmp)
        os.replace(tmp, path)
        checkpoints.append({"step": step, "path": str(path)})
        atomic_json(out / "checkpoint_index.json", {"checkpoints": checkpoints})

    model.train()
    torch.cuda.reset_peak_memory_stats()
    history = []
    step = start_step
    with (out / "steps.jsonl").open("a" if resume else "x", encoding="utf-8", buffering=1) as lg:
        lr_origin = start_step
        while step < args.cap:
            step += 1
            if args.lr_schedule == "cosine" and args.lr_steps > 0:
                prog = min(1.0, max(0.0, (step - lr_origin) / args.lr_steps))
                cur = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = cur
            try:
                within(60)
            except BudgetStop:
                break
            micro = max(1, min(args.micro, BATCH))
            n_micro = BATCH // micro
            opt.zero_grad(set_to_none=True)
            data_s = train_s = 0.0
            loss_main_v = loss_r_v = loss_c_v = loss_ms_v = mae_v = 0.0
            loss_dist_v = 0.0
            for _mi in range(n_micro):
                t = time.monotonic()
                seqs, truths, valids, means, mmasks, counts, cpgs = [], [], [], [], [], [], []
                windows = [WINDOW_PROVIDER.sample() if WINDOW_PROVIDER is not None else batcher.sampler.sample() for _ in range(micro)]
                if args.shift_aug:
                    shifted = []
                    for w in windows:
                        max_start = int(chrom_lens[w.chrom]) - WINDOW
                        off = int(shift_rng.integers(-args.shift_aug, args.shift_aug + 1))
                        start = max(0, min(int(w.start) + off, max_start))
                        shifted.append(SimpleNamespace(chrom=w.chrom, start=start, end=start + WINDOW))
                    windows = shifted
                for w in windows:
                    if w.chrom in FORBIDDEN:
                        raise RuntimeError("forbidden chromosome sampled")
                if loader is not None:
                    samples = loader.map(windows)
                else:
                    samples = [load_sample(batcher, w.chrom, w.start, w.end, args.missing_policy)
                               for w in windows]
                curriculum_active = curriculum is not None and step <= args.curriculum_steps
                for w, (seq, truth, valid, cpos, cpg) in zip(windows, samples):
                    if args.rc_aug > 0 and rc_rng.random() < args.rc_aug:
                        seq, truth, valid, cpos, cpg = rc_window(seq, truth, valid, cpos, cpg)
                    if curriculum_active:
                        valid = restrict_window(curriculum, w.chrom, w.start, cpos, valid, WINDOW)
                    mean, mmask, cnt = region_targets(truth, valid, cpos)
                    seqs.append(seq.T)
                    truths.append(truth.T)                   # (10000,39)
                    valids.append(valid.T)
                    means.append(mean.T)
                    mmasks.append(mmask.T)
                    counts.append(cnt)
                    cpgs.append(cpg)
                dna = torch.from_numpy(np.stack(seqs)).to("cuda")
                target = torch.from_numpy(np.stack(truths)).to("cuda")
                vmask = torch.from_numpy(np.stack(valids)).to("cuda")
                rtarget = torch.from_numpy(np.stack(means)).to("cuda")
                rmask = torch.from_numpy(np.stack(mmasks)).to("cuda")
                ctarget = torch.from_numpy(np.stack(counts)).to("cuda")
                cmask = torch.from_numpy(np.stack(cpgs)).to("cuda")
                if args.cpg_mask:
                    vmask = vmask * cmask[:, :, None].to(vmask.dtype)
                if args.no_weight:
                    elem_w = None
                else:
                    if hypo_sel is not None:
                        sel_mask = np.stack([
                            selection_window(hypo_sel, w.chrom, w.start, cpos, WINDOW)
                            for w, cpos in zip(windows, [s[3] for s in samples])])
                        hypo_w = torch.where(
                            torch.from_numpy(sel_mask)[:, :, None].to(target.device),
                            torch.as_tensor(args.w_hypo, dtype=target.dtype),
                            torch.as_tensor(args.w_cpg, dtype=target.dtype))
                    elif args.hypo_variable_only:
                        vmask_var = np.stack([
                            variable_window(variance_index, w.chrom, w.start, cpos,
                                            args.variance_thr, WINDOW)
                            for w, cpos in zip(windows, [s[3] for s in samples])])
                        hypo_w = torch.where(
                            torch.from_numpy(vmask_var)[:, :, None].to(target.device),
                            torch.as_tensor(args.w_hypo, dtype=target.dtype),
                            torch.as_tensor(args.w_cpg, dtype=target.dtype))
                    else:
                        hypo_w = args.w_hypo
                    elem_w = torch.where(cmask[:, :, None],
                                         torch.where(target < 0.5, hypo_w, args.w_cpg),
                                         args.w_bg)
                    if variance_index is not None:
                        vfac = np.stack([variance_window(variance_index, w.chrom, w.start,
                                                         cpos, args.variance_weight, WINDOW)
                                         for w, cpos in zip(windows, [s[3] for s in samples])])
                        elem_w = elem_w * torch.from_numpy(vfac)[:, :, None].to(elem_w.device)
                data_s += time.monotonic() - t

                t = time.monotonic()
                pred, aux_r, aux_c = model(dna)
                loss_dist = pred.new_zeros(())
                if teacher is not None and args.w_distill:
                    with torch.no_grad():
                        tprob = torch.sigmoid(teacher(dna[:, :4] if dna.shape[1] > 4 else dna)[0]).transpose(1, 2)
                    dloss = F.binary_cross_entropy_with_logits(
                        pred, tprob, reduction="none")
                    loss_dist = (dloss * vmask).sum() / vmask.sum().clamp_min(1.0)
                loss_main = (huber(pred, target, vmask, weight=elem_w, mean_over_valid=args.loss_mean)
                             if args.huber else
                             bce_masked(pred, target, vmask, weight=elem_w, mean_over_valid=args.loss_mean))
                diff = aux_r - rtarget
                loss_r = ((diff ** 2) * rmask.to(diff.dtype)).sum() / rmask.sum().clamp_min(1.0)
                loss_c = aux_count_loss(aux_c, ctarget, args.aux_count_mode)
                loss_ms = pred.new_zeros(())
                if aux_scales:
                    prob_ms = pred if args.huber else torch.sigmoid(pred)
                    ms_terms = []
                    for scale in aux_scales:
                        nb = WINDOW // scale
                        v = vmask.reshape(vmask.shape[0], nb, scale, -1)
                        p = prob_ms.reshape(prob_ms.shape[0], nb, scale, -1)
                        tgt = target.reshape(target.shape[0], nb, scale, -1)
                        cnt = v.sum(dim=2)
                        pm = (p * v).sum(dim=2) / cnt.clamp_min(1.0)
                        tm = (torch.where(v.bool(), tgt, torch.zeros_like(tgt)).sum(dim=2)
                              / cnt.clamp_min(1.0))
                        m = (cnt > 0).to(pm.dtype)
                        ms_terms.append((((pm - tm) ** 2) * m).sum() / m.sum().clamp_min(1.0))
                    loss_ms = torch.stack(ms_terms).mean()
                loss = (loss_main + args.w_region * loss_r + args.w_count * loss_c
                        + args.w_multiscale * loss_ms + args.w_distill * loss_dist) / n_micro
                if args.w_gate and hasattr(model, "gate_penalty"):
                    loss = loss + args.w_gate * model.gate_penalty()
                loss.backward()
                train_s += time.monotonic() - t

                loss_main_v += float(loss_main.detach()) / n_micro
                loss_r_v += float(loss_r.detach()) / n_micro
                loss_c_v += float(loss_c.detach()) / n_micro
                loss_ms_v += float(loss_ms.detach()) / n_micro
                loss_dist_v += float(loss_dist.detach()) / n_micro
                prob = pred if args.huber else torch.sigmoid(pred)
                mae_v += float(((prob - target).abs() * vmask).sum() / vmask.sum().clamp_min(1.0)) / n_micro
            norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                  1.0, error_if_nonfinite=True)
            opt.step()
            torch.cuda.synchronize()
            loss_main, loss_r, loss_c, loss_ms = loss_main_v, loss_r_v, loss_c_v, loss_ms_v
            loss_dist = loss_dist_v
            loss = (loss_main + args.w_region * loss_r + args.w_count * loss_c
                    + args.w_multiscale * loss_ms + args.w_distill * loss_dist)
            base_mae = mae_v

            row = {"step": step, "loss": float(loss), "loss_main": float(loss_main),
                   "loss_region": float(loss_r), "loss_count": float(loss_c),
                   "loss_multiscale": float(loss_ms),
                   "grad_norm": float(norm.detach()), "base_mae": float(base_mae),
                   "data_s": round(data_s, 3), "train_s": round(train_s, 3),
                   "elapsed_s": round(time.monotonic() - started, 1)}
            history.append(row)
            lg.write(json.dumps(row) + "\n")
            if step % 20 == 0:
                atomic_json(out / "progress.json", {**row,
                            "peak_allocated": int(torch.cuda.max_memory_allocated()),
                            "peak_reserved": int(torch.cuda.max_memory_reserved())})
            if step % args.val_every == 0:
                evaluate(step)
            if step % args.save_every == 0:
                save(step)

    if step not in validations:
        evaluate(step)
    if step not in [c["step"] for c in checkpoints]:
        save(step)
    result = {"format": "dense_arm_result_v1", "arm": args.arm, "steps": step,
              "parameters": n_all, "wall_seconds": time.monotonic() - started,
              "missing_policy": args.missing_policy,
              "aux_count_mode_resolved": resolved_count_mode,
              "mean_total_s": float(np.mean([r["data_s"] + r["train_s"] for r in history])) if history else None,
              "last_loss": history[-1]["loss"] if history else None,
              "last_base_mae": history[-1]["base_mae"] if history else None,
              "peak_allocated": int(torch.cuda.max_memory_allocated()),
              "checkpoints": checkpoints, "validations": validations}
    if loader is not None:
        loader.close()
    atomic_json(out / "result.json", sanitize(result))
    log(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        out = Path(sys.argv[sys.argv.index("--output") + 1]) if "--output" in sys.argv else None
        if out and out.exists():
            atomic_json(out / "failure.json", {"error": repr(exc), "traceback": traceback.format_exc()})
        raise





