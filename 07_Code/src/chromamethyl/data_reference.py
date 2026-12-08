"""Streaming paper-aligned batch construction for MT39 architecture comparisons.

Design choices are frozen in paper_alignment_v1.json:
  * training chromosomes: chr1-7, chr11-22, chrX;
  * chromosome-length weighted random centers and overlapping windows;
  * 10 kb windows, seed 5;
  * both C and G of each complete CpG define the target;
  * author-compatible NaN->0 conversion, -1 is missing, [0,1] is valid;
  * Eref_pool receives one query per CpG and one soft target per track.

This module performs no training and no checkpoint writes.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Iterable

import numpy as np
import threading
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
RUN = PROJECT / "experiments/mt39_pool_scale_2560_20261022/run5"
sys.path[:0] = [
    str(HERE),
    str(RUN.parent),
    str(PROJECT / "experiments/eref_pool_hypomethylated_sampling_20261022"),
    str(PROJECT / "experiments/eref_pool_chr89_paperstyle_20261022"),
    str(PROJECT / "development/melody_next/code/melody_next"),
    str(PROJECT / "code/Melody_repro"),
]
from paper_sampler import PaperWindowSampler, read_fai
from scope import cpg_c_positions
from selene_sdk.sequences import Genome
from selene_util import CanonicalGenome, GenomicSignalFeatures
from melody_next.cached_inputs import WindowInputs


def native(path: str) -> Path:
    text = str(path).replace("\\", "/")
    if text.startswith("F:/"):
        return Path("/mnt/f/" + text[3:])
    if text.startswith("D:/"):
        return Path("/mnt/d/" + text[3:])
    return Path(text)


def paper_cpg_pair_targets(raw: np.ndarray, c_positions: np.ndarray):
    """Convert one (39, 10000) BigWig matrix to per-CpG-pair targets.

    The author's loader converts NaN to zero. Sentinel -1 remains invalid.
    Both C and G must be in [0,1]; their mean is the single Eref query target.
    """
    raw = np.asarray(raw, dtype=np.float32)
    c_positions = np.asarray(c_positions, dtype=np.int64)
    if raw.ndim != 2 or raw.shape[1] < 2:
        raise ValueError("Expected raw BigWig matrix with shape [tracks, length>=2]")
    if len(c_positions) and (c_positions.min() < 0 or c_positions.max() + 1 >= raw.shape[1]):
        raise ValueError("CpG C position is out of window bounds")
    c_raw = raw[:, c_positions].T
    g_raw = raw[:, c_positions + 1].T
    c_paper = c_raw.copy(); g_paper = g_raw.copy()
    c_paper[np.isnan(c_paper)] = 0.0
    g_paper[np.isnan(g_paper)] = 0.0
    valid = (
        np.isfinite(c_paper) & np.isfinite(g_paper)
        & (c_paper >= 0.0) & (c_paper <= 1.0)
        & (g_paper >= 0.0) & (g_paper <= 1.0)
    )
    target = np.where(valid, (c_paper + g_paper) * 0.5, 0.0).astype(np.float32)
    stats = {
        "sites": int(len(c_positions)),
        "c_nan": int(np.isnan(c_raw).sum()),
        "g_nan": int(np.isnan(g_raw).sum()),
        "c_minus1": int((c_raw == -1).sum()),
        "g_minus1": int((g_raw == -1).sum()),
        "valid_pairs": int(valid.sum()),
        "invalid_pairs": int((~valid).sum()),
    }
    return target, valid, stats


@dataclass(frozen=True)
class PaperBatch:
    inputs: object
    windows: tuple[dict, ...]
    stats: dict


class PaperAlignedBatcher:
    def __init__(
        self,
        project_assets: str | Path,
        ordered39: str | Path,
        mode: str = "train",
        seed: int = 5,
        window: int = 10000,
        blacklist_regions: str | None = "hg38",
    ):
        assets = json.loads(Path(project_assets).read_text(encoding="utf-8-sig"))
        self.fasta = native(assets["fasta"]["path"])
        self.fai = native(assets["fai"]["path"])
        self.bigwigs = tuple(native(row["path"]) for row in assets["bigwigs"])
        self.track_order = tuple(row["gsm"] for row in json.loads(Path(ordered39).read_text(encoding="utf-8-sig")))
        if len(self.bigwigs) != 39 or len(self.track_order) != 39:
            raise ValueError("Expected exactly 39 canonical tracks")
        self.window = int(window)
        lengths = read_fai(self.fai)
        self.sampler = PaperWindowSampler(lengths, mode=mode, window=window, seed=seed)
        self.features = GenomicSignalFeatures([str(p) for p in self.bigwigs], [str(p) for p in self.bigwigs], (window,))
        self.genome = CanonicalGenome(Genome(str(self.fasta), blacklist_regions=blacklist_regions), self.features.get_chr_lens())
        self.mode = mode
        self.seed = seed

    def load_window(self, chrom: str, start: int, end: int):
        if end - start != self.window:
            raise ValueError("Window length differs from sampler contract")
        seq = np.asarray(self.genome.get_encoding_from_coords(chrom, start, end), dtype=np.float32)
        if seq.shape != (self.window, 4):
            raise ValueError(f"Unexpected sequence shape {seq.shape}")
        cpos = np.asarray(cpg_c_positions(seq), dtype=np.int64)
        raw = np.asarray(self.features.get_feature_data(chrom, start, end, nan_as_zero=False), dtype=np.float32)
        if raw.shape != (39, self.window):
            raise ValueError(f"Unexpected BigWig shape {raw.shape}")
        target, valid, label_stats = paper_cpg_pair_targets(raw, cpos)
        keep = valid.any(axis=1)
        cpos = cpos[keep]
        target = target[keep]
        valid = valid[keep]
        site_ids = tuple(f"{chrom}:{start + int(position)}" for position in cpos)
        dna = torch.from_numpy(seq.T.copy())
        positions = torch.from_numpy(cpos.copy())
        inputs = WindowInputs(
            phase=self.mode,
            chrom=chrom,
            start0=start,
            dna=dna,
            positions=positions,
            target=torch.from_numpy(target.copy()),
            label_valid=torch.from_numpy(valid.copy()),
            site_ids=site_ids,
            track_order=self.track_order,
        )
        record = {
            "chrom": chrom,
            "start": int(start),
            "end": int(end),
            "sites_after_all_track_filter": int(len(cpos)),
            "sites_before_all_track_filter": label_stats["sites"],
            "c_nan": label_stats["c_nan"],
            "g_nan": label_stats["g_nan"],
            "c_minus1": label_stats["c_minus1"],
            "g_minus1": label_stats["g_minus1"],
            "valid_pairs": label_stats["valid_pairs"],
            "invalid_pairs": label_stats["invalid_pairs"],
        }
        return inputs, record

    def sample_one(self):
        sampled = self.sampler.sample()
        return self.load_window(sampled.chrom, sampled.start, sampled.end)

    def sample_batch(self, batch_size: int = 32, max_attempts: int = 1000) -> PaperBatch:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        windows = []
        records = []
        attempts = 0
        while len(windows) < batch_size:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError("Could not obtain enough nonempty CpG windows")
            window, record = self.sample_one()
            if len(window.site_ids) == 0:
                continue
            windows.append(window)
            records.append(record)
        from melody_next.cached_inputs import collate_windows
        inputs = collate_windows(windows)
        stats = {
            "attempts": attempts,
            "windows": len(windows),
            "empty_windows_skipped": attempts - len(windows),
            "sites": int(inputs.query_mask.sum()),
            "valid_pairs": int(inputs.label_valid.sum()),
            "max_queries": int(inputs.cpg_positions.shape[1]),
            "padding_fraction": float(1.0 - inputs.query_mask.sum() / inputs.query_mask.numel()),
            "chromosome_counts": {},
            "c_nan": sum(r["c_nan"] for r in records),
            "g_nan": sum(r["g_nan"] for r in records),
            "c_minus1": sum(r["c_minus1"] for r in records),
            "g_minus1": sum(r["g_minus1"] for r in records),
        }
        for record in records:
            stats["chromosome_counts"][record["chrom"]] = stats["chromosome_counts"].get(record["chrom"], 0) + 1
        return PaperBatch(inputs=inputs, windows=tuple(records), stats=stats)


class ParallelPaperBatcher:
    """Deterministic coordinate stream with persistent per-thread data readers."""

    def __init__(self, project_assets, ordered39, mode="train", seed=5, window=10000, workers=8):
        if workers <= 0:
            raise ValueError("workers must be positive")
        self.project_assets = Path(project_assets)
        self.ordered39 = Path(ordered39)
        self.mode = mode
        self.seed = seed
        self.window = window
        self.workers = workers
        lengths = read_fai(native(json.loads(self.project_assets.read_text(encoding="utf-8-sig"))["fai"]["path"]))
        self.coordinate_sampler = PaperWindowSampler(lengths, mode=mode, window=window, seed=seed)
        self._local = threading.local()
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="paper-prefetch")

    def _worker_batcher(self):
        batcher = getattr(self._local, "batcher", None)
        if batcher is None:
            # Give every thread an independent pyBigWig/Genome handle. The main
            # coordinate sampler remains the sole source of reproducible coords.
            batcher = PaperAlignedBatcher(
                self.project_assets, self.ordered39, mode=self.mode,
                seed=self.seed, window=self.window,
            )
            self._local.batcher = batcher
        return batcher

    def _load(self, coordinate):
        chrom, start, end = coordinate
        return self._worker_batcher().load_window(chrom, start, end)

    def sample_batch(self, batch_size=32, max_rounds=100):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        selected = []
        records = []
        attempts = 0
        rounds = 0
        while len(selected) < batch_size:
            rounds += 1
            if rounds > max_rounds:
                raise RuntimeError("Could not obtain enough nonempty CpG windows")
            need = batch_size - len(selected)
            coords = []
            for _ in range(max(need, 2 * self.workers)):
                sampled = self.coordinate_sampler.sample()
                coords.append((sampled.chrom, sampled.start, sampled.end))
            attempts += len(coords)
            for window, record in self._executor.map(self._load, coords):
                if len(window.site_ids) == 0:
                    continue
                selected.append(window)
                records.append(record)
                if len(selected) == batch_size:
                    break
        from melody_next.cached_inputs import collate_windows
        inputs = collate_windows(selected)
        stats = {
            "attempts": attempts,
            "windows": len(selected),
            "empty_windows_skipped": attempts - len(selected),
            "sites": int(inputs.query_mask.sum()),
            "valid_pairs": int(inputs.label_valid.sum()),
            "max_queries": int(inputs.cpg_positions.shape[1]),
            "padding_fraction": float(1.0 - inputs.query_mask.sum() / inputs.query_mask.numel()),
            "chromosome_counts": {},
            "c_nan": sum(r["c_nan"] for r in records),
            "g_nan": sum(r["g_nan"] for r in records),
            "c_minus1": sum(r["c_minus1"] for r in records),
            "g_minus1": sum(r["g_minus1"] for r in records),
            "prefetch_workers": self.workers,
        }
        for record in records:
            stats["chromosome_counts"][record["chrom"]] = stats["chromosome_counts"].get(record["chrom"], 0) + 1
        return PaperBatch(inputs=inputs, windows=tuple(records), stats=stats)

    def close(self):
        self._executor.shutdown(wait=True, cancel_futures=True)
