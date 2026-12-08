"""Read the existing bounded QC cache as multi-query MT39 windows.

There is deliberately no FASTA/BigWig fallback, model construction, or training.
"""

from dataclasses import dataclass
import gzip
import json
from pathlib import Path

import numpy as np
import torch


PHASE_KEYS = {"train": "train_pilot_proposal", "validate": "validation_existing255"}


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def encode_acgt(sequence):
    sequence = sequence.upper()
    if set(sequence) - set("ACGTN"):
        raise ValueError("Unsupported DNA base; expected A/C/G/T/N")
    codes = np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)
    lookup = np.full((256, 4), 0.25, dtype=np.float32)
    for index, base in enumerate("ACGT"):
        lookup[ord(base)] = np.eye(4, dtype=np.float32)[index]
    return torch.from_numpy(lookup[codes].T.copy())


@dataclass
class WindowInputs:
    phase: str
    chrom: str
    start0: int
    dna: torch.Tensor
    positions: torch.Tensor
    target: torch.Tensor
    label_valid: torch.Tensor
    site_ids: tuple
    track_order: tuple


@dataclass
class WindowBatch:
    dna: torch.Tensor
    cpg_positions: torch.Tensor
    query_mask: torch.Tensor
    track_ids: torch.Tensor
    target: torch.Tensor
    label_valid: torch.Tensor
    windows: tuple
    track_order: tuple


def collate_windows(windows):
    windows = tuple(windows)
    if not windows:
        raise ValueError("At least one window is required")
    if len({(w.phase, w.track_order, tuple(w.dna.shape)) for w in windows}) != 1:
        raise ValueError("Batch windows must share phase, track order and DNA shape")
    batch_size, max_queries = len(windows), max(len(w.site_ids) for w in windows)
    positions = torch.full((batch_size, max_queries), -1, dtype=torch.int64)
    query_mask = torch.zeros((batch_size, max_queries), dtype=torch.bool)
    target = torch.zeros((batch_size, max_queries, 39), dtype=torch.float32)
    valid = torch.zeros_like(target, dtype=torch.bool)
    for b, window in enumerate(windows):
        n = len(window.site_ids)
        positions[b, :n] = window.positions
        query_mask[b, :n] = True
        target[b, :n] = window.target
        valid[b, :n] = window.label_valid
    return WindowBatch(torch.stack([w.dna for w in windows]), positions, query_mask,
                       torch.arange(39, dtype=torch.int64), target, valid,
                       windows, windows[0].track_order)


class CachedInputs:
    def __init__(self, cache_root, scope_path, track_order, contract_sha256):
        self.root = Path(cache_root)
        self.track_order = tuple(track_order)
        if len(self.track_order) != 39 or len(set(self.track_order)) != 39:
            raise ValueError("Expected 39 distinct GSMs in canonical order")
        summary = _json(self.root / "summary.json")
        if summary.get("complete") is not True or summary.get("passed") is not True:
            raise ValueError("QC cache is not complete and passed")
        scope = _json(scope_path)
        self.regions = {phase: scope["scopes"][key]["core_regions"] for phase, key in PHASE_KEYS.items()}
        all_regions = []
        for phase, regions in self.regions.items():
            for region in regions:
                start, end = region["start"], region["end"]
                if type(start) is not int or type(end) is not int or start < 0 or end - start != 10000:
                    raise ValueError("Each core must be a complete 10000 bp window")
                if region["chrom"] in {"chr8", "chr9"}:
                    raise ValueError("This cache bridge does not admit chr8/chr9")
                all_regions.append((region["chrom"], start, end, phase))
        for left, right in zip(sorted(all_regions), sorted(all_regions)[1:]):
            if left[0] == right[0] and left[2] > right[1]:
                raise ValueError("Core overlap would duplicate site ownership")

        with gzip.open(self.root / "bounded_sequence_cache.jsonl.gz", "rt", encoding="utf-8") as stream:
            self.blocks = [json.loads(line) for line in stream if line.strip()]
        self.tables, self.groups = {}, {}
        for phase in PHASE_KEYS:
            folder = self.root / phase
            with np.load(folder / "shared_targets.npz", allow_pickle=False) as array:
                table = {key: array[key].copy() for key in ("raw", "target", "valid", "site_ids", "gsms")}
            if tuple(map(str, table["gsms"])) != self.track_order:
                raise ValueError("Cached GSM order differs from canonical order")
            ids = tuple(map(str, table["site_ids"]))
            shape = (len(ids), 39)
            if any(table[key].shape != shape for key in ("raw", "target", "valid")):
                raise ValueError("Cached targets must have [sites,39] shape")
            if table["valid"].dtype != np.bool_ or len(set(ids)) != len(ids):
                raise ValueError("Invalid cached mask or duplicate site identity")
            raw = table["raw"]
            if not np.issubdtype(raw.dtype, np.floating):
                raise ValueError("Expected floating raw labels")
            missing = np.isnan(raw) | (raw == -1)
            expected_valid = np.isfinite(raw) & (raw >= 0) & (raw <= 1)
            if not np.all(missing | expected_valid):
                raise ValueError("Illegal raw label: only NaN/-1 may be missing")
            if not np.array_equal(table["valid"], expected_valid) or not expected_valid.any(axis=1).all():
                raise ValueError("Cached valid mask differs from raw labels or contains empty sites")
            if not np.array_equal(table["target"], np.where(expected_valid, raw, 0)):
                raise ValueError("Cached target differs from raw labels with masked zero fill")
            meta = _json(folder / "shared_sites.json")
            if (meta.get("format") != "shared_cpg_sites_v1" or meta.get("phase") != phase
                    or meta.get("contract_sha256") != contract_sha256):
                raise ValueError("Cached site contract/phase differs")
            meta_ids = tuple(f"{site['chrom']}:{site['c0']}" for site in meta["sites"])
            if meta_ids != ids:
                raise ValueError("Cached target/site identity differs")
            groups = [[] for _ in self.regions[phase]]
            for row, identity in enumerate(ids):
                chrom, c0 = identity.rsplit(":", 1)
                c0 = int(c0)
                owners = [i for i, region in enumerate(self.regions[phase])
                          if region["chrom"] == chrom and region["start"] <= c0 and c0 + 2 <= region["end"]]
                if len(owners) != 1:
                    raise ValueError("Each cached site must have exactly one complete-CG core owner")
                groups[owners[0]].append(row)
            table["ids"] = ids
            self.tables[phase], self.groups[phase] = table, groups

    def window(self, phase, index):
        region = self.regions[phase][index]
        chrom, start, end = region["chrom"], region["start"], region["end"]
        matches = [block for block in self.blocks if block["phase"] == phase and block["chrom"] == chrom
                   and block["start"] <= start and end <= block["start"] + len(block["sequence"])]
        if len(matches) != 1:
            raise ValueError("Expected exactly one cached sequence envelope per core")
        block = matches[0]
        sequence = block["sequence"][start - block["start"]:end - block["start"]].upper()
        table = self.tables[phase]
        rows = self.groups[phase][index]
        ids = tuple(table["ids"][row] for row in rows)
        positions = [int(identity.rsplit(":", 1)[1]) - start for identity in ids]
        if any(sequence[p:p + 2] != "CG" for p in positions):
            raise ValueError("Cached coordinate is not a complete CG in the cached sequence")
        return WindowInputs(phase, chrom, start, encode_acgt(sequence),
                            torch.tensor(positions, dtype=torch.int64),
                            torch.from_numpy(table["target"][rows].astype(np.float32)),
                            torch.from_numpy(table["valid"][rows].copy()), ids, self.track_order)

    def phase_summary(self, phase):
        table = self.tables[phase]
        return {"windows": len(self.regions[phase]), "sites": len(table["ids"]),
                "valid_pairs": int(table["valid"].sum()),
                "valid_per_track": table["valid"].sum(axis=0).tolist(),
                "valid_zero_pairs": int(((table["raw"] == 0) & table["valid"]).sum())}
