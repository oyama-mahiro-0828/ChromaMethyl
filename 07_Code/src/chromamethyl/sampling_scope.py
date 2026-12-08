"""Build deterministic SAMPLE_VALID / SAMPLE_TEST windows from the author sample CSV."""
from __future__ import annotations

import csv
from pathlib import Path


def _load_fai(fai):
    lens = {}
    with open(fai, encoding="utf-8") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                name = p[0]
                lens[name] = int(p[1])
                if not name.startswith("chr"):
                    lens["chr" + name] = int(p[1])
    return lens


def test_windows(sample_csv, fai, test_chromosomes=("chr10",), window=10000):
    """One 10-kb window per SAMPLE row, centred on the reported CpG interval."""
    lens = _load_fai(fai)
    chroms = set(test_chromosomes)
    out = []
    with open(sample_csv, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            chrom = row["chr_hg38"]
            if chrom not in chroms:
                continue
            start = int(row["start_hg38"])
            end = int(row["end_hg38"])
            mid = (start + end) // 2
            w0 = mid - window // 2
            w1 = w0 + window
            if w0 < 0:
                w0, w1 = 0, window
            if w1 > lens.get(chrom, 0):
                w1 = lens[chrom]
                w0 = max(0, w1 - window)
            out.append({"chrom": chrom, "start": int(w0), "end": int(w1)})
    return out
