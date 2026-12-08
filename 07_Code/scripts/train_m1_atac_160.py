"""M1 (unified 160-channel): DNA + ATAC; all histone channels zeroed.

Uses the full 160-channel architecture so parameters match M3 exactly; only the
input mask differs. chr7-excluded, independent training run.
"""
import sys

sys.path.insert(0, "/root/rivermind-data/melody/experiments/paper_alignment_20261023")
import dense_train as dt

dt.TRAIN = {f"chr{i}" for i in range(1, 7)} | {f"chr{i}" for i in range(11, 23)} | {"chrX"}
dt.FORBIDDEN = {"chr7", "chr8", "chr9", "chr10", "chrY"}

_orig_load = dt.load_sample


def load_sample_atac_only(*args, **kwargs):
    seq, truth, valid, cpos, cpg = _orig_load(*args, **kwargs)
    seq[:, 43:160] = 0  # keep DNA 0:4 + ATAC 4:43; zero histones
    return seq, truth, valid, cpos, cpg


dt.load_sample = load_sample_atac_only
print("[m1-160] histone channels zeroed; DNA + ATAC kept; chr7 excluded", flush=True)
dt.main()
