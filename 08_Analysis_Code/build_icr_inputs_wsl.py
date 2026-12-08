import csv, json, os
import numpy as np
import pyBigWig
from pyfaidx import Fasta
from pyliftover import LiftOver

BASE = "/mnt/e/gse99215"
FA = "/mnt/f/ChromaMethyl_data_20261119/01_raw/reference/Homo_sapiens.GRCh38.dna.primary_assembly.fa"
CHAIN_DOWN = "/mnt/e/nc_revision_inputs/hg38ToHg19.over.chain.gz"
CHAIN_UP = "/mnt/e/nc_revision_inputs/hg19ToHg38.over.chain.gz"
W = 10000

regions = [
    ("H19_ICR", "chr11", 2_020_000, "paternal"),
    ("MEG3_IGDMR", "chr14", 100_800_000, "paternal"),
    ("SNRPN_ICR", "chr15", 24_850_000, "maternal"),
    ("KCNQ1OT1_ICR", "chr11", 2_600_000, "maternal"),
]
fa = Fasta(FA, as_raw=True, sequence_always_upper=True)
lo_down = LiftOver(CHAIN_DOWN)
lo_up = LiftOver(CHAIN_UP)

def onehot(seq):
    m = {"A": 0, "C": 1, "G": 2, "T": 3}
    x = np.zeros((4, len(seq)), dtype=np.float32)
    for i, b in enumerate(seq):
        if b in m: x[m[b], i] = 1.0
        else: x[:, i] = 0.25
    return x

def atac(path, chrom, st, en):
    bw = pyBigWig.open(path)
    v = bw.stats(chrom, st, en, nBins=100, type="mean")
    bw.close()
    return np.nan_to_num(np.asarray(v, np.float32), nan=0.0).clip(0)

def wgbs(path, chrom, st, en, hg38_st):
    bw = pyBigWig.open(path)
    ints = bw.intervals(chrom, st, en)
    bw.close()
    out = []
    if not ints: return out
    for a, b, v in ints:
        if v is None or not np.isfinite(v): continue
        pos = int((a + b) // 2)
        hit = lo_up.convert_coordinate(chrom, pos)
        if not hit: continue
        off = int(hit[0][1]) - hg38_st
        if 0 <= off < W:
            out.append((off, float(v)))
    return out

dna, atac_wt, atac_ko = [], [], []
wgbswt, wgbsko = [], []
meta = []
for name, chrom, center, cls in regions:
    st38 = center - W // 2; en38 = st38 + W
    seq = str(fa[chrom.replace("chr", "")][st38:en38])
    dna.append(onehot(seq))
    # lift hg38 window to hg19
    a = lo_down.convert_coordinate(chrom, st38)
    b = lo_down.convert_coordinate(chrom, en38 - 1)
    if not a or not b:
        raise SystemExit(f"lift fail {name}")
    st19, en19 = int(a[0][1]), int(b[0][1]) + 1
    atac_wt.append(atac(f"{BASE}/GSM2636202_ATAC_WT1.bw", chrom, st19, en19))
    atac_ko.append(atac(f"{BASE}/GSM2636205_ATAC_KO1.bw", chrom, st19, en19))
    for cond, path, store in [("WT", f"{BASE}/GSM2636208_WGBS_WT1.bw", wgbswt), ("KO", f"{BASE}/GSM2636210_WGBS_KO1.bw", wgbsko)]:
        store.append(wgbs(path, chrom, st19, en19, st38))
    meta.append({"name": name, "class": cls, "chrom": chrom, "center_hg38": center, "start_hg38": st38, "end_hg38": en38, "start_hg19": st19, "end_hg19": en19})
    print(name, meta[-1], "cpgs", len(wgbswt[-1]), len(wgbsko[-1]), flush=True)

np.save(f"{BASE}/icr_dna.npy", np.stack(dna))
np.save(f"{BASE}/icr_atac_WT.npy", np.stack(atac_wt))
np.save(f"{BASE}/icr_atac_KO.npy", np.stack(atac_ko))
for cond, store in [("WT", wgbswt), ("KO", wgbsko)]:
    arr = np.zeros((len(store), 2000, 2), dtype=np.float32)
    n = np.zeros(len(store), dtype=np.int32)
    for i, pairs in enumerate(store):
        n[i] = min(len(pairs), 2000)
        for j, (off, beta) in enumerate(pairs[:2000]):
            arr[i, j] = (off, beta)
    np.savez_compressed(f"{BASE}/icr_wgbs_{cond}.npz", arr=arr, n=n)
json.dump(meta, open(f"{BASE}/icr_meta.json", "w"), indent=2)
print("saved")
