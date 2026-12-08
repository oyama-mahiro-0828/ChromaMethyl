from pathlib import Path
import json
import numpy as np

ROOT = Path("/root/rivermind-data/melody/assets/extra")
OUT = Path("/root/rivermind-data/melody/assets_compact")
OUT.mkdir(exist_ok=True)
marks = ["atac_100bp", "histone_100bp_filled", "histone_H3K4me1_filled", "histone_H3K27me3_filled"]
for name in marks:
    s = np.load(ROOT / (name + ".npy"), mmap_mode="r")
    meta = json.loads((ROOT / (name + ".json")).read_text())
    o = meta["offsets"]
    n8 = o["chr9"] - o["chr8"]
    n9 = o["chr10"] - o["chr9"]
    arr = np.concatenate([np.asarray(s[:, o["chr8"]:o["chr8"]+n8]),
                          np.asarray(s[:, o["chr9"]:o["chr9"]+n9])], axis=1)
    np.save(OUT / (name + ".npy"), arr)
    newmeta = dict(meta)
    newmeta["chroms"] = ["chr8", "chr9"]
    newmeta["offsets"] = {"chr8": 0, "chr9": int(n8)}
    newmeta["total_bins"] = int(n8 + n9)
    (OUT / (name + ".json")).write_text(json.dumps(newmeta, indent=2))
    print(name, arr.shape, arr.nbytes)
