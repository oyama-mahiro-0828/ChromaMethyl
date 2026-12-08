import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(r"D:\Users\user\Documents\deepseek-harness\default-workspace\melody")
OUT = ROOT / "analysis/two_axis_20261113"
OUT.mkdir(exist_ok=True)
m0 = np.load(ROOT / "analysis/chr89_pred_39.npz")
dump = np.load(ROOT / "analysis/melody_chr89_dump.npz")
windows = json.loads((ROOT / "analysis/chr89_windows.json").read_text())
tracks = [str(x) for x in m0["tracks"]]
print("m0", m0["chrom"].shape, "dump tracks", len(dump["tracks"]), "windows", len(windows))

chrom = m0["chrom"].astype(str)
pos = m0["pos"].astype(np.int64)
n_sites = len(pos)
site_id = np.full(n_sites, -1, dtype=np.int32)
# map each M0 row to its window
for wi, w in enumerate(windows):
    sel = (chrom == w["chrom"]) & (pos >= w["start"]) & (pos < w["end"])
    idx = np.flatnonzero(sel)
    site_id[idx] = wi
print("unmapped", int((site_id < 0).sum()))
# site-level arrays
Y = np.full((n_sites, len(tracks)), np.nan, dtype=np.float32)
P0 = np.full_like(Y, np.nan)
P3 = np.full_like(Y, np.nan)
PM = np.full_like(Y, np.nan)
P0[:] = m0["pred_m0"]
P3[:] = m0["pred_m3"]
# dump track order
dump_tracks = [str(x) for x in dump["tracks"]]
assert dump_tracks == tracks, (dump_tracks[:3], tracks[:3])
for ti, name in enumerate(tracks):
    w = dump[f"w_{ti}"].astype(np.int32)
    x = dump[f"x_{ti}"].astype(np.int32)
    y = dump[f"y_{ti}"].astype(np.float32)
    p = dump[f"p_{ti}"].astype(np.float32)
    for wi in range(len(windows)):
        rows = np.flatnonzero(w == wi)
        if rows.size == 0:
            continue
        # M0 rows for this window, sorted by position
        mrows = np.flatnonzero(site_id == wi)
        if mrows.size == 0:
            continue
        x_m = (pos[mrows] - windows[wi]["start"]).astype(np.int32)
        order = np.argsort(x_m)
        x_m = x_m[order]
        mrows = mrows[order]
        # map dump x to site
        j = np.searchsorted(x_m, x[rows])
        ok = (j < len(x_m)) & (x_m[np.clip(j, 0, len(x_m) - 1)] == x[rows])
        if not ok.all():
            # tolerate a few; report
            pass
        site = mrows[np.clip(j[ok], 0, len(mrows) - 1)]
        Y[site, ti] = y[rows][ok]
        PM[site, ti] = p[rows][ok]
print("filled Y", np.isfinite(Y).sum(), "of", Y.size)

# mean component per site; contrast residual per track
ym = np.nanmean(Y, axis=1)
pm0 = np.nanmean(P0, axis=1)
pm3 = np.nanmean(P3, axis=1)
pmm = np.nanmean(PM, axis=1)
ok_site = np.isfinite(ym) & np.isfinite(pm0) & np.isfinite(pm3) & np.isfinite(pmm)
print("sites with all models", int(ok_site.sum()))

def sp(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok]).statistic), int(ok.sum())

res = {}
for label, pm in [("M0", pm0), ("M3", pm3), ("Melody", pmm)]:
    mean_sp, mean_n = sp(pm, ym)
    # contrast pooled
    yc = (Y - ym[:, None]).ravel()
    pc = ({"M0": P0, "M3": P3, "Melody": PM}[label] - pm[:, None]).ravel()
    con_sp, con_n = sp(pc, yc)
    # per-track contrast macro
    vals = []
    for ti in range(Y.shape[1]):
        ok = np.isfinite(Y[:, ti]) & np.isfinite(pm) & np.isfinite(P0[:, ti])
        # use only sites with model mean finite
        yy = Y[:, ti] - ym
        pp = {"M0": P0, "M3": P3, "Melody": PM}[label][:, ti] - pm
        if np.isfinite(yy).sum() > 10:
            s, _ = sp(pp, yy)
            vals.append(s)
    res[label] = {
        "mean_spearman": mean_sp, "mean_n": mean_n,
        "contrast_spearman_pooled": con_sp, "contrast_n": con_n,
        "contrast_spearman_macro_tracks": float(np.nanmean(vals)),
        "tracks_used": len(vals),
        "mean_mae": float(np.nanmean(np.abs(pm - ym))),
    }
(OUT / "two_axis.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
np.savez_compressed(OUT / "two_axis_arrays.npz", Y=Y, P0=P0, P3=P3, PM=PM, tracks=np.array(tracks))
