"""Low-cost revision ammo: few-anchor target-platform calibration on AML WGBS.

For each donor, fit affine or empirical quantile calibrators on k target CpGs
(anchor set) and evaluate MAE on the held-out CpGs. This asks the reviewer-facing
question: if only a small target-platform truth set is available, how much of the
absolute-beta error can be removed without retraining?

Input : analysis/calib_gse152136_percpG.npz
Output: analysis/few_anchor_calibration.json / .csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
Z = np.load(ROOT / "analysis" / "calib_gse152136_percpG.npz", allow_pickle=True)
DONORS = [k.split("_")[1] for k in Z.files if k.startswith("pred_")]
KS = [16, 64, 256, 1024]
SEEDS = list(range(20))
GRID = np.linspace(0, 1, 101)


def _mae(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.mean(np.abs(a[ok] - b[ok]))), int(ok.sum())


def _affine(anchor_p, anchor_y, p):
    coef = np.polyfit(anchor_p, anchor_y, 1)
    return np.clip(coef[0] * p + coef[1], 0, 1)


def _quantile(anchor_p, anchor_y, p):
    qp = np.quantile(anchor_p, GRID)
    qy = np.quantile(anchor_y, GRID)
    order = np.argsort(qp)
    qp, qy = qp[order], qy[order]
    # collapse duplicate prediction quantiles
    qp, idx = np.unique(qp, return_index=True)
    qy = qy[idx]
    if len(qp) < 3:
        return _affine(anchor_p, anchor_y, p)
    return np.clip(np.interp(p, qp, qy), 0, 1)


rows = []
for donor in DONORS:
    pred = Z[f"pred_{donor}"].astype(np.float64)
    truth = Z[f"truth_{donor}"].astype(np.float64)
    ok = np.isfinite(pred) & np.isfinite(truth)
    pred, truth = pred[ok], truth[ok]
    rng = np.random.default_rng(20261129)
    for k in KS:
        for seed in SEEDS:
            rng = np.random.default_rng(20261129 + seed)
            idx = rng.choice(len(pred), size=min(k, len(pred)), replace=False)
            test = np.ones(len(pred), dtype=bool)
            test[idx] = False
            ap, ay = pred[idx], truth[idx]
            raw, n = _mae(pred[test], truth[test])
            aff, _ = _mae(_affine(ap, ay, pred[test]), truth[test])
            qm, _ = _mae(_quantile(ap, ay, pred[test]), truth[test])
            rows.append({"donor": donor, "k_anchor": k, "seed": seed, "n_test": n,
                         "raw_mae": raw, "affine_mae": aff, "quantile_mae": qm,
                         "d_affine": aff - raw, "d_quantile": qm - raw})

df = pd.DataFrame(rows)
df.to_csv(ROOT / "analysis" / "few_anchor_calibration.csv", index=False)
summary = {}
for k, g in df.groupby("k_anchor"):
    summary[str(k)] = {
        "n_runs": int(len(g)),
        "raw_mae_mean": float(g.raw_mae.mean()),
        "affine_mae_mean": float(g.affine_mae.mean()),
        "quantile_mae_mean": float(g.quantile_mae.mean()),
        "d_affine_mean": float(g.d_affine.mean()),
        "d_affine_ci95": [float(g.d_affine.quantile(0.025)), float(g.d_affine.quantile(0.975))],
        "d_quantile_mean": float(g.d_quantile.mean()),
        "d_quantile_ci95": [float(g.d_quantile.quantile(0.025)), float(g.d_quantile.quantile(0.975))],
        "affine_worse_frac": float((g.d_affine > 0).mean()),
        "quantile_improved_frac": float((g.d_quantile < 0).mean()),
    }
out = {"input": "analysis/calib_gse152136_percpG.npz", "donors": len(DONORS),
       "ks": KS, "seeds": len(SEEDS), "summary": summary,
       "note": "Anchors are random target-platform CpGs; calibrators are fit on anchors only and evaluated on held-out CpGs. No model retraining."}
(ROOT / "analysis" / "few_anchor_calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
