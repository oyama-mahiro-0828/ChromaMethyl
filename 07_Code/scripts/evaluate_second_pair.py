"""Gate and evaluate the granulocyte-minus-monocyte second external pair."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/root/rivermind-data/melody/experiments")
PRED = ROOT / "second_pair_predictions.csv"
OBS = ROOT / "observed_gran_minus_mono.csv"
EXISTING = Path("/root/rivermind-data/melody/experiments/GSE166844_chr10_allEPIC_predictions.csv")
OUT_JSON = ROOT / "second_pair_eval.json"
OUT_DONOR = ROOT / "second_pair_per_donor.csv"
OUT_MERGE = ROOT / "second_pair_merged.csv"
GATE = 1e-4
N_BOOT = 2000


def metrics(y, p):
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) < 3:
        return {"n": int(len(y)), "spearman": float("nan"),
                "direction": float("nan"), "mae": float("nan")}
    return {
        "n": int(len(y)),
        "spearman": float(spearmanr(p, y).statistic),
        "direction": float(np.mean(np.sign(p) == np.sign(y))),
        "mae": float(np.mean(np.abs(p - y))),
    }


def main():
    pred = pd.read_csv(PRED)
    obs = pd.read_csv(OBS)
    donor_cols = [c for c in obs.columns if c.startswith("donor_")]
    obs_small = obs[["probe_id", "pos0"] + donor_cols].copy()
    m = obs_small.merge(
        pred[["probe_id", "pred_m3_gran", "pred_m3_mono", "pred_m0_gran", "pred_m0_mono"]],
        on="probe_id", how="inner",
    )
    print("merged", len(m), "of obs", len(obs), "pred", len(pred), flush=True)
    m["pred_m3"] = m.pred_m3_gran - m.pred_m3_mono
    m["pred_m0"] = m.pred_m0_gran - m.pred_m0_mono
    m["block"] = (m.pos0 // 1_000_000).astype(int)

    # Positive-control gate against the existing B/mono predictions.
    gate = {"threshold": GATE, "n": 0, "max_abs_diff": {}}
    if EXISTING.exists():
        old = pd.read_csv(EXISTING)
        g = pred.merge(old, on="probe_id", suffixes=("_new", "_old"))
        gate["n"] = int(len(g))
        for c in ["pred_m3_b", "pred_m3_m", "pred_m0_b", "pred_m0_m"]:
            d = (g[c + "_new"] - g[c + "_old"]).abs()
            gate["max_abs_diff"][c] = float(d.max())
        gate["passed"] = bool(gate["n"] >= 38000 and max(gate["max_abs_diff"].values()) < GATE)
    else:
        gate["passed"] = False
        gate["error"] = "existing predictions missing"

    rows = []
    for d in donor_cols:
        yy = m[d].to_numpy(float)
        r3 = metrics(yy, m.pred_m3.to_numpy(float))
        r0 = metrics(yy, m.pred_m0.to_numpy(float))
        rows.append({
            "donor": d, "n": r3["n"],
            "M3_spearman": r3["spearman"], "M0_spearman": r0["spearman"],
            "M3_direction": r3["direction"], "M0_direction": r0["direction"],
            "M3_mae": r3["mae"], "M0_mae": r0["mae"],
            "delta_spearman": r3["spearman"] - r0["spearman"],
        })
    per_donor = pd.DataFrame(rows)
    per_donor.to_csv(OUT_DONOR, index=False)

    # Paired bootstrap: donors and 1-Mb blocks.
    rng = np.random.default_rng(20261112)
    donor_idx = np.arange(len(donor_cols))
    block_values = m.block.to_numpy()
    blocks = np.unique(block_values)
    block_to_idx = {b: np.where(block_values == b)[0] for b in blocks}
    obs_mat = m[donor_cols].to_numpy(float)
    p3 = m.pred_m3.to_numpy(float)
    p0 = m.pred_m0.to_numpy(float)
    boot = []
    for _ in range(N_BOOT):
        ds = rng.choice(donor_idx, size=len(donor_idx), replace=True)
        bs = rng.choice(blocks, size=len(blocks), replace=True)
        idx = np.concatenate([block_to_idx[b] for b in bs])
        y = obs_mat[np.ix_(idx, ds)].reshape(-1)
        y3 = p3[idx][:, None].repeat(len(ds), 1).reshape(-1)
        y0 = p0[idx][:, None].repeat(len(ds), 1).reshape(-1)
        r3 = metrics(y, y3)["spearman"]
        r0 = metrics(y, y0)["spearman"]
        boot.append(r3 - r0)
    boot = np.asarray(boot, float)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])

    summary = {
        "format": "gse166844_gran_minus_mono_v1",
        "pair": "Granulocytes - Monocytes",
        "donors": len(donor_cols),
        "probes": int(len(m)),
        "gate": gate,
        "M3": {
            "mean_spearman": float(per_donor.M3_spearman.mean()),
            "mean_direction": float(per_donor.M3_direction.mean()),
            "mean_mae": float(per_donor.M3_mae.mean()),
        },
        "M0": {
            "mean_spearman": float(per_donor.M0_spearman.mean()),
            "mean_direction": float(per_donor.M0_direction.mean()),
            "mean_mae": float(per_donor.M0_mae.mean()),
        },
        "delta_spearman": float(per_donor.delta_spearman.mean()),
        "delta_ci95": [float(lo), float(hi)],
        "donors_positive_delta": int((per_donor.delta_spearman > 0).sum()),
        "bootstrap": {"n": N_BOOT, "unit": "donor + 1-Mb block"},
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    m.to_csv(OUT_MERGE, index=False)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
