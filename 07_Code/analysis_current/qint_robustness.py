"""Low-cost Q_int defence: exact permutation, leave-one-out and bootstrap on the 6 BLUEPRINT donors.

No new data; quantifies how fragile the 'Q_int tracks completion fidelity' claim is.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
d = json.loads(Path(r"F:\ChromaMethyl_data_20261119\02_processed\result_tables\quality.json").read_text())
donors = list(d["donors"])
q = np.array([d["donors"][x]["Q_int"] for x in donors], dtype=float)
delta = np.array([d["lodo_deltas"]["continuous"][x]["delta_spearman"] for x in donors], dtype=float)
rho, p_asym = spearmanr(q, delta)
n = len(q)
# exact two-sided permutation p for |rho|
perms = np.array([spearmanr(q, delta[np.array(ix)]).statistic for ix in itertools.permutations(range(n))])
p_exact = float(np.mean(np.abs(perms) >= abs(rho)))
# leave-one-out
loo = []
for i in range(n):
    keep = np.ones(n, bool); keep[i] = False
    loo.append({"dropped": donors[i], "rho": float(spearmanr(q[keep], delta[keep]).statistic),
                "n": int(keep.sum())})
# donor bootstrap
rng = np.random.default_rng(20261129)
boot = []
for _ in range(10000):
    ix = rng.integers(0, n, n)
    if len(np.unique(q[ix])) < 3:
        continue
    boot.append(spearmanr(q[ix], delta[ix]).statistic)
boot = np.array(boot)
# top3 vs bottom3
order = np.argsort(q)
low, high = order[:3], order[-3:]
diff = float(delta[high].mean() - delta[low].mean())
pool = np.concatenate([delta[low], delta[high]])
perm_diff = []
for c in itertools.combinations(range(6), 3):
    a = np.array(c); b = np.setdiff1d(np.arange(6), a)
    perm_diff.append(delta[b].mean() - delta[a].mean())
p_diff = float(np.mean(np.abs(perm_diff) >= abs(diff)))
out = {
    "n_donors": n,
    "Q_int": dict(zip(donors, q.tolist())),
    "delta_spearman": dict(zip(donors, delta.tolist())),
    "spearman_rho": float(rho), "p_asymptotic": float(p_asym), "p_exact_two_sided": p_exact,
    "leave_one_out": loo,
    "loo_rho_range": [float(min(x["rho"] for x in loo)), float(max(x["rho"] for x in loo))],
    "bootstrap_rho_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
    "top3_minus_bottom3_delta": diff,
    "top3_vs_bottom3_permutation_p": p_diff,
    "note": "6 BLUEPRINT myeloid donors only; exact permutation over 720 label assignments; bootstrap resamples donors. This is a sensitivity analysis, not an independent replication."
}
(ROOT / "analysis" / "qint_robustness.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
