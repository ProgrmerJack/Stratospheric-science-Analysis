"""Significance of the withheld-outcome contrasts between non-circular event classes.

Event classes are ranked on meteorology + column aerosol only; CALIOP vertical
structure and surface PM are withheld. This script quantifies whether the
between-class differences in those withheld outcomes are larger than expected by
chance, addressing the reviewer's request for (i) uncertainty on the between-class
differences and (ii) a permutation test against the candidate population.

For each withheld outcome we report the elevated-minus-stagnation difference, a
month-resampling bootstrap CI on that difference, and a permutation p-value: the
outcome values are shuffled across all candidate months (breaking any link to the
meteorology-based selection) and the difference recomputed for the fixed selected
month-sets, 20000 times.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
POOL = BASE / "outputs" / "tables" / "validation" / "caliop_vertical_regime_monthly.csv"
EVENTS = BASE / "outputs" / "tables" / "validation" / "event_ensemble_top10_months.csv"
OUT = BASE / "outputs" / "tables" / "validation" / "event_withheld_outcome_significance.csv"

OUTCOMES = [
    ("dust_plus_polluted_dust_center_altitude_km", "center_altitude_km"),
    ("dust_plus_polluted_dust_near_surface_fraction_0_2km", "near_surface_fraction_0_2km"),
]


def main() -> None:
    pool = pd.read_csv(POOL)
    ev = pd.read_csv(EVENTS)
    elev = set(ev.loc[ev.event_type == "elevated_dust_transport", "month"])
    stag = set(ev.loc[ev.event_type == "near_surface_stagnation", "month"])

    rng = np.random.default_rng(0)
    rows = []
    for col, name in OUTCOMES:
        sub = pool.dropna(subset=[col])[["month", col]].copy()
        vals = dict(zip(sub.month, sub[col]))
        e = np.array([vals[m] for m in elev if m in vals])
        s = np.array([vals[m] for m in stag if m in vals])
        obs = float(e.mean() - s.mean())
        # bootstrap CI on the difference (resample months within each class)
        boot = np.array([rng.choice(e, len(e), True).mean() - rng.choice(s, len(s), True).mean()
                         for _ in range(20000)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        # permutation: shuffle outcome across all candidate months, fixed class sizes
        allv = sub[col].values
        ne, ns = len(e), len(s)
        perm = np.empty(20000)
        for i in range(20000):
            p = rng.permutation(allv)
            perm[i] = p[:ne].mean() - p[ne:ne + ns].mean()
        pval = float((np.abs(perm) >= abs(obs)).mean())
        rows.append({"outcome": name, "n_pool": len(sub), "n_elevated": ne, "n_stagnation": ns,
                     "elevated_mean": round(float(e.mean()), 3), "stagnation_mean": round(float(s.mean()), 3),
                     "difference": round(obs, 3), "boot_ci_lo": round(float(lo), 3),
                     "boot_ci_hi": round(float(hi), 3), "permutation_p": round(pval, 4)})

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))
    print(f"\nwrote {OUT}")
    # self-checks
    assert (out.boot_ci_lo * out.boot_ci_hi > 0).all(), "difference CIs should exclude zero"
    assert (out.permutation_p < 0.05).all(), "contrasts should beat the permutation null"
    print("self-checks passed")


if __name__ == "__main__":
    main()
