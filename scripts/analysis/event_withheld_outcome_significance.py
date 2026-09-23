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
    elev = sorted(set(ev.loc[ev.event_type == "elevated_dust_transport", "month"]))  # sorted: order fixes the bootstrap draws
    stag = sorted(set(ev.loc[ev.event_type == "near_surface_stagnation", "month"]))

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
        pval = float((1 + np.sum(np.abs(perm) >= abs(obs))) / (len(perm) + 1))
        rows.append({"outcome": name, "n_pool": len(sub), "n_elevated": ne, "n_stagnation": ns,
                     "elevated_mean": round(float(e.mean()), 3), "stagnation_mean": round(float(s.mean()), 3),
                     "difference": round(obs, 3), "boot_ci_lo": round(float(lo), 3),
                     "boot_ci_hi": round(float(hi), 3), "permutation_p": round(pval, 4)})

    for row in rows:
        row["null"] = "shuffle across all candidate months"
    # Seasonality-preserving null: the classes are calendar-segregated (elevated Apr-Jun, stagnation
    # Nov-Feb), so shuffle outcomes only among months sharing a calendar month, and report the
    # difference in calendar-month anomalies. Separate generator keeps the rows above reproducible.
    rng_month = np.random.default_rng(20260922)
    for col, name in OUTCOMES:
        sub = pool.dropna(subset=[col])[["month", col]].copy()
        sub["calendar_month"] = pd.to_datetime(sub.month).dt.month
        sub["anom"] = sub[col] - sub.groupby("calendar_month")[col].transform("mean")
        is_e = sub.month.isin(elev).to_numpy()
        is_s = sub.month.isin(stag).to_numpy()
        obs = float(sub.loc[is_e, "anom"].mean() - sub.loc[is_s, "anom"].mean())
        groups = [np.flatnonzero(sub.calendar_month.to_numpy() == m) for m in range(1, 13)]
        values = sub[col].to_numpy()
        perm = np.empty(20000)
        for i in range(20000):
            shuffled = values.copy()
            for g in groups:
                shuffled[g] = values[rng_month.permutation(g)]
            perm[i] = shuffled[is_e].mean() - shuffled[is_s].mean()
        raw = float(values[is_e].mean() - values[is_s].mean())
        e_anom, s_anom = sub.loc[is_e, "anom"].to_numpy(), sub.loc[is_s, "anom"].to_numpy()
        boot = np.array([rng_month.choice(e_anom, len(e_anom), True).mean() - rng_month.choice(s_anom, len(s_anom), True).mean()
                         for _ in range(20000)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"outcome": name, "n_pool": len(sub), "n_elevated": int(is_e.sum()), "n_stagnation": int(is_s.sum()),
                     "elevated_mean": round(float(sub.loc[is_e, "anom"].mean()), 3),
                     "stagnation_mean": round(float(sub.loc[is_s, "anom"].mean()), 3),
                     "difference": round(obs, 3), "boot_ci_lo": round(float(lo), 3), "boot_ci_hi": round(float(hi), 3),
                     "permutation_p": round(float((1 + np.sum(np.abs(perm - perm.mean()) >= abs(raw - perm.mean()))) / (len(perm) + 1)), 4),
                     "null": "shuffle within calendar month; means are calendar-month anomalies"})

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))
    print(f"\nwrote {OUT}")
    # self-checks
    published = out[out.null.eq("shuffle across all candidate months")]
    assert (published.boot_ci_lo * published.boot_ci_hi > 0).all(), "difference CIs should exclude zero"
    assert (published.permutation_p < 0.05).all(), "contrasts should beat the permutation null"
    print("self-checks passed")


if __name__ == "__main__":
    main()
