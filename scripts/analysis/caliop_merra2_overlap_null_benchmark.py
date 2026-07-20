"""Null-model benchmark for the CALIOP-MERRA-2 vertical-overlap score.

The histogram-intersection overlap between normalised CALIOP dust-plus-polluted-dust
occurrence and normalised MERRA-2 3D dust burden (4 altitude bins) is high (~0.91),
but a raw overlap is uninformative without a reference. This script benchmarks the
matched-month overlap against three nulls, per the reviewer's request:
  (1) shuffled-month pairing (random CALIOP month vs random MERRA-2 month),
  (2) a trivial all-near-surface (0-2 km) profile,
  (3) the CALIOP climatological-mean profile,
so the interpretation is quantified rather than asserted.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
MONTHLY = BASE / "outputs" / "tables" / "validation" / "caliop_vertical_regime_monthly.csv"
OUT = BASE / "outputs" / "tables" / "validation" / "caliop_merra2_overlap_null_benchmark.csv"
ORDER = ["0_2km", "2_5km", "5_10km", "10_15km"]


def _order(cols):
    return sorted(cols, key=lambda c: ORDER.index([o for o in ORDER if o in c][0]))


def intersection(a, b):
    return np.minimum(a, b).sum(1)


def main() -> None:
    d = pd.read_csv(MONTHLY)
    cal = _order([c for c in d.columns if "dust_plus_polluted_dust_normalized_fraction_" in c])
    mer = _order([c for c in d.columns if "merra2_3d_dust_fraction_0_15norm_" in c])
    sub = d.dropna(subset=cal + mer).copy()
    C = sub[cal].values.astype(float); M = sub[mer].values.astype(float)
    C = C / C.sum(1, keepdims=True); M = M / M.sum(1, keepdims=True)
    n = len(sub)

    cal = sub["month"].astype(str).str[5:7].values  # calendar month "01".."12"

    real = float(intersection(C, M).mean())
    rng = np.random.default_rng(0)
    # (a) UNRESTRICTED shuffle -- destroys seasonality, so it conflates seasonal + anomaly skill
    sh = np.array([intersection(C, M[rng.permutation(n)]).mean() for _ in range(5000)])
    # (b) SEASONALITY-PRESERVING shuffle -- permute MERRA-2 only WITHIN the same calendar month,
    #     so any excess of the real match over this null is genuine month-specific (anomaly) skill
    idx_by_cal = {c: np.where(cal == c)[0] for c in np.unique(cal)}
    def within_month_perm():
        p = np.arange(n)
        for c, ii in idx_by_cal.items():
            if len(ii) > 1:
                p[ii] = rng.permutation(ii)
        return p
    shm = np.array([intersection(C, M[within_month_perm()]).mean() for _ in range(5000)])
    # (c) LEAVE-ONE-YEAR-OUT calendar-month climatology: the reference for each target
    #     month excludes that month's own year, so the observed profile never contributes
    #     to its own benchmark.
    year = sub["month"].astype(str).str[:4].values
    Cclim = np.empty_like(C)
    for i in range(n):
        peers = (cal == cal[i]) & (year != year[i])
        Cclim[i] = C[peers].mean(0) if peers.any() else C[cal == cal[i]].mean(0)
    clim_match = float(intersection(C, Cclim).mean())  # CALIOP month vs LOYO calendar-month climatology
    Mvs_clim = float(intersection(Cclim, M).mean())     # MERRA-2 month vs LOYO CALIOP climatology
    triv = np.zeros((1, 4)); triv[0, 0] = 1.0
    trivial = float(intersection(C, np.repeat(triv, n, 0)).mean())

    rows = [
        {"benchmark": "matched_month_real", "overlap": round(real, 3), "ci_lo": np.nan, "ci_hi": np.nan,
         "note": "MERRA-2 month vs same CALIOP month"},
        {"benchmark": "unrestricted_shuffle_null", "overlap": round(float(sh.mean()), 3),
         "ci_lo": round(float(np.percentile(sh, 2.5)), 3), "ci_hi": round(float(np.percentile(sh, 97.5)), 3),
         "note": f"random pairing (destroys seasonality); P(null>=real)={np.mean(sh >= real):.4f}"},
        {"benchmark": "within_calendar_month_shuffle_null", "overlap": round(float(shm.mean()), 3),
         "ci_lo": round(float(np.percentile(shm, 2.5)), 3), "ci_hi": round(float(np.percentile(shm, 97.5)), 3),
         "note": f"seasonality-preserving; P(null>=real)={np.mean(shm >= real):.4f}"},
        {"benchmark": "caliop_calendar_month_climatology", "overlap": round(clim_match, 3), "ci_lo": np.nan, "ci_hi": np.nan,
         "note": "CALIOP month vs its own calendar-month climatology (seasonal reference)"},
        {"benchmark": "merra2_vs_caliop_month_climatology", "overlap": round(Mvs_clim, 3), "ci_lo": np.nan, "ci_hi": np.nan,
         "note": "MERRA-2 month vs CALIOP calendar-month climatology"},
        {"benchmark": "trivial_all_0_2km", "overlap": round(trivial, 3), "ci_lo": np.nan, "ci_hi": np.nan,
         "note": "all mass in lowest bin (structural floor)"},
    ]
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))
    print(f"\nwrote {OUT}")

    # interpretation: does MERRA-2 add month-specific skill beyond seasonality?
    p_within = float(np.mean(shm >= real))
    print(f"\nP(within-calendar-month shuffle >= real) = {p_within:.3f}")
    print("matched %.3f vs within-month-shuffle %.3f vs CALIOP calendar-climatology %.3f"
          % (real, shm.mean(), clim_match))
    verdict = ("month-specific skill beyond seasonality" if p_within < 0.05
               else "NO demonstrated month-specific skill beyond seasonality")
    print("VERDICT:", verdict)

    # self-checks
    assert real > trivial, "matched overlap must beat the trivial near-surface floor"
    assert real > sh.mean(), "matched overlap must beat the unrestricted shuffle"
    print("self-checks passed")


if __name__ == "__main__":
    main()
