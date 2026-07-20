"""Instrument-independence check: reclassify event months using NO CALIOP input.

The main event classifier ranks on meteorology and column aerosol, but its dust term
uses the CALIOP-typed dust AOD, so selection and the withheld vertical outcome share the
CALIOP product family. This script re-ranks the classes using strictly non-CALIOP dust
and aerosol variables---MERRA-2 dust extinction and AERONET coarse-mode AOD in place of
CALIOP-typed dust AOD, with ERA5 meteorology and IGRA stability---and then tests whether
the withheld CALIOP vertical separation (center altitude, near-surface fraction) survives.
If it does, the vertical-regime distinction is independent of the CALIOP product entirely.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
POOL = BASE / "outputs" / "tables" / "validation" / "caliop_vertical_regime_monthly.csv"
OUT = BASE / "outputs" / "tables" / "validation" / "event_no_caliop_sensitivity.csv"
CENTER = "dust_plus_polluted_dust_center_altitude_km"
NSFRAC = "dust_plus_polluted_dust_near_surface_fraction_0_2km"


def pct(s):
    return s.rank(pct=True)


def main() -> None:
    d = pd.read_csv(POOL)
    # NO-CALIOP dust term: MERRA-2 dust extinction + AERONET coarse-mode AOD
    dust = d["regional_DUEXTTAU"].fillna(d["regional_DUEXTTAU"].median())
    coarse = d.get("aeronet_regional_coarse_aod_500")
    if coarse is None:
        coarse = d["Coarse_Mode_AOD_500nm[tau_c]"]
    coarse = coarse.fillna(coarse.median())
    blh = d["era5_dushanbe_blh_m"].fillna(d["era5_dushanbe_blh_m"].median())
    wind = d["era5_dushanbe_wind10_ms"].fillna(d["era5_dushanbe_wind10_ms"].median())
    theta = d["theta_gradient_med"].fillna(d["theta_gradient_med"].median())
    ff = d["FineModeFraction_500nm[eta]"].fillna(d["FineModeFraction_500nm[eta]"].median())

    elevated = (pct(dust) + pct(coarse) + pct(blh) + pct(wind)) / 4.0
    stagnation = (pct(theta) + pct(-blh) + pct(ff) + pct(-wind)) / 4.0

    d = d.assign(elev_score=elevated, stag_score=stagnation)
    top_e = d.nlargest(10, "elev_score")
    top_s = d.nlargest(10, "stag_score")
    # remove overlap (a month can't be both extremes); keep in its stronger class
    both = set(top_e["month"]) & set(top_s["month"])
    top_e = top_e[~top_e["month"].isin(both) | (top_e["elev_score"] >= top_e["stag_score"])]
    top_s = top_s[~top_s["month"].isin(both) | (top_s["stag_score"] > top_s["elev_score"])]

    rng = np.random.default_rng(0)
    rows = []
    for col, name in [(CENTER, "center_altitude_km"), (NSFRAC, "near_surface_fraction_0_2km")]:
        e = top_e[col].dropna().values
        s = top_s[col].dropna().values
        diff = float(e.mean() - s.mean())
        pool = d[col].dropna().values
        ne, ns = len(e), len(s)
        perm = np.array([(lambda p: p[:ne].mean() - p[ne:ne + ns].mean())(rng.permutation(pool)) for _ in range(20000)])
        rows.append({"outcome": name, "n_elevated": ne, "n_stagnation": ns,
                     "elevated_mean": round(float(e.mean()), 3), "stagnation_mean": round(float(s.mean()), 3),
                     "difference": round(diff, 3), "permutation_p": round(float((np.abs(perm) >= abs(diff)).mean()), 4)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print("=== Event classes ranked with NO CALIOP input; withheld CALIOP outcomes ===")
    print(out.to_string(index=False))
    assert out.loc[0, "difference"] > 0.3, "center-altitude separation should survive without CALIOP selection"
    assert (out["permutation_p"] < 0.05).all(), "separation should beat the permutation null"
    print("\nself-checks passed: CALIOP vertical separation survives non-CALIOP classification")


if __name__ == "__main__":
    main()
