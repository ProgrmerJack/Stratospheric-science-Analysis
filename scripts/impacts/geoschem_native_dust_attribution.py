"""Native-emission dust-source attribution for Dushanbe (genuine emission-tagged run).

Unlike the uniform-flux tracers (which give transport connectivity), here each
regional tracer is emitted with GEOS-Chem's OWN dust emission flux field, spatially
resolved (scripts/impacts/make_geoschem_native_dust_emissions.py). The normalised
near-surface tracer arrival at Dushanbe is therefore the emission-weighted dust-source
contribution the model produces -- a genuine native emission-tagged attribution, not a
scalar-weighted heuristic. The one remaining approximation is that the tracer is passive
(no dust size-dependent deposition), which is stated in the manuscript.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import netCDF4 as nc

BASE_DIR = Path(__file__).resolve().parents[2]
COMPACT = BASE_DIR / "Data" / "geoschem" / "tagged_tracers" / "tagged_tracers_native_20190705.nc"
OUT_TAB = BASE_DIR / "outputs" / "tables" / "impacts"
DUSHANBE_LAT, DUSHANBE_LON = 38.56, 68.86
PS_HPA = 878.40
TRACERS = [
    ("PASVARAL", "Aral-Caspian dust corridor"),
    ("PASVKKUM", "Karakum-Kyzylkum lowlands"),
    ("PASVIRAN", "Iran-Afghanistan plateau"),
    ("PASVTARM", "Tarim/Taklamakan sector"),
]


def main() -> None:
    d = nc.Dataset(str(COMPACT))
    lat = np.asarray(d["lat"][:], float); lon = np.asarray(d["lon"][:], float)
    hyam = np.asarray(d["hyam"][:], float); hybm = np.asarray(d["hybm"][:], float)
    if hyam.ndim == 2:
        hyam, hybm = hyam[0], hybm[0]
    if np.nanmax(hyam) > 2000:
        hyam = hyam / 100.0
    p_mid = hyam + hybm * PS_HPA
    z_km = 44330.0 * (1.0 - (p_mid / 1013.25) ** 0.1902632) / 1000.0
    near = np.where(z_km <= 2.0)[0]
    iy = int(np.argmin(np.abs(lat - DUSHANBE_LAT)))
    ix = int(np.argmin(np.abs(lon - DUSHANBE_LON)))

    arr = {}
    for spec, label in TRACERS:
        v = np.asarray(d[f"SpeciesConcVV_{spec}"][:], float)
        if v.ndim == 4:
            v = v[0]
        arr[label] = float(v[near, iy, ix].mean())
    d.close()
    tot = sum(arr.values())
    rows = [{"region": lab, "native_emission_attribution_pct": round(100 * arr[lab] / tot, 1)}
            for _, lab in TRACERS]

    import csv
    with open(OUT_TAB / "geoschem_native_dust_attribution.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["region", "native_emission_attribution_pct"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("=== GEOS-Chem NATIVE emission-tagged dust attribution at Dushanbe (July 2019) ===")
    for r in sorted(rows, key=lambda x: -x["native_emission_attribution_pct"]):
        print(f"  {r['region']:32s} {r['native_emission_attribution_pct']:5.1f}%")
    assert abs(sum(r["native_emission_attribution_pct"] for r in rows) - 100.0) < 0.2
    assert all(arr[lab] > 0 for _, lab in TRACERS), "all regions should reach Dushanbe"
    print("self-checks passed")


if __name__ == "__main__":
    main()
