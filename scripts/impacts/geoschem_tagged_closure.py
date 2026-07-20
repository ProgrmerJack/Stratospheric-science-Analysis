"""Tagged-source closure diagnostic for the GEOS-Chem source attribution.

A fifth passive tracer (PASVREST) is emitted with GEOS-Chem's dust emission flux from
the study domain OUTSIDE the four source boxes. The near-surface arrival at Dushanbe of
the four boxes versus the rest quantifies how much of the modelled near-surface dust the
four predefined regions capture -- the closure the source-attribution claim rests on.
Reads the compact repo extract (portable, Windows Python).
"""
from __future__ import annotations

from pathlib import Path
import csv

import numpy as np
import netCDF4 as nc

BASE = Path(__file__).resolve().parents[2]
FILE = BASE / "Data" / "geoschem" / "tagged_tracers" / "tagged_tracers_closure_20190705.nc"
OUT = BASE / "outputs" / "tables" / "impacts" / "geoschem_tagged_closure.csv"
PS_HPA = 878.40
BOX = ["PASVARAL", "PASVKKUM", "PASVIRAN", "PASVTARM"]


def main() -> None:
    d = nc.Dataset(str(FILE))
    lat = np.asarray(d["lat"][:], float); lon = np.asarray(d["lon"][:], float)
    hyam = np.asarray(d["hyam"][:], float); hybm = np.asarray(d["hybm"][:], float)
    if hyam.ndim == 2:
        hyam, hybm = hyam[0], hybm[0]
    if np.nanmax(hyam) > 2000:
        hyam = hyam / 100.0
    z = 44330.0 * (1.0 - ((hyam + hybm * PS_HPA) / 1013.25) ** 0.1902632) / 1000.0
    near = np.where(z <= 2.0)[0]
    iy = int(np.argmin(np.abs(lat - 38.56))); ix = int(np.argmin(np.abs(lon - 68.86)))

    def arr(s):
        v = np.asarray(d[f"SpeciesConcVV_{s}"][:], float)
        if v.ndim == 4:
            v = v[0]
        return float(v[near, iy, ix].mean())

    box_sum = sum(arr(s) for s in BOX)
    rest = arr("PASVREST")
    d.close()
    tot = box_sum + rest
    box_pct = 100 * box_sum / tot
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["component", "near_surface_vv", "share_pct"])
        w.writerow(["four_source_boxes", box_sum, round(box_pct, 1)])
        w.writerow(["rest_of_domain", rest, round(100 - box_pct, 1)])
    print("=== Tagged-source closure at Dushanbe (near-surface, July 2019) ===")
    print(f"  four source boxes: {box_pct:.1f}%")
    print(f"  rest of domain   : {100 - box_pct:.1f}%")
    assert box_pct > 90, "four boxes should capture the great majority of tagged dust"
    print("self-check passed")


if __name__ == "__main__":
    main()
