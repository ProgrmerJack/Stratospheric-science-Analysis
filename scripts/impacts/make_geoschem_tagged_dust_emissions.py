"""Build HEMCO emission masks for the GEOS-Chem source-tagged dust experiment.

Emits a uniform per-area passive-tracer flux over each of the four Central Asian
arid dust-source regions used by the HYSPLIT ensemble source attribution, so the
independent Eulerian (GEOS-Chem) and Lagrangian (HYSPLIT) source attributions use
identical region boxes and are directly comparable. Each region gets its own
COARDS/CF-compliant netCDF file with an EMIS(time, lat, lon) field in kg m-2 s-1,
nonzero only inside that region, on a 0.5 deg global grid (HEMCO regrids to 4x5).

Regions and box logic are copied verbatim from
scripts/trajectories/hysplit_ensemble_source_attribution.py::source_region so a
grid cell is assigned to the first matching region (no double counting).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

BASE_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = BASE_DIR / "Data" / "geoschem" / "tagged_tracers"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FLUX = 1.0e-9  # kg m-2 s-1, uniform in-region; absolute value cancels in normalised attribution

# (tracer species name, region label, box test) — order == source_region priority
REGIONS = [
    ("PASVARAL", "Aral-Caspian dust corridor",   lambda la, lo: 58 <= lo <= 70 and 42 <= la <= 48),
    ("PASVKKUM", "Karakum-Kyzylkum lowlands",     lambda la, lo: 55 <= lo <= 68 and 35 <= la < 42),
    ("PASVIRAN", "Iran-Afghanistan plateau",      lambda la, lo: 60 <= lo <= 75 and 25 <= la < 35),
    ("PASVTARM", "Tarim/Taklamakan sector",       lambda la, lo: 75 <= lo <= 90 and 35 <= la <= 45),
]


def region_index(la: float, lo: float) -> int:
    """First matching region (priority order) or -1."""
    for i, (_, _, test) in enumerate(REGIONS):
        if test(la, lo):
            return i
    return -1


def main() -> None:
    lon = np.arange(-180.0, 180.0, 0.5) + 0.25   # cell centres, 720 pts
    lat = np.arange(-90.0, 90.0, 0.5) + 0.25     # 360 pts
    LO, LA = np.meshgrid(lon, lat)               # (lat, lon)

    # assign every cell to at most one region
    assign = np.full(LA.shape, -1, dtype=int)
    for j in range(LA.shape[0]):
        for i in range(LA.shape[1]):
            assign[j, i] = region_index(LA[j, i], LO[j, i])

    time = np.array([0.0])  # hours since ref; single constant record (HEMCO cycle flag "C")
    written = []
    for k, (spec, label, _) in enumerate(REGIONS):
        emis = np.where(assign == k, FLUX, 0.0)[None, :, :].astype("float32")
        ncells = int((assign == k).sum())
        ds = xr.Dataset(
            {"EMIS": (("time", "lat", "lon"), emis,
                      {"units": "kg/m2/s", "long_name": f"tagged dust-source flux: {label}"})},
            coords={
                "time": ("time", time, {"units": "hours since 2019-01-01 00:00:00",
                                         "calendar": "standard", "axis": "T"}),
                "lat": ("lat", lat.astype("float64"), {"units": "degrees_north", "axis": "Y", "long_name": "latitude"}),
                "lon": ("lon", lon.astype("float64"), {"units": "degrees_east", "axis": "X", "long_name": "longitude"}),
            },
            attrs={"title": "GEOS-Chem source-tagged dust emission mask", "conventions": "COARDS"},
        )
        f = OUT_DIR / f"emis_{spec}.nc"
        ds.to_netcdf(f, format="NETCDF4_CLASSIC",
                     encoding={"EMIS": {"_FillValue": None}, "time": {"_FillValue": None},
                               "lat": {"_FillValue": None}, "lon": {"_FillValue": None}})
        written.append((spec, label, ncells, f.name))

    print("=== tagged dust-source emission masks (0.5 deg, kg/m2/s) ===")
    for spec, label, ncells, name in written:
        print(f"  {spec:9s} {label:32s} cells={ncells:5d} -> {name}")
    # self-checks
    assert all(n > 0 for _, _, n, _ in written), "every region must have grid cells"
    assert len(written) == 4
    # regions must be disjoint (priority assignment) -> total tagged cells == sum
    total = int((assign >= 0).sum())
    assert total == sum(n for _, _, n, _ in written), "regions overlap"
    print(f"total tagged cells: {total} (disjoint OK)")


if __name__ == "__main__":
    main()
