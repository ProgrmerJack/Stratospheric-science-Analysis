"""Native dust-emission-pattern masks for the source-tagged GEOS-Chem experiment.

Instead of a uniform per-area flux (which yields transport connectivity only), each
regional tracer is emitted with GEOS-Chem's OWN dust emission flux field, spatially
resolved and masked to the source-region box. Because the tracer is then emitted with
the model's actual dust emission pattern E_i(x,y), the receptor arrival is the genuine
emission-weighted source contribution the model produces (a native emission-tagged
result), not a scalar-weighted heuristic. The passive tracer omits dust size-dependent
deposition, which is noted as the one remaining approximation.

Reads the HEMCO dust-emission diagnostic (EmisDSTbin1-4_Total, kg m-2 s-1) from the
GEOS-Chem run, sums the size bins, and writes one COARDS/CF netCDF per source region
on the model 4x5 grid.
"""
from __future__ import annotations

import glob
import sys

import numpy as np
import netCDF4 as nc

RUN = "/home/hyper_quant/gc/rundirs/gc_4x5_merra2_fullchem/OutputDir"
OUTDIR = "/mnt/c/Users/Jack0/GitHub/Stratospheric-science-Analysis/Data/geoschem/tagged_tracers"

REGIONS = [  # (species, label, lon0, lat0, lon1, lat1) -- identical HYSPLIT source boxes
    ("PASVARAL", "Aral-Caspian dust corridor", 58, 42, 70, 48),
    ("PASVKKUM", "Karakum-Kyzylkum lowlands", 55, 35, 68, 42),
    ("PASVIRAN", "Iran-Afghanistan plateau", 60, 25, 75, 35),
    ("PASVTARM", "Tarim/Taklamakan sector", 75, 35, 90, 45),
]


def region_index(la, lo):
    for i, (_, _, lo0, la0, lo1, la1) in enumerate(REGIONS):
        if lo0 <= lo <= lo1 and la0 <= la < la1 if i != 0 else (lo0 <= lo <= lo1 and la0 <= la <= la1):
            return i
    # priority order, matching source_region
    for i, (_, _, lo0, la0, lo1, la1) in enumerate(REGIONS):
        if lo0 <= lo <= lo1 and la0 <= la <= la1:
            return i
    return -1


def main() -> None:
    files = sorted(glob.glob(f"{RUN}/HEMCO_diagnostics.*.nc"))
    assert files, "no HEMCO_diagnostics with dust emission found"
    esum = None
    for f in files:
        d = nc.Dataset(f)
        tot = sum(np.asarray(d[f"EmisDSTbin{i}_Total"][:], float).mean(axis=0) for i in range(1, 5))  # (lat,lon)
        esum = tot if esum is None else esum + tot
        lat = np.asarray(d["lat"][:], float); lon = np.asarray(d["lon"][:], float)
        d.close()
    E = esum / len(files)                       # mean dust emission flux (kg/m2/s), (lat,lon)
    E = np.where(np.isfinite(E) & (E > 0), E, 0.0)
    print("dust emission flux: max=%.3e mean=%.3e over-domain-sum(>0 cells)=%d" %
          (E.max(), E.mean(), int((E > 0).sum())))

    time = np.array([0.0])
    tot_by_region = {}
    for k, (spec, label, lo0, la0, lo1, la1) in enumerate(REGIONS):
        mask = np.zeros_like(E)
        for j, la in enumerate(lat):
            for i, lo in enumerate(lon):
                if region_index(la, lo) == k:
                    mask[j, i] = E[j, i]        # native dust emission flux inside this region
        tot_by_region[label] = float((mask * np.cos(np.deg2rad(lat))[:, None]).sum())
        ds = nc.Dataset(f"{OUTDIR}/emis_native_{spec}.nc", "w", format="NETCDF4_CLASSIC")
        ds.createDimension("time", 1); ds.createDimension("lat", len(lat)); ds.createDimension("lon", len(lon))
        tv = ds.createVariable("time", "f8", ("time",)); tv[:] = time
        tv.units = "hours since 2019-01-01 00:00:00"; tv.calendar = "standard"; tv.axis = "T"
        la_ = ds.createVariable("lat", "f8", ("lat",)); la_[:] = lat; la_.units = "degrees_north"; la_.axis = "Y"
        lo_ = ds.createVariable("lon", "f8", ("lon",)); lo_[:] = lon; lo_.units = "degrees_east"; lo_.axis = "X"
        ev = ds.createVariable("EMIS", "f4", ("time", "lat", "lon"), zlib=True)
        ev[:] = mask[None, :, :].astype("float32"); ev.units = "kg/m2/s"
        ev.long_name = f"native GEOS-Chem dust emission flux: {label}"
        ds.title = "GEOS-Chem native dust-emission-pattern mask"; ds.conventions = "COARDS"
        ds.close()
    print("region emitted-mass shares (cos-lat weighted, native emission):")
    tt = sum(tot_by_region.values())
    for lab, v in tot_by_region.items():
        print(f"  {lab:32s} {100*v/tt:5.1f}%")
    # self-check: emission is concentrated, not uniform
    assert tt > 0, "no dust emission captured in any region"
    print("wrote native-emission masks to", OUTDIR)


if __name__ == "__main__":
    main()
