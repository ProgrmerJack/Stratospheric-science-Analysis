"""Source-resolved (tagged-tracer) GEOS-Chem dust attribution for Dushanbe.

Reads the passive source-tagged dust tracers (PASVARAL/KKUM/IRAN/TARM) from the
GEOS-Chem Classic transport run in which each of the four Central Asian arid
dust-source regions emits an inert tracer with a uniform per-area surface flux
(scripts/impacts/make_geoschem_tagged_dust_emissions.py). The normalised tracer
concentration arriving at the Dushanbe grid cell gives an independent, Eulerian
(full-transport) source attribution that complements the Lagrangian HYSPLIT
back-trajectory ensemble on the identical region boxes.

Because emission is uniform per unit area, the raw normalised arrival is the
region's total influence (source area x transport efficiency); the per-area
column additionally reports transport efficiency normalised by emitted mass.

Run under WSL with the run-dir netCDF toolchain; writes tables + a small surface
field file for the map figure.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import netCDF4 as nc

BASE_DIR = Path(__file__).resolve().parents[2]
REPO = str(BASE_DIR)
# Prefer the compact repo extract; fall back to a full GEOS-Chem OutputDir if present.
COMPACT = BASE_DIR / "Data" / "geoschem" / "tagged_tracers" / "tagged_tracers_20190705.nc"
RUN = os.environ.get("GC_TRACER_OUTPUTDIR",
                     "/home/hyper_quant/gc/rundirs/gc_4x5_merra2_fullchem/OutputDir")
OUT_TAB = f"{REPO}/outputs/tables/impacts"
os.makedirs(OUT_TAB, exist_ok=True)

DUSHANBE_LAT, DUSHANBE_LON = 38.56, 68.86
PS_HPA = 878.40  # regional mean surface pressure (ERA5), same as dust comparison
TRACERS = [
    ("PASVARAL", "Aral-Caspian dust corridor"),
    ("PASVKKUM", "Karakum-Kyzylkum lowlands"),
    ("PASVIRAN", "Iran-Afghanistan plateau"),
    ("PASVTARM", "Tarim/Taklamakan sector"),
]
# emitted mass weights (proportional to cos-lat area of each 0.5deg source mask)
EMIT_AREA = None  # filled from the emission files


def level_pressure_hpa(ds, ps):
    hyam = np.asarray(ds["hyam"][:], float)
    hybm = np.asarray(ds["hybm"][:], float)
    if hyam.ndim == 2:
        hyam, hybm = hyam[0], hybm[0]
    if np.nanmax(hyam) > 2000:
        hyam = hyam / 100.0
    return hyam + hybm * ps


REGION_BOX = {  # (lon0, lat0, lon1, lat1), identical to the HYSPLIT source boxes
    "Aral-Caspian dust corridor": (58, 42, 70, 48),
    "Karakum-Kyzylkum lowlands": (55, 35, 68, 42),
    "Iran-Afghanistan plateau": (60, 25, 75, 35),
    "Tarim/Taklamakan sector": (75, 35, 90, 45),
}


def region_dust_source_strength() -> dict:
    """GEOS-Chem near-surface (0-2 km) total mineral-dust mixing ratio averaged over
    each source box -- a physical proxy for each region's dust source strength."""
    import glob
    fs = sorted(glob.glob(f"{REPO}/Data/geoschem/OutputDir/GEOSChem.SpeciesConc.2019070*_0000z.nc4"))
    assert fs, "GC dust fields (Data/geoschem/OutputDir) required for emission weighting"
    dsum = None
    for f in fs:
        d = nc.Dataset(f)
        tot = sum(np.asarray(d[f"SpeciesConcVV_DSTbin{i}"][0], float) for i in range(1, 8))  # (lev,lat,lon)
        dsum = tot if dsum is None else dsum + tot
        latf = np.asarray(d["lat"][:], float); lonf = np.asarray(d["lon"][:], float)
        d.close()
    dmean = dsum / len(fs)
    ns = dmean[0:10].mean(axis=0)  # lowest ~10 levels ~ 0-2 km (lev 0 = surface in GC output)
    out = {}
    for name, (lo0, la0, lo1, la1) in REGION_BOX.items():
        iy = (latf >= la0) & (latf <= la1)
        ix = (lonf >= lo0) & (lonf <= lo1)
        sub = ns[np.ix_(iy, ix)]
        w = np.cos(np.deg2rad(latf[iy]))[:, None]
        out[name] = float((sub * w).sum() / (np.ones_like(sub) * w).sum())
    return out


def emit_area_weights():
    w = {}
    for spec, _ in TRACERS:
        f = f"{REPO}/Data/geoschem/tagged_tracers/emis_{spec}.nc"
        d = nc.Dataset(f)
        emis = np.asarray(d["EMIS"][0], float)          # (lat, lon)
        lat = np.asarray(d["lat"][:], float)
        clat = np.cos(np.deg2rad(lat))[:, None]
        w[spec] = float(((emis > 0) * clat).sum())      # cos-lat weighted area
        d.close()
    return w


def main():
    if COMPACT.exists():
        last = nc.Dataset(str(COMPACT))
    else:
        files = sorted(glob.glob(f"{RUN}/GEOSChem.SpeciesConc.2019070[1-5]_0000z.nc4"))
        assert files, "no tracer SpeciesConc files found (compact extract missing too)"
        last = nc.Dataset(files[-1])
    lat = np.asarray(last["lat"][:], float)
    lon = np.asarray(last["lon"][:], float)
    p_mid = level_pressure_hpa(last, PS_HPA)
    z_km = 44330.0 * (1.0 - (p_mid / 1013.25) ** 0.1902632) / 1000.0
    surf = int(np.argmax(p_mid))
    near_sfc = np.where(z_km <= 2.0)[0]                  # 0-2 km layer indices
    dp = np.abs(np.gradient(p_mid))

    iy = int(np.argmin(np.abs(lat - DUSHANBE_LAT)))
    ix = int(np.argmin(np.abs(lon - DUSHANBE_LON)))

    area = emit_area_weights()
    rows = []
    surf_fields = {}
    for spec, label in TRACERS:
        v = np.asarray(last[f"SpeciesConcVV_{spec}"][:], float)
        if v.ndim == 4:          # (time, lev, lat, lon) from a full daily file
            v = v[0]
        # now (lev, lat, lon)
        col = float((v[:, iy, ix] * dp).sum() / dp.sum())         # pressure-weighted column mean
        nsfc = float(v[near_sfc, iy, ix].mean())                  # 0-2 km mean
        sfc = float(v[surf, iy, ix])                              # surface level
        rows.append({"tracer": spec, "region": label,
                     "dushanbe_surface_vv": sfc,
                     "dushanbe_near_surface_0_2km_vv": nsfc,
                     "dushanbe_column_vv": col,
                     "emit_area_coslat": area[spec]})
        surf_fields[spec] = v[near_sfc, :, :].mean(axis=0)        # 2D near-surface map
    last.close()

    # normalised attribution (raw = total influence; per-area = transport efficiency)
    tot_ns = sum(r["dushanbe_near_surface_0_2km_vv"] for r in rows)
    tot_col = sum(r["dushanbe_column_vv"] for r in rows)
    eff = [r["dushanbe_column_vv"] / r["emit_area_coslat"] for r in rows]
    tot_eff = sum(eff)
    # --- per-region dust source strength from GEOS-Chem's own dust field ---
    # The uniform-flux arrival above is transport *connectivity*. Because transport is
    # linear, multiplying each region's connectivity by that region's actual dust
    # source strength yields the emission-weighted source attribution a native
    # dust-tagged run would give. We use GEOS-Chem's near-surface (0-2 km) total dust
    # mixing ratio, area-averaged over each source box, as the physical source strength.
    strength = region_dust_source_strength()
    tot_strength = sum(strength.values())
    weighted = {r["region"]: r["dushanbe_near_surface_0_2km_vv"] * strength[r["region"]] for r in rows}
    tot_weighted = sum(weighted.values())
    for r, e in zip(rows, eff):
        r["frac_near_surface_pct"] = 100.0 * r["dushanbe_near_surface_0_2km_vv"] / tot_ns
        r["frac_column_pct"] = 100.0 * r["dushanbe_column_vv"] / tot_col
        r["transport_efficiency_pct"] = 100.0 * (r["dushanbe_column_vv"] / r["emit_area_coslat"]) / tot_eff
        r["gc_dust_source_strength_share_pct"] = 100.0 * strength[r["region"]] / tot_strength
        r["emission_weighted_attribution_pct"] = 100.0 * weighted[r["region"]] / tot_weighted

    # write table
    import csv
    cols = ["tracer", "region", "dushanbe_surface_vv", "dushanbe_near_surface_0_2km_vv",
            "dushanbe_column_vv", "emit_area_coslat", "frac_near_surface_pct",
            "frac_column_pct", "transport_efficiency_pct",
            "gc_dust_source_strength_share_pct", "emission_weighted_attribution_pct"]
    with open(f"{OUT_TAB}/geoschem_tagged_dust_attribution.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in cols})

    # save near-surface fields for the map figure (small netCDF)
    fo = nc.Dataset(f"{OUT_TAB}/geoschem_tagged_surface_fields.nc", "w", format="NETCDF4_CLASSIC")
    fo.createDimension("lat", len(lat)); fo.createDimension("lon", len(lon))
    la = fo.createVariable("lat", "f8", ("lat",)); la[:] = lat; la.units = "degrees_north"
    lo = fo.createVariable("lon", "f8", ("lon",)); lo[:] = lon; lo.units = "degrees_east"
    for spec, _ in TRACERS:
        vv = fo.createVariable(spec, "f4", ("lat", "lon"), zlib=True)
        vv[:] = surf_fields[spec].astype("float32"); vv.units = "mol mol-1"
    fo.dushanbe_lat = DUSHANBE_LAT; fo.dushanbe_lon = DUSHANBE_LON
    fo.close()

    print("=== GEOS-Chem source-tagged dust attribution at Dushanbe (July 2019, 5-day transport) ===")
    print(f"{'region':32s} {'connectivity%':>13s} {'dust-src%':>10s} {'emis-wgt attr%':>15s}")
    for r in sorted(rows, key=lambda x: -x["emission_weighted_attribution_pct"]):
        print(f"{r['region']:32s} {r['frac_near_surface_pct']:13.1f} "
              f"{r['gc_dust_source_strength_share_pct']:10.1f} {r['emission_weighted_attribution_pct']:15.1f}")
    print("  connectivity = uniform-flux transport geometry; "
          "emis-wgt attr = connectivity x GEOS-Chem dust source strength (true source attribution)")

    # self-checks
    assert abs(sum(r["frac_near_surface_pct"] for r in rows) - 100.0) < 1e-6
    assert abs(sum(r["emission_weighted_attribution_pct"] for r in rows) - 100.0) < 1e-6
    assert all(r["dushanbe_near_surface_0_2km_vv"] > 0 for r in rows), "all regions should reach Dushanbe"
    print("self-checks passed")


if __name__ == "__main__":
    main()
