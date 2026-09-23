"""Independent GEOS-Chem Classic dust comparator for the Central Asian regimes.

Compares a locally run GEOS-Chem Classic 14.7.1 fullchem 4x5 MERRA-2 simulation
(July 2019, a CALIOP-classified coarse-dust-transport month) against the MERRA-2
and CALIOP dust diagnostics the observational analysis relies on. GEOS-Chem is a
fully independent chemical-transport model (its own emissions, transport and
optics), so agreement in dust column optical depth and vertical structure is an
out-of-sample check that the reanalysis-based dust findings are not artefacts of
a single assimilation system.

Reads the daily SpeciesConc (3D dust DST1-4), Aerosols (AODDust) and AerosolMass
(PM2.5/PM10) collections, extracts the study domain (35-50 N, 55-90 E) and the
Dushanbe grid cell, and computes: domain-mean dust AOD; the dust mass-weighted
centre-of-mass altitude and near-surface (0-2 km) mass fraction; and surface PM.
Observational references are the July 2019 values from the joined monthly table.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr

BASE_DIR = Path(__file__).resolve().parents[2]
GC_OUT = BASE_DIR / "Data" / "geoschem" / "OutputDir"      # daily netCDF copied from the run dir
OUT_DIR = BASE_DIR / "outputs" / "tables" / "impacts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Study domain and receptor (same as the observational analysis).
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 35.0, 50.0, 55.0, 90.0
DUSHANBE_LAT, DUSHANBE_LON = 38.56, 68.86
DUST_VARS = [f"SpeciesConcVV_DSTbin{i}" for i in range(1, 8)]   # 7 mineral-dust size bins

# July 2019 observational references, read from the authoritative monthly tables (a CALIOP-classified
# "Coarse dust transport" month) so the comparison and SI Fig. S2 cannot drift from them.
_JOINED = pd.read_csv(BASE_DIR / "outputs" / "tables" / "validation" / "reanalysis_validation_monthly.csv").set_index("month").loc["2019-07"]
_VERTICAL = pd.read_csv(BASE_DIR / "outputs" / "tables" / "validation" / "caliop_vertical_regime_monthly.csv").set_index("month").loc["2019-07"]
# MERRA-2 3-D dust on the same above-sea-level reference as GEOS-Chem and CALIOP: terrain-resolved
# mass centroid and 0-2 km AMSL fraction (download_merra2_3d_dust_profiles.py).
_MERRA3D = pd.read_csv(BASE_DIR / "Data" / "merra2" / "vertical" / "merra2_3d_dust_profiles_monthly.csv").set_index("month").loc["2019-07"]
REF = {
    "merra2_dust_ext_aod": float(_JOINED["regional_DUEXTTAU"]),
    "merra2_regional_dust_aod_caliop_typed": float(_JOINED["regional_dust_aod"]),   # CALIOP-typed regional dust AOD
    "aeronet_regional_coarse_aod_500": float(_JOINED["aeronet_regional_coarse_aod_500"]),
    "caliop_dust_pd_center_km": float(_VERTICAL["dust_plus_polluted_dust_center_altitude_km"]),
    "caliop_dust_pd_near_surface_frac_0_2km": float(_VERTICAL["dust_plus_polluted_dust_near_surface_fraction_0_2km"]),
    "era5_regional_surface_pressure_hpa": float(_JOINED["era5_surface_pressure_Pa"]) / 100.0,
    "merra2_3d_dust_center_km": float(_MERRA3D["dust_center_altitude_amsl_km"]),
    "merra2_3d_dust_near_surface_frac_0_2km": float(_MERRA3D["dust_fraction_amsl_norm_0_2km"]),
}


def open_collection(prefix: str) -> xr.Dataset | None:
    files = sorted(GC_OUT.glob(f"GEOSChem.{prefix}.*.nc4"))
    if not files:
        return None
    # open each daily file and concatenate along time (avoids a dask dependency)
    return xr.concat([xr.open_dataset(str(f)) for f in files], dim="time")


def domain_mean(da: xr.DataArray) -> xr.DataArray:
    sub = da.sel(lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX))
    # area weight by cos(lat)
    w = np.cos(np.deg2rad(sub["lat"]))
    return sub.weighted(w).mean(dim=("lat", "lon"))


def level_pressure_hpa(ds: xr.Dataset, ps_hpa: float) -> np.ndarray:
    """Mid-level pressure (hPa) for each model level. Uses hybrid coefficients
    (hyam/hybm) if present, else treats lev as the hybrid eta value."""
    def per_level(name: str) -> np.ndarray:
        # coord may have been broadcast to (time, lev) by the concat; take one time slice
        a = np.asarray(ds[name].values, dtype=float)
        return a[0] if a.ndim == 2 else a

    if "hyam" in ds and "hybm" in ds:
        hyam = per_level("hyam")
        hybm = per_level("hybm")
        # hyam may be in Pa or hPa; normalise to hPa using its magnitude.
        if np.nanmax(hyam) > 2000:  # Pa
            hyam = hyam / 100.0
        return hyam + hybm * ps_hpa
    lev = per_level("lev")
    if lev.max() <= 1.5:            # eta coordinate (0..1)
        return lev * ps_hpa
    if lev.max() > 2000:            # pressure in Pa
        return lev / 100.0
    return lev                      # already hPa


def altitude_km(p_hpa: np.ndarray, p_surf_hpa: float = 1013.25) -> np.ndarray:
    """Geometric altitude (km, ASL) from pressure via the US Standard Atmosphere."""
    return 44330.0 * (1.0 - (p_hpa / p_surf_hpa) ** 0.1902632) / 1000.0


def main() -> None:
    sc = open_collection("SpeciesConc")
    aer = open_collection("Aerosols")
    am = open_collection("AerosolMass")
    if sc is None:
        raise FileNotFoundError(f"No GEOS-Chem SpeciesConc output in {GC_OUT}")

    ps = REF["era5_regional_surface_pressure_hpa"]
    p_mid = level_pressure_hpa(sc, ps)                       # hPa per level
    z_km = altitude_km(p_mid)                                # km ASL per level
    # layer pressure thickness (proportional to air mass per level)
    order = np.argsort(-p_mid)                               # surface (high P) first
    dp = np.abs(np.gradient(p_mid))

    # total dust volume mixing ratio (mol/mol) summed over the size bins
    present = [v for v in DUST_VARS if v in sc]
    if not present:
        raise KeyError(f"No dust variables {DUST_VARS} in SpeciesConc output")
    dust = sum(sc[v] for v in present)                       # (time, lev, lat, lon)

    def to_profile(da: xr.DataArray) -> np.ndarray:
        """Reduce a (time, lev, lat, lon) field to a level profile (lev,)."""
        return np.asarray(da.mean(dim=[d for d in da.dims if d != "lev"]).values, dtype=float)

    dsub = dust.sel(lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX))
    w = np.cos(np.deg2rad(dsub["lat"]))
    dust_dom = to_profile(dsub.weighted(w).mean(dim=("lat", "lon")))     # (lev,)
    dust_dush = to_profile(dust.sel(lat=DUSHANBE_LAT, lon=DUSHANBE_LON, method="nearest"))

    def profile_metrics(vmr_profile: np.ndarray) -> dict:
        mass = vmr_profile * dp                              # mass-proportional weight
        mass = np.where(np.isfinite(mass) & (mass > 0), mass, 0.0)
        tot = mass.sum()
        if tot <= 0:
            return {"center_km": np.nan, "frac_0_2km": np.nan, "frac_2_5km": np.nan}
        center = float((z_km * mass).sum() / tot)
        f02 = float(mass[z_km <= 2.0].sum() / tot)
        f25 = float(mass[(z_km > 2.0) & (z_km <= 5.0)].sum() / tot)
        return {"center_km": center, "frac_0_2km": f02, "frac_2_5km": f25}

    dom_metrics = profile_metrics(dust_dom)
    dush_metrics = profile_metrics(dust_dush)

    # The GEOS-Chem centroid comes from one domain-mean column placed on standard-atmosphere
    # heights, whereas the MERRA-2 reference is a per-cell terrain-resolved centroid. For a
    # like-for-like check, pass MERRA-2 (same 72-level hybrid grid) through the identical
    # recipe: area-mean dust burden per model level at the GEOS-Chem level altitudes.
    sys.path.insert(0, str(BASE_DIR / "scripts" / "download"))
    from download_merra2_3d_dust_profiles import CELL_DIR, cell_area_weights
    cells = np.load(CELL_DIR / "merra2_dust_layers_2019-07.npz")
    area = cell_area_weights()[None]
    burden_top_first = (area * cells["burden_kg_m2"].astype(float)).sum(axis=(1, 2)) / area.sum()
    burden_sfc_first = burden_top_first[::-1]                # GEOS-Chem lev 1 is the surface
    if not np.all(np.diff(p_mid) < 0):
        raise ValueError("Expected GEOS-Chem levels ordered from the surface upward")
    merra2_same_recipe_km = float((z_km * burden_sfc_first).sum() / burden_sfc_first.sum())

    # dust AOD
    rows = []
    if aer is not None and "AODDust" in aer:
        aod = aer["AODDust"]
        if "lev" in aod.dims:                               # column-integrate if per-level
            aod = aod.sum("lev")
        aod_dom = float(domain_mean(aod).mean("time"))
        aod_dush = float(aod.sel(lat=DUSHANBE_LAT, lon=DUSHANBE_LON, method="nearest").mean("time"))
    else:
        aod_dom = aod_dush = np.nan

    # surface PM
    pm25 = pm10 = np.nan
    if am is not None:
        for name, tgt in (("PM25", "pm25"), ("PM10", "pm10")):
            if name in am:
                da = am[name]
                if "lev" in da.dims:
                    da = da.isel(lev=int(np.argmax(p_mid)))  # surface level (max pressure)
                val = float(da.sel(lat=DUSHANBE_LAT, lon=DUSHANBE_LON, method="nearest").mean("time"))
                if tgt == "pm25":
                    pm25 = val
                else:
                    pm10 = val

    # ---- assemble comparison table ----
    comp = [
        ("dust_AOD_domain_mean", aod_dom, REF["merra2_dust_ext_aod"], "MERRA-2 dust extinction AOD"),
        ("dust_AOD_domain_mean", aod_dom, REF["merra2_regional_dust_aod_caliop_typed"], "CALIOP-typed regional dust AOD"),
        ("dust_AOD_Dushanbe", aod_dush, np.nan, "GEOS-Chem Dushanbe dust AOD"),
        ("dust_center_altitude_km_domain", dom_metrics["center_km"], REF["caliop_dust_pd_center_km"], "CALIOP dust+polluted-dust centre altitude"),
        ("dust_center_altitude_km_domain", dom_metrics["center_km"], REF["merra2_3d_dust_center_km"], "MERRA-2 3D dust mass centroid (AMSL)"),
        ("dust_center_altitude_km_domain", dom_metrics["center_km"], merra2_same_recipe_km, "Same-recipe MERRA-2 3D dust centroid (domain-mean column, standard-atmosphere heights)"),
        ("dust_near_surface_frac_0_2km_domain", dom_metrics["frac_0_2km"], REF["caliop_dust_pd_near_surface_frac_0_2km"], "CALIOP dust+polluted-dust 0-2 km fraction"),
        ("dust_near_surface_frac_0_2km_domain", dom_metrics["frac_0_2km"], REF["merra2_3d_dust_near_surface_frac_0_2km"], "MERRA-2 3D dust 0-2 km AMSL fraction"),
        ("dust_center_altitude_km_Dushanbe", dush_metrics["center_km"], np.nan, "GEOS-Chem Dushanbe dust centre altitude"),
        ("surface_PM25_Dushanbe_ugm3", pm25, np.nan, "GEOS-Chem Dushanbe surface PM2.5"),
        ("surface_PM10_Dushanbe_ugm3", pm10, np.nan, "GEOS-Chem Dushanbe surface PM10"),
    ]
    df = pd.DataFrame(comp, columns=["metric", "geoschem_value", "reference_value", "reference_source"])
    df["geoschem_minus_reference"] = df["geoschem_value"] - df["reference_value"]
    df.to_csv(OUT_DIR / "geoschem_dust_comparison.csv", index=False)

    # also save the domain-mean vertical dust profile
    prof = pd.DataFrame({
        "level_pressure_hpa": p_mid,
        "altitude_km_asl": z_km,
        "dust_vmr_domain_mean": dust_dom,
        "dust_vmr_dushanbe": dust_dush,
    })
    prof.to_csv(OUT_DIR / "geoschem_dust_vertical_profile.csv", index=False)

    print("=== GEOS-Chem dust comparison (July 2019, coarse dust transport regime) ===")
    print(f"n daily files: SpeciesConc={len(list(GC_OUT.glob('GEOSChem.SpeciesConc.*.nc4')))}")
    print(f"dust AOD (domain mean)      : GEOS-Chem {aod_dom:.3f}  vs MERRA-2 {REF['merra2_dust_ext_aod']:.3f} / CALIOP-typed {REF['merra2_regional_dust_aod_caliop_typed']:.3f}")
    print(f"dust centre altitude (dom)  : GEOS-Chem {dom_metrics['center_km']:.2f} km vs CALIOP {REF['caliop_dust_pd_center_km']:.2f} / MERRA-2 3D {REF['merra2_3d_dust_center_km']:.2f} km")
    print(f"same-recipe MERRA-2 centroid: {merra2_same_recipe_km:.2f} km (GEOS-Chem minus MERRA-2 {dom_metrics['center_km'] - merra2_same_recipe_km:+.2f} km)")
    print(f"dust 0-2 km fraction (dom)  : GEOS-Chem {dom_metrics['frac_0_2km']:.2f}   vs CALIOP {REF['caliop_dust_pd_near_surface_frac_0_2km']:.2f} / MERRA-2 3D {REF['merra2_3d_dust_near_surface_frac_0_2km']:.2f}")
    print(f"Dushanbe surface PM2.5/PM10 : {pm25:.1f} / {pm10:.1f} ug/m3")

    # ---- self-checks ----
    assert np.isfinite(aod_dom) and aod_dom > 0, "dust AOD should be positive"
    assert 0.0 < dom_metrics["center_km"] < 12.0, "dust centre altitude out of range"
    assert 0.0 <= dom_metrics["frac_0_2km"] <= 1.0, "0-2 km fraction must be in [0,1]"
    print("self-checks passed")


if __name__ == "__main__":
    main()
