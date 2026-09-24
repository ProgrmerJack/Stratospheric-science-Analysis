"""Does the central seasonal-confounding result extend to the western dust basins? A MISR test.

Pre-specified plan (fixed and committed before any MISR value over the western basins was computed):

Question. Over the western dust basins, where no sun photometer operates, does column aerosol size
covary with lower-tropospheric stability through the seasonal cycle (positive raw correlation)
without a statistically significant positive association once calendar-month means are removed,
as found with AERONET at Dushanbe?

Inputs. MISR Level 3 monthly Component Global Aerosol product (MIL3MAEN V004, 0.5 deg, F15_0032;
July 2010 to September 2022, the end of the standard series), 'all' AOD range. Western basins = the
paper's Aral-Caspian (58-70 E, 42-48 N) and Karakum-Kyzylkum (55-68 E, 35-42 N) source boxes. Stability:
(i) the primary regional IGRA index theta_gradient_med (outputs/tables/ingest/near_space_monthly_combo.csv);
(ii) ERA5 theta700 - theta925 averaged over the same two boxes (validation_analysis formula).

Size proxy. Primary: small-mode AOD fraction (small-mode AOD / total AOD; MISR small particles have
diameter < 0.7 um). Sensitivity: (small + medium)-mode fraction. Secondary descriptor: non-spherical
AOD fraction (dust). Regional monthly value = sum over valid 0.5-deg cells of count-weighted mode AOD /
sum of count-weighted total AOD (weights = number of retrievals per cell). Sensitivity: cells whose
monthly mean AOD is at least 0.15, where MISR particle-type discrimination improves (Garay et al., 2020).

Validation (run first, same code): MISR small-mode fraction at the Dushanbe cells (38-39 N, 68-69.5 E)
against Dushanbe AERONET fine-mode fraction, raw monthly correlation with corr_stats. If r <= 0.3 or
the AR(1)-adjusted interval includes zero, MISR size is not a usable proxy and the western test is
reported as uninformative.

Tests (corr_stats: AR(1)-adjusted and year-block intervals). W1: raw correlation of western small-mode
fraction with each stability series. W2: calendar-month-anomaly correlation. The conclusion extends to
the western basins if W1 is positive with an interval excluding zero and W2 is not significantly
positive. It fails if W2 is positive with an interval excluding zero. If W1 is not positive, the
seasonal size-stability covariation itself differs in the west, and that is reported. Descriptive:
DJF versus MAM/JJA means of the small-mode and non-spherical fractions.

Threats: MISR size retrievals are semi-quantitative, weakest over bright desert surfaces and at low AOD;
monthly sampling is sparse (about weekly overpasses); a 0.5-deg box average mixes source and non-source
terrain. All results are reported whatever the outcome.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproducibility import write_run_record  # noqa: E402
from validation_analysis import corr_stats  # noqa: E402

BASE = Path(__file__).resolve().parents[2]
MISR = BASE / "Data" / "misr" / "misr_mil3maen_domain_2010_2022.nc"
ERA5 = BASE / "Data" / "era5" / "era5_central_asia_monthly_pressure_2010_2025.nc"
IGRA = BASE / "outputs" / "tables" / "ingest" / "near_space_monthly_combo.csv"
JOINED = BASE / "outputs" / "tables" / "validation" / "reanalysis_validation_monthly.csv"
MONTHLY_OUT = BASE / "outputs" / "tables" / "validation" / "misr_western_basin_monthly.csv"
SUMMARY_OUT = BASE / "outputs" / "tables" / "validation" / "misr_western_basin_replication.csv"
BOXES = [((58.0, 70.0), (42.0, 48.0)), ((55.0, 68.0), (35.0, 42.0))]  # (lon, lat): Aral-Caspian, Karakum-Kyzylkum
DUSHANBE_BOX = ((68.0, 69.5), (38.0, 39.0))
MIN_AOD = 0.15


def box_mask(lat: np.ndarray, lon: np.ndarray, boxes) -> np.ndarray:
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    mask = np.zeros(la.shape, bool)
    for (lon0, lon1), (lat0, lat1) in boxes:
        mask |= (lo >= lon0) & (lo <= lon1) & (la >= lat0) & (la <= lat1)
    return mask


def regional_fractions(ds: xr.Dataset, boxes, min_aod: float = 0.0) -> pd.DataFrame:
    lat, lon = ds["Latitude"].values, ds["Longitude"].values
    mask = box_mask(lat, lon, boxes)
    rows = []
    for m in ds["month"].values:
        d = ds.sel(month=m)
        total = d["Aerosol_Optical_Depth"].values
        n = d["Aerosol_Optical_Depth_Count"].values.astype(float)
        parts = {k: d[f"{k}_Aerosol_Optical_Depth"].values for k in ("Small_Mode", "Medium_Mode", "Nonspherical")}
        ok = mask & np.isfinite(total) & (total > 0) & (n > 0) & (total >= min_aod)
        for v in parts.values():
            ok &= np.isfinite(v)
        w = np.where(ok, n, 0.0)
        denom = np.nansum(np.where(ok, total, 0.0) * w)
        row = {"month": str(m), "cells": int(ok.sum()), "retrievals": float(w.sum()),
               "aod": denom / w.sum() if w.sum() > 0 else np.nan}
        for key, name in [("Small_Mode", "small_fraction"), ("Nonspherical", "nonspherical_fraction")]:
            row[name] = np.nansum(np.where(ok, parts[key], 0.0) * w) / denom if denom > 0 else np.nan
        row["small_medium_fraction"] = (np.nansum(np.where(ok, parts["Small_Mode"] + parts["Medium_Mode"], 0.0) * w)
                                        / denom if denom > 0 else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def era5_box_stability(boxes) -> pd.DataFrame:
    pressure = xr.open_dataset(ERA5)
    theta = pressure["t"] * (1000.0 / pressure["pressure_level"]) ** 0.286
    diff = theta.sel(pressure_level=700) - theta.sel(pressure_level=925)
    mask = xr.DataArray(box_mask(diff.latitude.values, diff.longitude.values, boxes),
                        dims=("latitude", "longitude"), coords={"latitude": diff.latitude, "longitude": diff.longitude})
    series = diff.where(mask).mean(("latitude", "longitude")).to_series()
    pressure.close()
    return pd.DataFrame({"month": pd.to_datetime(series.index).strftime("%Y-%m"), "era5_west_theta_700_925_K": series.values})


def seasonal_means(df: pd.DataFrame, col: str) -> dict:
    cal = df["month"].str.slice(5, 7).astype(int)
    return {"djf_mean": df.loc[cal.isin([12, 1, 2]), col].mean(), "mam_mean": df.loc[cal.isin([3, 4, 5]), col].mean(),
            "jja_mean": df.loc[cal.isin([6, 7, 8]), col].mean(), "son_mean": df.loc[cal.isin([9, 10, 11]), col].mean()}


def anomalies(df: pd.DataFrame, cols) -> pd.DataFrame:
    out = df.copy()
    cal = out["month"].str.slice(5, 7)
    for c in cols:
        out[c + "_anom"] = out[c] - out.groupby(cal)[c].transform("mean")
    return out


def main() -> None:
    ds = xr.open_dataset(MISR)
    west = regional_fractions(ds, BOXES)
    west_hi = regional_fractions(ds, BOXES, MIN_AOD).add_suffix("_aod_ge_0p15").rename(columns={"month_aod_ge_0p15": "month"})
    dushanbe = regional_fractions(ds, [DUSHANBE_BOX]).add_prefix("dushanbe_").rename(columns={"dushanbe_month": "month"})
    ds.close()
    igra = pd.read_csv(IGRA)[["month", "theta_gradient_med"]]
    aeronet = pd.read_csv(JOINED)[["month", "FineModeFraction_500nm[eta]"]]
    monthly = (west.merge(west_hi, on="month").merge(dushanbe, on="month").merge(era5_box_stability(BOXES), on="month", how="left")
               .merge(igra, on="month", how="left").merge(aeronet, on="month", how="left"))
    monthly.to_csv(MONTHLY_OUT, index=False)

    rows = []
    val = corr_stats(monthly, "dushanbe_small_fraction", "FineModeFraction_500nm[eta]") or {}
    rows.append({"test": "validation_dushanbe_misr_vs_aeronet", "x": "dushanbe_small_fraction", "y": "FineModeFraction_500nm[eta]", **val})
    val2 = corr_stats(monthly, "dushanbe_small_medium_fraction", "FineModeFraction_500nm[eta]") or {}
    rows.append({"test": "validation_dushanbe_misr_vs_aeronet", "x": "dushanbe_small_medium_fraction", "y": "FineModeFraction_500nm[eta]", **val2})
    sizes = ["small_fraction", "small_medium_fraction", "small_fraction_aod_ge_0p15"]
    stabilities = ["theta_gradient_med", "era5_west_theta_700_925_K"]
    anom = anomalies(monthly, sizes + stabilities)
    for size in sizes:
        for stab in stabilities:
            raw = corr_stats(monthly, stab, size) or {}
            rows.append({"test": "W1_raw", "x": stab, "y": size, **raw})
            a = corr_stats(anom, stab + "_anom", size + "_anom") or {}
            rows.append({"test": "W2_calendar_month_anomaly", "x": stab, "y": size, **a})
    for col in ["small_fraction", "nonspherical_fraction", "aod", "era5_west_theta_700_925_K"]:
        rows.append({"test": "seasonal_means", "x": col, "y": "", **seasonal_means(monthly, col)})
    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_OUT, index=False)
    write_run_record(SUMMARY_OUT.with_suffix(".run.json"), [Path(__file__), MISR, ERA5, IGRA, JOINED], seed=20260922,
                     specification="MISR MIL3MAEN V004 small-mode AOD fraction over the western dust basins against "
                                   "IGRA and ERA5 stability; plan fixed in the module docstring.")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
