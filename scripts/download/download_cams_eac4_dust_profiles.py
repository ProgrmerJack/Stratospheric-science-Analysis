from __future__ import annotations

from datetime import datetime, UTC
import os
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import xarray as xr

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data" / "cams" / "eac4"
RAW_DIR = DATA_DIR / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

DATASET = "cams-global-reanalysis-eac4-monthly"
AREA = [50, 55, 35, 90]  # north, west, south, east
DUSHANBE_LAT = 38.56
DUSHANBE_LON = 68.86
PRESSURE_LEVELS = [
    "1000",
    "950",
    "925",
    "900",
    "850",
    "800",
    "700",
    "600",
    "500",
    "400",
    "300",
    "250",
    "200",
    "150",
    "100",
    "70",
    "50",
    "30",
    "20",
    "10",
    "7",
    "5",
    "3",
    "2",
    "1",
]
VARIABLES = [
    "dust_aerosol_0.03-0.55um_mixing_ratio",
    "dust_aerosol_0.55-0.9um_mixing_ratio",
    "dust_aerosol_0.9-20um_mixing_ratio",
]
MONTHS = [f"{month:02d}" for month in range(1, 13)]
START_YEAR = int(os.environ.get("CAMS_START_YEAR", "2003"))
END_YEAR = int(os.environ.get("CAMS_END_YEAR", "2025"))
DATA_FORMAT = os.environ.get("CAMS_DATA_FORMAT", "netcdf")

MONTHLY_OUT = DATA_DIR / "cams_eac4_dust_profiles_monthly.csv"
LAYERS_OUT = DATA_DIR / "cams_eac4_dust_profile_layers_monthly.csv"
STATUS_OUT = DATA_DIR / "cams_eac4_download_status.csv"

DUST_VAR_CANDIDATES = {
    "fine": ["aermr04", "dust_aerosol_0.03-0.55um_mixing_ratio"],
    "medium": ["aermr05", "dust_aerosol_0.55-0.9um_mixing_ratio"],
    "coarse": ["aermr06", "dust_aerosol_0.9-20um_mixing_ratio"],
}
ALTITUDE_BINS_KM = [
    ("0_2km", 0.0, 2.0),
    ("2_5km", 2.0, 5.0),
    ("5_10km", 5.0, 10.0),
    ("10_15km", 10.0, 15.0),
]


def load_env() -> tuple[str, str]:
    env = BASE_DIR / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("//"):
                continue
            sep = "=" if "=" in stripped else ":" if ":" in stripped else None
            if not sep:
                continue
            key, value = stripped.split(sep, 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    url = (
        os.environ.get("ADSAPI_URL")
        or os.environ.get("CDSAPI_URL")
        or os.environ.get("url")
        or "https://ads.atmosphere.copernicus.eu/api"
    )
    key = os.environ.get("ADSAPI_KEY") or os.environ.get("CDSAPI_KEY") or os.environ.get("key")
    if not key:
        raise RuntimeError("Missing ADS/CAMS API key. Set ADSAPI_KEY or key in .env.")
    return url, key


def retrieve_year(year: int) -> Path:
    import cdsapi

    url, key = load_env()
    target = RAW_DIR / f"cams_eac4_dust_pressure_{year}.nc"
    if target.exists() and target.stat().st_size > 0:
        return target
    request = {
        "variable": VARIABLES,
        "pressure_level": PRESSURE_LEVELS,
        "year": [str(year)],
        "month": MONTHS,
        "product_type": ["monthly_mean"],
        "area": AREA,
        "data_format": DATA_FORMAT,
    }
    tmp = target.with_suffix(target.suffix + ".download")
    print(f"downloading CAMS EAC4 {year}", flush=True)
    endpoints = [url]
    ads_url = "https://ads.atmosphere.copernicus.eu/api"
    if url != ads_url:
        endpoints.append(ads_url)
    errors = []
    for endpoint in endpoints:
        try:
            client = cdsapi.Client(url=endpoint, key=key)
            client.retrieve(DATASET, request).download(str(tmp))
            break
        except Exception as exc:
            errors.append(f"{endpoint}: {exc}")
            tmp.unlink(missing_ok=True)
    else:
        raise RuntimeError(" | ".join(errors))
    if tmp.read_bytes()[:2] == b"PK":
        outdir = target.with_suffix("")
        outdir.mkdir(exist_ok=True)
        with zipfile.ZipFile(tmp) as archive:
            archive.extractall(outdir)
        nc_files = sorted(outdir.glob("*.nc"))
        if not nc_files:
            raise RuntimeError(f"CAMS zip for {year} contained no NetCDF files")
        nc_files[0].replace(target)
        tmp.unlink(missing_ok=True)
    else:
        tmp.replace(target)
    return target


def coord_name(ds: xr.Dataset, options: list[str]) -> str:
    for name in options:
        if name in ds.coords or name in ds.dims:
            return name
    raise KeyError(f"None of {options} found in CAMS dataset")


def dust_array(ds: xr.Dataset) -> xr.DataArray:
    arrays = []
    for names in DUST_VAR_CANDIDATES.values():
        for name in names:
            if name in ds:
                arrays.append(ds[name])
                break
    if len(arrays) != 3:
        raise KeyError(f"Expected three CAMS dust mixing-ratio variables, found {[arr.name for arr in arrays]}")
    return sum(arrays)


def pressure_altitude_km(pressure_hpa: np.ndarray) -> np.ndarray:
    return 44.330 * (1.0 - (pressure_hpa / 1013.25) ** (1.0 / 5.255))


def pressure_weights(pressure_hpa: np.ndarray) -> np.ndarray:
    order = np.argsort(pressure_hpa)[::-1]
    p = pressure_hpa[order]
    edges = np.empty(len(p) + 1)
    edges[1:-1] = (p[:-1] + p[1:]) / 2.0
    edges[0] = min(1013.25, p[0] + (p[0] - edges[1]))
    edges[-1] = max(0.1, p[-1] - (edges[-2] - p[-1]))
    weights = np.abs(np.diff(edges))
    out = np.empty_like(weights)
    out[order] = weights
    return out


def profile_rows(ds: xr.Dataset, scope: str) -> tuple[list[dict], list[dict]]:
    lat_name = coord_name(ds, ["latitude", "lat"])
    lon_name = coord_name(ds, ["longitude", "lon"])
    time_name = coord_name(ds, ["valid_time", "time"])
    p_name = coord_name(ds, ["pressure_level", "level"])
    dust = dust_array(ds)
    if scope == "regional":
        subset = dust.sel({lat_name: slice(AREA[0], AREA[2]), lon_name: slice(AREA[1], AREA[3])})
        prof = subset.mean(dim=[lat_name, lon_name], skipna=True)
    else:
        prof = dust.sel({lat_name: DUSHANBE_LAT, lon_name: DUSHANBE_LON}, method="nearest")
    pressure = prof[p_name].to_numpy().astype(float)
    altitude = pressure_altitude_km(pressure)
    weights = pressure_weights(pressure)
    monthly_rows: list[dict] = []
    layer_rows: list[dict] = []
    for time_value in prof[time_name].values:
        month = pd.Timestamp(time_value).strftime("%Y-%m")
        values = prof.sel({time_name: time_value}).to_numpy().astype(float)
        valid = np.isfinite(values) & (values >= 0)
        burden = np.where(valid, values * weights, 0.0)
        total = float(burden.sum())
        center = float(np.sum(burden * altitude) / total) if total > 0 else np.nan
        row = {
            "month": month,
            "scope": scope,
            "source_dataset": DATASET,
            "profile_basis": "pressure_weighted_dust_mixing_ratio",
            "dust_profile_integral_kgkg_hpa": total,
            "dust_center_altitude_km": center,
        }
        for label, low, high in ALTITUDE_BINS_KM:
            mask = (altitude >= low) & (altitude < high)
            mass = float(burden[mask].sum())
            row[f"dust_fraction_{label}"] = mass / total if total > 0 else np.nan
        monthly_rows.append(row)
        for p, z, value, weight, mass in zip(pressure, altitude, values, weights, burden):
            layer_rows.append(
                {
                    "month": month,
                    "scope": scope,
                    "pressure_hpa": float(p),
                    "altitude_km": float(z),
                    "pressure_weight_hpa": float(weight),
                    "dust_mixing_ratio_kgkg": float(value) if np.isfinite(value) else np.nan,
                    "dust_weighted_value": float(mass),
                }
            )
    return monthly_rows, layer_rows


def extract_profiles(files: list[Path]) -> None:
    monthly_rows: list[dict] = []
    layer_rows: list[dict] = []
    for path in files:
        with xr.open_dataset(path) as ds:
            for scope in ("regional", "dushanbe"):
                rows, layers = profile_rows(ds, scope)
                monthly_rows.extend(rows)
                layer_rows.extend(layers)
    pd.DataFrame(monthly_rows).drop_duplicates(["month", "scope"], keep="last").sort_values(
        ["month", "scope"]
    ).to_csv(MONTHLY_OUT, index=False)
    pd.DataFrame(layer_rows).drop_duplicates(["month", "scope", "pressure_hpa"], keep="last").sort_values(
        ["month", "scope", "pressure_hpa"]
    ).to_csv(LAYERS_OUT, index=False)


def main() -> None:
    status = pd.read_csv(STATUS_OUT).to_dict("records") if STATUS_OUT.exists() else []
    files: list[Path] = []
    for year in range(START_YEAR, END_YEAR + 1):
        try:
            path = retrieve_year(year)
            files.append(path)
            status.append({"year": year, "status": "ok", "message": "", "completed_utc": datetime.now(UTC).isoformat()})
        except Exception as exc:
            status.append({"year": year, "status": "failed", "message": str(exc)[:2000], "completed_utc": datetime.now(UTC).isoformat()})
            print(f"failed CAMS {year}: {exc}", flush=True)
        pd.DataFrame(status).drop_duplicates("year", keep="last").sort_values("year").to_csv(STATUS_OUT, index=False)
    if files:
        extract_profiles(sorted(files))
        assert MONTHLY_OUT.exists() and MONTHLY_OUT.stat().st_size > 0
        assert LAYERS_OUT.exists() and LAYERS_OUT.stat().st_size > 0
        print(pd.read_csv(MONTHLY_OUT).groupby("scope")["month"].nunique().to_string())


if __name__ == "__main__":
    main()
