"""MERRA-2 3-D dust vertical metrics over Central Asia, resolved per native grid cell.

For every month and native 0.5 x 0.625 degree cell, Earth Engine (NASA/GSFC/MERRA/aer_nv/2,
the M2I3NVAER 3-hourly model-level collection) returns the time mean of each model layer's
dust burden (sum of DU001-DU005 mixing ratios x DELP / g) and thickness (DELP / (AIRDENS g)).
Layer heights are then built upward from each cell's own model surface (MERRA-2 PHIS / g), so
metrics above mean sea level (AMSL, the CALIOP altitude reference) and above ground level (AGL)
are computed on the same layer geometry and never mixed. Regional values are area-weighted
ratios of sums over 35-50 N, 55-90 E.

Earth Engine labels this collection with origin (-180.5, -90.5); the pixel data themselves sit on
the true MERRA-2 grid (centres -180 + 0.625 i, -90 + 0.5 j; verified by corr(log PS, PHIS) =
-0.9995 at zero offset versus <= -0.987 for any one-cell shift). Requests therefore use grids
aligned to Earth Engine's pixel edges (no resampling) and true coordinates are assigned here.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, UTC
import os
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data"
OUT_DIR = DATA_DIR / "merra2" / "vertical"
CELL_DIR = OUT_DIR / "native_cells"
CONSTANTS = DATA_DIR / "merra2" / "constants" / "MERRA2_101.const_2d_asm_Nx.00000000.nc4"
CONSTANTS_URL = "https://data.gesdisc.earthdata.nasa.gov/data/MERRA2_MONTHLY/M2C0NXASM.5.12.4/1980/" + CONSTANTS.name
ERA5_SINGLE = DATA_DIR / "era5" / "era5_central_asia_monthly_single_2010_2025" / "data_stream-moda_stepType-avgua.nc"

COLLECTION = "NASA/GSFC/MERRA/aer_nv/2"
DUSHANBE_LON = 68.86
DUSHANBE_LAT = 38.56
MAX_WORKERS = int(os.environ.get("MERRA2_3D_WORKERS", "4"))
START_MONTH = os.environ.get("MERRA2_3D_START_MONTH", "2010-01")
END_MONTH = os.environ.get("MERRA2_3D_END_MONTH", "2023-06")
EE_PROJECT = os.environ.get("EE_PROJECT", "project-6304b1d4-77dd-4f92-823")

MONTHLY_OUT = OUT_DIR / "merra2_3d_dust_profiles_monthly.csv"
STATUS_OUT = OUT_DIR / "merra2_3d_dust_profiles_status.csv"

G = 9.80665
LEVELS = list(range(1, 73))  # level 1 is the model top, level 72 the surface layer
DUST_BINS = ["DU001", "DU002", "DU003", "DU004", "DU005"]
DOMAIN = {"lat": (35.0, 50.0), "lon": (55.0, 90.0)}
TOP_KM = 12.0  # CALIOP V5 L3 altitude grid ends at 12.05 km AMSL
# Native indices of the true cell centres 35.0..50.0 N and 55.0..90.0 E.
LAT_INDEX = np.arange(280, 249, -1)  # north to south, as returned by computePixels
LON_INDEX = np.arange(376, 433)
LAT = -90.0 + 0.5 * LAT_INDEX
LON = -180.0 + 0.625 * LON_INDEX
# Nominal CALIOP bins (AMSL) and the bin midpoints used by the CALIOP occurrence index.
AMSL_BINS = [("0_2km", 0.0, 2.0, 1.0), ("2_5km", 2.0, 5.0, 3.5), ("5_10km", 5.0, 10.0, 7.5), ("10_15km", 10.0, TOP_KM, 12.5)]


def load_dotenv_keys() -> None:
    env = BASE_DIR / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = value.strip().strip('"').strip("'")


def initialize_ee():
    import ee
    import google.auth
    credentials, _ = google.auth.default(scopes=ee.oauth.SCOPES)
    ee.Initialize(credentials=credentials, project=os.environ.get("EE_PROJECT", EE_PROJECT))
    ee.data.setDeadline(600_000)  # a stalled request fails (and is retried on rerun) instead of blocking a worker
    return ee


def month_periods(start: str, end: str) -> list[pd.Period]:
    return list(pd.period_range(start=start, end=end, freq="M"))


def model_terrain_km() -> np.ndarray:
    """MERRA-2 surface geopotential height (km) on the extraction grid."""
    import netCDF4
    if not CONSTANTS.exists():
        import requests
        token = os.environ.get("EARTHDATA_TOKEN") or os.environ.get("Earthdata")
        if not token:
            raise RuntimeError("Set EARTHDATA_TOKEN (or Earthdata in .env) to download the MERRA-2 constants file")
        response = requests.get(CONSTANTS_URL, headers={"Authorization": "Bearer " + token.removeprefix("Bearer ")}, timeout=300)
        response.raise_for_status()
        CONSTANTS.parent.mkdir(parents=True, exist_ok=True)
        CONSTANTS.write_bytes(response.content)
    with netCDF4.Dataset(CONSTANTS) as ds:
        lat = np.asarray(ds["lat"][:], dtype=float)
        lon = np.asarray(ds["lon"][:], dtype=float)
        if not (np.allclose(lat[LAT_INDEX], LAT) and np.allclose(lon[LON_INDEX], LON)):
            raise ValueError("MERRA-2 constants grid does not match the extraction grid")
        phis = np.asarray(ds["PHIS"][:], dtype=float).squeeze()
    return phis[np.ix_(LAT_INDEX, LON_INDEX)] / G / 1000.0


def fetch_month(ee, period: pd.Period) -> Path:
    """Monthly means of per-layer dust burden (kg m-2) and thickness (m) on the native grid."""
    target = CELL_DIR / f"merra2_dust_layers_{period}.npz"
    if target.exists():
        return target

    def per_image(image):
        names = [f"B_{k}" for k in LEVELS]
        dust = None
        for dust_bin in DUST_BINS:
            q = image.select([f"{dust_bin}_{k}" for k in LEVELS]).rename(names)
            dust = q if dust is None else dust.add(q)
        delp = image.select([f"DELP_{k}" for k in LEVELS]).rename(names)
        rho = image.select([f"AIRDENS_{k}" for k in LEVELS]).rename(names)
        thickness = delp.divide(rho.multiply(G)).rename([f"DZ_{k}" for k in LEVELS])
        return dust.multiply(delp).divide(G).addBands(thickness).toFloat()

    start = period.to_timestamp().strftime("%Y-%m-%d")
    end = (period + 1).to_timestamp().strftime("%Y-%m-%d")
    collection = ee.ImageCollection(COLLECTION).filterDate(start, end)
    count = int(collection.size().getInfo())
    if count < 8 * 28:
        raise ValueError(f"Only {count} 3-hourly images for {period}")
    grid = {"dimensions": {"width": len(LON_INDEX), "height": len(LAT_INDEX)},
            "affineTransform": {"scaleX": 0.625, "shearX": 0, "translateX": -180.5 + 0.625 * LON_INDEX[0],
                                "shearY": 0, "scaleY": -0.5, "translateY": -90.5 + 0.5 * (LAT_INDEX[0] + 1)},
            "crsCode": "EPSG:4326"}
    array = ee.data.computePixels({"expression": collection.map(per_image).mean(),
                                   "fileFormat": "NUMPY_NDARRAY", "grid": grid})
    burden = np.stack([array[f"B_{k}"] for k in LEVELS]).astype(np.float32)
    thickness = np.stack([array[f"DZ_{k}"] for k in LEVELS]).astype(np.float32)
    if not (np.isfinite(burden).all() and np.isfinite(thickness).all() and (thickness > 0).all() and (burden >= 0).all()):
        raise ValueError(f"Invalid layer values for {period}")
    CELL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, burden_kg_m2=burden, thickness_m=thickness, lat=LAT, lon=LON,
                        image_count=count, month=str(period), collection=COLLECTION)
    return target


def layer_interval_mass(burden, lower, upper, low, high):
    """Mass of each layer inside [low, high] and the centre of the overlapping part.

    Mass is assumed uniform in height within a layer. Arrays are (level, lat, lon); low/high
    broadcast against (lat, lon).
    """
    a = np.maximum(lower, low)
    b = np.minimum(upper, high)
    overlap = np.clip(b - a, 0.0, None)
    return burden * overlap / (upper - lower), (a + b) / 2.0


def column_integrals(burden, thickness_m, terrain_km, blh_km: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-cell masses (kg m-2) and first moments (kg m-2 km) of the monthly-mean profile.

    Support is the model column from the cell's surface to TOP_KM above mean sea level.
    """
    burden = np.asarray(burden, dtype=float)
    dz = np.asarray(thickness_m, dtype=float) / 1000.0
    terrain = np.asarray(terrain_km, dtype=float)
    if burden.shape != dz.shape or burden.shape[1:] != terrain.shape or burden.shape[0] != len(LEVELS):
        raise ValueError("Burden, thickness and terrain shapes disagree")
    if np.any(dz <= 0) or np.any(burden < 0) or not np.isfinite(terrain).all():
        raise ValueError("Layer thickness must be positive, burden non-negative, terrain finite")
    top_agl = np.cumsum(dz[::-1], axis=0)[::-1]  # level 72 (last index) starts at the surface
    lower = top_agl - dz + terrain
    upper = top_agl + terrain
    mass, centre = layer_interval_mass(burden, lower, upper, -np.inf, TOP_KM)
    out = {"column": burden.sum(axis=0), "support": mass.sum(axis=0),
           "moment_amsl": (mass * centre).sum(axis=0), "moment_agl": (mass * (centre - terrain)).sum(axis=0)}
    for label, low, high, _ in AMSL_BINS:
        out[f"amsl_{label}"] = layer_interval_mass(burden, lower, upper, low, high)[0].sum(axis=0)
    out["agl_0_2km"] = layer_interval_mass(burden, lower, upper, -np.inf, np.minimum(terrain + 2.0, TOP_KM))[0].sum(axis=0)
    for label, height in blh_km.items():
        height = np.broadcast_to(np.asarray(height, dtype=float), terrain.shape)
        if not np.isfinite(height).all() or np.any(height < 0):
            raise ValueError("Boundary-layer heights must be finite and non-negative")
        out[f"above_{label}"] = layer_interval_mass(burden, lower, upper, terrain + height, TOP_KM)[0].sum(axis=0)
    return out


def cell_area_weights() -> np.ndarray:
    """Spherical area of each native cell's intersection with the study domain (relative units)."""
    south = np.clip(LAT - 0.25, *DOMAIN["lat"])
    north = np.clip(LAT + 0.25, *DOMAIN["lat"])
    west = np.clip(LON - 0.3125, *DOMAIN["lon"])
    east = np.clip(LON + 0.3125, *DOMAIN["lon"])
    return (np.sin(np.deg2rad(north)) - np.sin(np.deg2rad(south)))[:, None] * np.deg2rad(east - west)[None, :]


def era5_blh_km(month: str) -> dict[str, np.ndarray]:
    """Monthly-mean ERA5 BLH: collocated with each cell, regional grid mean, Dushanbe grid point.

    Regional and Dushanbe definitions match era5_blh_m and era5_dushanbe_blh_m in the joined table.
    """
    import xarray as xr
    with xr.open_dataset(ERA5_SINGLE) as ds:
        blh = ds["blh"].sel(valid_time=month).squeeze().load()
    collocated = blh.sel(latitude=xr.DataArray(LAT, dims="y"), longitude=xr.DataArray(LON, dims="x"), method="nearest")
    return {"collocated_blh": collocated.transpose("y", "x").to_numpy() / 1000.0,
            "regional_blh": float(blh.mean()) / 1000.0,
            "dushanbe_blh": float(blh.sel(latitude=DUSHANBE_LAT, longitude=DUSHANBE_LON, method="nearest")) / 1000.0}


def regional_row(path: Path, terrain_km: np.ndarray, weights: np.ndarray) -> dict:
    data = np.load(path)
    month = str(data["month"])
    if not (np.allclose(data["lat"], LAT) and np.allclose(data["lon"], LON)):
        raise ValueError(f"Unexpected grid in {path.name}")
    parts = column_integrals(data["burden_kg_m2"], data["thickness_m"], terrain_km, era5_blh_km(month))
    total = {key: float((weights * value).sum()) for key, value in parts.items()}
    area = float(weights.sum())
    support = total["support"]
    bins = np.array([total[f"amsl_{label}"] for label, *_ in AMSL_BINS])
    row = {"month": month, "scope": "regional", "image_count": int(data["image_count"]), "source_collection": COLLECTION,
           "support": f"model surface to {TOP_KM:g} km AMSL", "aggregation": "per-cell layer integrals, then area-weighted ratio of sums",
           "dust_column_burden_kg_m2": total["column"] / area,
           "dust_burden_support_kg_m2": support / area,
           "dust_center_altitude_amsl_km": total["moment_amsl"] / support,
           "dust_center_altitude_agl_km": total["moment_agl"] / support,
           "dust_fraction_agl_0_2km": total["agl_0_2km"] / support,
           "domain_mean_terrain_km": float((weights * terrain_km).sum()) / area}
    for (label, *_), value in zip(AMSL_BINS, bins):
        row[f"dust_fraction_amsl_norm_{label}"] = value / bins.sum()
    row["dust_bin_index_center_amsl_km"] = float(np.dot(bins / bins.sum(), [mid for *_, mid in AMSL_BINS]))
    for label in ("collocated_blh", "regional_blh", "dushanbe_blh"):
        row[f"dust_fraction_above_{label}"] = total[f"above_{label}"] / support
    return row


def main() -> None:
    import sys
    sys.path.insert(0, str(BASE_DIR / "scripts" / "analysis"))
    from reproducibility import write_run_record
    load_dotenv_keys()
    periods = month_periods(START_MONTH, END_MONTH)
    pending = [p for p in periods if not (CELL_DIR / f"merra2_dust_layers_{p}.npz").exists()]
    status = pd.read_csv(STATUS_OUT).to_dict("records") if STATUS_OUT.exists() and pending else []
    print(f"pending {len(pending)} of {len(periods)} months, {MAX_WORKERS} workers", flush=True)
    if pending:
        ee = initialize_ee()
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(fetch_month, ee, p): p for p in pending}
            for future in as_completed(futures):
                month = str(futures[future])
                try:
                    future.result()
                    status.append({"month": month, "status": "ok", "message": ""})
                    print(f"ready {month}", flush=True)
                except Exception as exc:
                    status.append({"month": month, "status": "failed", "message": str(exc)[:500]})
                    print(f"failed {month}: {exc}", flush=True)
                status[-1]["completed_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
                pd.DataFrame(status).drop_duplicates("month", keep="last").sort_values("month").to_csv(STATUS_OUT, index=False)
    paths = [CELL_DIR / f"merra2_dust_layers_{p}.npz" for p in periods]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} months not retrieved, e.g. {missing[:3]}")
    terrain = model_terrain_km()
    weights = cell_area_weights()
    rows = [regional_row(path, terrain, weights) for path in paths]
    pd.DataFrame(rows).to_csv(MONTHLY_OUT, index=False)
    write_run_record(MONTHLY_OUT.with_suffix(".run.json"), [CONSTANTS, ERA5_SINGLE, Path(__file__)], seed=None,
                     specification=f"{COLLECTION} {START_MONTH}..{END_MONTH}; monthly means of per-layer dust burden and thickness per native cell; "
                                   "heights from MERRA-2 PHIS; support surface-12 km AMSL; area-weighted ratios of sums over 35-50N 55-90E.")
    print(f"wrote {MONTHLY_OUT.relative_to(BASE_DIR)} ({len(rows)} months)")


if __name__ == "__main__":
    main()
