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
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLLECTION = "NASA/GSFC/MERRA/aer_nv/2"
CENTRAL_ASIA_BOUNDS = [55.0, 35.0, 90.0, 50.0]
DUSHANBE_LON = 68.86
DUSHANBE_LAT = 38.56
SCALE_M = int(os.environ.get("MERRA2_3D_SCALE_M", "55000"))
MAX_WORKERS = int(os.environ.get("MERRA2_3D_WORKERS", "3"))
START_MONTH = os.environ.get("MERRA2_3D_START_MONTH", "2010-01")
END_MONTH = os.environ.get("MERRA2_3D_END_MONTH", "2023-06")
EE_PROJECT = os.environ.get("EE_PROJECT", "project-6304b1d4-77dd-4f92-823")

MONTHLY_OUT = OUT_DIR / "merra2_3d_dust_profiles_monthly.csv"
LAYERS_OUT = OUT_DIR / "merra2_3d_dust_profile_layers_monthly.csv"
STATUS_OUT = OUT_DIR / "merra2_3d_dust_profiles_status.csv"

G = 9.80665
ALTITUDE_BINS_KM = [
    ("0_2km", 0.0, 2.0),
    ("2_5km", 2.0, 5.0),
    ("5_10km", 5.0, 10.0),
    ("10_15km", 10.0, 15.0),
    ("gt_15km", 15.0, np.inf),
]
DUST_BINS = ["DU001", "DU002", "DU003", "DU004", "DU005"]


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

    ee.Initialize(project=os.environ.get("EE_PROJECT", EE_PROJECT))
    return ee


def month_periods(start: str, end: str) -> list[pd.Period]:
    return list(pd.period_range(start=start, end=end, freq="M"))


def next_month(period: pd.Period) -> pd.Period:
    return period + 1


def overlap_fraction(lower_km: float, upper_km: float, bin_lower: float, bin_upper: float) -> float:
    upper = upper_km if np.isfinite(upper_km) else bin_upper
    if not np.isfinite(bin_upper):
        return 1.0 if upper_km > bin_lower else 0.0
    overlap = max(0.0, min(upper, bin_upper) - max(lower_km, bin_lower))
    thickness = max(upper_km - lower_km, 1e-12)
    return overlap / thickness


def profile_from_properties(month: str, scope: str, props: dict, image_count: int) -> tuple[dict, list[dict]]:
    levels = np.arange(1, 73)
    dust_mmr = np.asarray([props.get(f"DUST_{level}") for level in levels], dtype=float)
    delp = np.asarray([props.get(f"DELP_{level}") for level in levels], dtype=float)
    airdens = np.asarray([props.get(f"AIRDENS_{level}") for level in levels], dtype=float)
    valid = np.isfinite(dust_mmr) & np.isfinite(delp) & np.isfinite(airdens) & (airdens > 0) & (delp > 0)
    dust_mmr = np.where(valid, dust_mmr, 0.0)
    delp = np.where(valid, delp, np.nan)
    airdens = np.where(valid, airdens, np.nan)

    dust_burden = dust_mmr * delp / G
    dz_m = delp / G / airdens
    lower_m = np.full(72, np.nan)
    upper_m = np.full(72, np.nan)
    cumulative = 0.0
    # MERRA-2 native level 72 is the surface layer; level 1 is the top layer.
    for level in range(72, 0, -1):
        idx = level - 1
        if not np.isfinite(dz_m[idx]):
            continue
        lower_m[idx] = cumulative
        upper_m[idx] = cumulative + dz_m[idx]
        cumulative = upper_m[idx]
    center_km = (lower_m + upper_m) / 2000.0
    total = float(np.nansum(dust_burden))
    finite_mass = np.isfinite(dust_burden) & np.isfinite(center_km)
    center_altitude = float(np.nansum(dust_burden[finite_mass] * center_km[finite_mass]) / total) if total > 0 else np.nan

    bin_masses: dict[str, float] = {}
    for label, bin_lower, bin_upper in ALTITUDE_BINS_KM:
        mass = 0.0
        for idx in np.where(finite_mass)[0]:
            lower_km = lower_m[idx] / 1000.0
            upper_km = upper_m[idx] / 1000.0
            if not np.isfinite(lower_km) or not np.isfinite(upper_km):
                continue
            frac = overlap_fraction(lower_km, upper_km, bin_lower, bin_upper)
            mass += float(dust_burden[idx] * frac)
        bin_masses[label] = mass

    burden_0_15 = sum(bin_masses[label] for label, *_ in ALTITUDE_BINS_KM[:4])
    row = {
        "month": month,
        "scope": scope,
        "source_collection": COLLECTION,
        "image_count": image_count,
        "scale_m": SCALE_M,
        "dust_column_burden_kg_m2": total,
        "dust_burden_0_15km_kg_m2": burden_0_15,
        "dust_center_altitude_km": center_altitude,
        "dust_fraction_0_15km": burden_0_15 / total if total > 0 else np.nan,
    }
    for label, *_ in ALTITUDE_BINS_KM:
        mass = bin_masses[label]
        row[f"dust_burden_{label}_kg_m2"] = mass
        row[f"dust_fraction_{label}"] = mass / total if total > 0 else np.nan
        row[f"dust_fraction_0_15norm_{label}"] = mass / burden_0_15 if burden_0_15 > 0 and label != "gt_15km" else np.nan

    layer_rows = []
    for level in levels:
        idx = level - 1
        layer_rows.append(
            {
                "month": month,
                "scope": scope,
                "level": int(level),
                "dust_mmr_sum_kg_kg": float(dust_mmr[idx]) if np.isfinite(dust_mmr[idx]) else np.nan,
                "delp_pa": float(delp[idx]) if np.isfinite(delp[idx]) else np.nan,
                "air_density_kg_m3": float(airdens[idx]) if np.isfinite(airdens[idx]) else np.nan,
                "dust_burden_kg_m2": float(dust_burden[idx]) if np.isfinite(dust_burden[idx]) else np.nan,
                "layer_thickness_m": float(dz_m[idx]) if np.isfinite(dz_m[idx]) else np.nan,
                "lower_altitude_km": float(lower_m[idx] / 1000.0) if np.isfinite(lower_m[idx]) else np.nan,
                "upper_altitude_km": float(upper_m[idx] / 1000.0) if np.isfinite(upper_m[idx]) else np.nan,
                "center_altitude_km": float(center_km[idx]) if np.isfinite(center_km[idx]) else np.nan,
            }
        )
    return row, layer_rows


def extract_month(period: pd.Period) -> tuple[list[dict], list[dict]]:
    ee = initialize_ee()
    start = period.to_timestamp().strftime("%Y-%m-%d")
    end = next_month(period).to_timestamp().strftime("%Y-%m-%d")
    collection = ee.ImageCollection(COLLECTION).filterDate(start, end)
    image_count = int(collection.size().getInfo())
    if image_count == 0:
        raise FileNotFoundError(f"No MERRA-2 3D images for {period}")
    mean_image = collection.mean()
    dust_images = []
    for level in range(1, 73):
        dust_images.append(
            mean_image.select([f"{dust_bin}_{level}" for dust_bin in DUST_BINS])
            .reduce(ee.Reducer.sum())
            .rename(f"DUST_{level}")
        )
    selected = ee.Image.cat(
        dust_images
        + [mean_image.select([f"DELP_{level}" for level in range(1, 73)])]
        + [mean_image.select([f"AIRDENS_{level}" for level in range(1, 73)])]
    ).float()

    features = ee.FeatureCollection(
        [
            ee.Feature(
                ee.Geometry.Rectangle(CENTRAL_ASIA_BOUNDS, proj="EPSG:4326", geodesic=False),
                {"scope": "regional"},
            ),
            ee.Feature(
                ee.Geometry.Point([DUSHANBE_LON, DUSHANBE_LAT]).buffer(25000),
                {"scope": "dushanbe"},
            ),
        ]
    )
    reduced = selected.reduceRegions(
        collection=features,
        reducer=ee.Reducer.mean(),
        scale=SCALE_M,
        tileScale=4,
    ).getInfo()
    monthly_rows = []
    layer_rows = []
    for feature in reduced["features"]:
        props = feature["properties"]
        scope = props["scope"]
        row, layers = profile_from_properties(str(period), scope, props, image_count)
        monthly_rows.append(row)
        layer_rows.extend(layers)
    return monthly_rows, layer_rows


def write_outputs(monthly_rows: list[dict], layer_rows: list[dict], status_rows: list[dict]) -> None:
    if monthly_rows:
        pd.DataFrame(monthly_rows).sort_values(["month", "scope"]).to_csv(MONTHLY_OUT, index=False)
    if layer_rows:
        pd.DataFrame(layer_rows).sort_values(["month", "scope", "level"]).to_csv(LAYERS_OUT, index=False)
    if status_rows:
        pd.DataFrame(status_rows).drop_duplicates("month", keep="last").sort_values("month").to_csv(STATUS_OUT, index=False)


def main() -> None:
    load_dotenv_keys()
    initialize_ee()
    monthly_rows = pd.read_csv(MONTHLY_OUT).to_dict("records") if MONTHLY_OUT.exists() else []
    layer_rows = pd.read_csv(LAYERS_OUT).to_dict("records") if LAYERS_OUT.exists() else []
    status_rows = pd.read_csv(STATUS_OUT).to_dict("records") if STATUS_OUT.exists() else []
    done = {row["month"] for row in monthly_rows if row.get("scope") == "regional"}
    periods = [period for period in month_periods(START_MONTH, END_MONTH) if str(period) not in done]
    print(f"pending {len(periods)} months from {START_MONTH} to {END_MONTH} with {MAX_WORKERS} workers")
    if not periods:
        write_outputs(monthly_rows, layer_rows, status_rows)
        return

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(extract_month, period): period for period in periods}
        for future in as_completed(futures):
            period = futures[future]
            month = str(period)
            try:
                month_rows, month_layers = future.result()
                monthly_rows = [row for row in monthly_rows if row.get("month") != month]
                layer_rows = [row for row in layer_rows if row.get("month") != month]
                monthly_rows.extend(month_rows)
                layer_rows.extend(month_layers)
                status_rows.append(
                    {
                        "month": month,
                        "status": "ok",
                        "message": "",
                        "completed_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    }
                )
                print(f"ready {month}", flush=True)
            except Exception as exc:
                status_rows.append(
                    {
                        "month": month,
                        "status": "failed",
                        "message": str(exc)[:500],
                        "completed_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    }
                )
                print(f"failed {month}: {exc}", flush=True)
            write_outputs(monthly_rows, layer_rows, status_rows)

    assert MONTHLY_OUT.exists() and MONTHLY_OUT.stat().st_size > 0
    assert LAYERS_OUT.exists() and LAYERS_OUT.stat().st_size > 0
    assert STATUS_OUT.exists() and STATUS_OUT.stat().st_size > 0
    print(pd.DataFrame(monthly_rows).groupby("scope")["month"].nunique().to_string())


if __name__ == "__main__":
    main()
