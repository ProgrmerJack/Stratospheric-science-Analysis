from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, UTC
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data" / "caliop" / "l2"
RAW_DIR = DATA_DIR / "raw"
RUNTIME_DIR = BASE_DIR / "Data" / "runtime" / "hdf4"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)
if RUNTIME_DIR.exists():
    os.add_dll_directory(str(RUNTIME_DIR.resolve()))

CMR_GRANULES = "https://cmr.earthdata.nasa.gov/search/granules.json"
COLLECTION = "C3551627908-LARC_CLOUD"  # CAL_LID_L2_05kmAPro-Standard-V5-00
START_DATE = os.environ.get("CALIOP_L2_START_DATE", "2010-01-01")
END_DATE = os.environ.get("CALIOP_L2_END_DATE", "2023-06-30")
MAX_WORKERS = int(os.environ.get("CALIOP_L2_WORKERS", "3"))
KEEP_RAW = os.environ.get("CALIOP_L2_KEEP_RAW", "0") == "1"
CENTRAL_ASIA = {"lat_min": 35.0, "lat_max": 50.0, "lon_min": 55.0, "lon_max": 90.0}

DAILY_OUT = DATA_DIR / "caliop_l2_curtain_profiles_daily.csv"
BINS_OUT = DATA_DIR / "caliop_l2_curtain_profile_bins_daily.csv"
STATUS_OUT = DATA_DIR / "caliop_l2_curtain_status.csv"

ALTITUDE_BINS_KM = [
    ("0_2km", 0.0, 2.0),
    ("2_5km", 2.0, 5.0),
    ("5_10km", 5.0, 10.0),
    ("10_15km", 10.0, 15.0),
]
LAT_NAMES = ["Latitude", "Latitude_Midpoint"]
LON_NAMES = ["Longitude", "Longitude_Midpoint"]
ALT_NAMES = ["Lidar_Data_Altitudes", "Altitude", "Altitude_Midpoint"]
EXT_NAMES = ["Extinction_Coefficient_532", "Aerosol_Extinction_Coefficient_532"]


def load_env() -> None:
    env = BASE_DIR / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            continue
        sep = "=" if "=" in stripped else ":" if ":" in stripped else None
        if not sep:
            continue
        key, value = stripped.split(sep, 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def earthdata_headers() -> dict[str, str]:
    load_env()
    token = os.environ.get("EARTHDATA_TOKEN") or os.environ.get("Earthdata")
    if not token:
        raise RuntimeError("Missing Earthdata bearer token. Set EARTHDATA_TOKEN or Earthdata in .env.")
    return {"Authorization": f"Bearer {token}"}


def granule_key(title: str) -> str:
    match = re.search(r"(\d{4}-\d{2}-\d{2})T?(\d{2}-\d{2}-\d{2})?", title)
    if match:
        return match.group(0).replace(":", "-")
    return Path(title).stem


def data_url(granule: dict) -> str:
    for link in granule.get("links", []):
        href = link.get("href", "")
        if href.endswith(".hdf") and "data.asdc.earthdata.nasa.gov" in href:
            return href
    raise FileNotFoundError(f"No ASDC HDF link for {granule.get('title')}")


def list_granules() -> list[dict]:
    rows: list[dict] = []
    page = 1
    while True:
        response = requests.get(
            CMR_GRANULES,
            params={
                "collection_concept_id": COLLECTION,
                "temporal": f"{START_DATE}T00:00:00Z,{END_DATE}T23:59:59Z",
                "bounding_box": "55,35,90,50",
                "page_size": 2000,
                "page_num": page,
                "sort_key": "start_date",
            },
            timeout=90,
        )
        response.raise_for_status()
        chunk = response.json()["feed"].get("entry", [])
        rows.extend(chunk)
        if len(chunk) < 2000:
            return rows
        page += 1


def download_file(url: str, target: Path) -> None:
    if target.exists() and target.stat().st_size > 100_000:
        return
    tmp = target.with_suffix(target.suffix + ".part")
    headers = earthdata_headers()
    with requests.get(url, headers=headers, stream=True, timeout=(60, 900)) as response:
        response.raise_for_status()
        with tmp.open("wb") as handle:
            for chunk in response.iter_content(8 * 1024 * 1024):
                if chunk:
                    handle.write(chunk)
    tmp.replace(target)


def read_sds(hdf, names: list[str]) -> np.ndarray:
    available = hdf.datasets().keys()
    for name in names:
        if name in available:
            return np.asarray(hdf.select(name)[:], dtype=float)
    raise KeyError(f"None of {names} found in CALIOP L2 file")


def profile_axis(ext: np.ndarray, altitude: np.ndarray) -> np.ndarray:
    ext = np.asarray(ext, dtype=float)
    ext[ext <= -9000] = np.nan
    ext[ext < 0] = np.nan
    if ext.shape[-1] == len(altitude):
        return ext
    if ext.shape[0] == len(altitude):
        return ext.T
    raise ValueError(f"Cannot align extinction shape {ext.shape} with altitude length {len(altitude)}")


def profile_coords(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        return arr
    return np.nanmean(arr, axis=1)


def weighted_center(ext: np.ndarray, altitude: np.ndarray) -> float:
    weights = np.nanmean(ext, axis=0)
    valid = np.isfinite(weights) & (weights > 0) & np.isfinite(altitude)
    total = weights[valid].sum()
    return float(np.sum(weights[valid] * altitude[valid]) / total) if total > 0 else np.nan


def extract_granule(path: Path, title: str, url: str) -> tuple[dict, list[dict]]:
    from pyhdf.SD import SD, SDC

    hdf = SD(str(path), SDC.READ)
    lat = profile_coords(read_sds(hdf, LAT_NAMES))
    lon = profile_coords(read_sds(hdf, LON_NAMES))
    altitude = np.asarray(read_sds(hdf, ALT_NAMES), dtype=float).reshape(-1)
    extinction = profile_axis(read_sds(hdf, EXT_NAMES), altitude)
    hdf.end()

    mask = (
        (lat >= CENTRAL_ASIA["lat_min"])
        & (lat <= CENTRAL_ASIA["lat_max"])
        & (lon >= CENTRAL_ASIA["lon_min"])
        & (lon <= CENTRAL_ASIA["lon_max"])
    )
    if not mask.any():
        raise ValueError("Granule has no Central Asia profiles after extraction")
    sub = extinction[mask, :]
    date = re.search(r"(\d{4}-\d{2}-\d{2})", title)
    day = date.group(1) if date else "unknown"
    profile_count = int(mask.sum())
    total_ext = float(np.nansum(np.nanmean(sub, axis=0)))
    center = weighted_center(sub, altitude)
    row = {
        "date": day,
        "granule": title,
        "source_url": url,
        "profile_count": profile_count,
        "mean_lat": float(np.nanmean(lat[mask])),
        "mean_lon": float(np.nanmean(lon[mask])),
        "aerosol_extinction_center_altitude_km": center,
        "mean_profile_extinction_sum": total_ext,
    }
    bin_rows = []
    for label, low, high in ALTITUDE_BINS_KM:
        bin_mask = (altitude >= low) & (altitude < high)
        value = float(np.nansum(np.nanmean(sub[:, bin_mask], axis=0)))
        row[f"extinction_fraction_{label}"] = value / total_ext if total_ext > 0 else np.nan
        bin_rows.append(
            {
                "date": day,
                "granule": title,
                "altitude_bin": label,
                "profile_count": profile_count,
                "mean_extinction_sum": value,
                "extinction_fraction": value / total_ext if total_ext > 0 else np.nan,
            }
        )
    return row, bin_rows


def process(granule: dict) -> tuple[dict, list[dict]]:
    title = granule["title"]
    url = data_url(granule)
    target = RAW_DIR / Path(url).name
    download_file(url, target)
    row, bins = extract_granule(target, title, url)
    if not KEEP_RAW:
        target.unlink(missing_ok=True)
    return row, bins


def main() -> None:
    existing = pd.read_csv(DAILY_OUT).to_dict("records") if DAILY_OUT.exists() else []
    existing_bins = pd.read_csv(BINS_OUT).to_dict("records") if BINS_OUT.exists() else []
    status = pd.read_csv(STATUS_OUT).to_dict("records") if STATUS_OUT.exists() else []
    done = {row["granule"] for row in existing}
    granules = [g for g in list_granules() if g["title"] not in done]
    print(f"pending {len(granules)} CALIOP L2 granules from {START_DATE} to {END_DATE}", flush=True)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process, granule): granule for granule in granules}
        for future in as_completed(futures):
            granule = futures[future]
            title = granule["title"]
            try:
                row, bins = future.result()
                existing.append(row)
                existing_bins.extend(bins)
                status.append({"granule": title, "status": "ok", "message": "", "completed_utc": datetime.now(UTC).isoformat()})
                print(f"ready {title}", flush=True)
            except Exception as exc:
                status.append({"granule": title, "status": "failed", "message": str(exc)[:500], "completed_utc": datetime.now(UTC).isoformat()})
                print(f"failed {title}: {exc}", flush=True)
            if existing:
                pd.DataFrame(existing).drop_duplicates("granule", keep="last").sort_values(["date", "granule"]).to_csv(DAILY_OUT, index=False)
            if existing_bins:
                pd.DataFrame(existing_bins).drop_duplicates(["granule", "altitude_bin"], keep="last").sort_values(["date", "granule", "altitude_bin"]).to_csv(BINS_OUT, index=False)
            pd.DataFrame(status).drop_duplicates("granule", keep="last").sort_values("granule").to_csv(STATUS_OUT, index=False)
    assert STATUS_OUT.exists() and STATUS_OUT.stat().st_size > 0
    if existing:
        print(pd.DataFrame(existing).groupby("date")["granule"].nunique().tail().to_string())


if __name__ == "__main__":
    main()
