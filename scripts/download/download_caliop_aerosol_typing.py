from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data"
CALIOP_DIR = DATA_DIR / "caliop"
RAW_DIR = CALIOP_DIR / "raw"
RUNTIME_DIR = DATA_DIR / "runtime" / "hdf4"
CALIOP_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)
if os.name == "nt":
    os.add_dll_directory(str(RUNTIME_DIR.resolve()))
from pyhdf.SD import SD, SDC

CMR_GRANULES = "https://cmr.earthdata.nasa.gov/search/granules.json"
COLLECTION = "C3880523630-LARC_CLOUD"
PRODUCTS = {
    "V4-20": {
        "collection": "C3880523630-LARC_CLOUD",
        "default_start": "2010-01",
        "default_end": "2020-07",
        "tag": "v420",
    },
    "V4-21": {
        "collection": "C3880523642-LARC_CLOUD",
        "default_start": "2020-08",
        "default_end": "2021-12",
        "tag": "v421",
    },
    "V5-00": {
        "collection": "C3964849262-LARC_CLOUD",
        "default_start": "2010-01",
        "default_end": "2023-06",
        "tag": "v500",
    },
}
PRODUCT = os.environ.get("CALIOP_PRODUCT_VERSION", "V5-00")
if PRODUCT not in PRODUCTS:
    raise ValueError(f"Unsupported CALIOP_PRODUCT_VERSION={PRODUCT!r}; choose one of {sorted(PRODUCTS)}")
PRODUCT_CONFIG = PRODUCTS[PRODUCT]
COLLECTION = PRODUCT_CONFIG["collection"]
START_MONTH = os.environ.get("CALIOP_START_MONTH", PRODUCT_CONFIG["default_start"])
END_MONTH = os.environ.get("CALIOP_END_MONTH", PRODUCT_CONFIG["default_end"])
MAX_WORKERS = int(os.environ.get("CALIOP_WORKERS", "4"))
DUSHANBE = {"lat": 38.56, "lon": 68.86}
CENTRAL_ASIA = {"lat_min": 35.0, "lat_max": 50.0, "lon_min": 55.0, "lon_max": 90.0}
AOD_TYPES = {
    "total": "AOD_Mean",
    "dust": "AOD_Mean_Dust",
    "elevated_smoke": "AOD_Mean_Elevated_Smoke",
    "polluted_dust": "AOD_Mean_Polluted_Dust",
}
SAMPLE_TYPES = {
    "dust": "Samples_Aerosol_Detected_Accepted_Dust",
    "elevated_smoke": "Samples_Aerosol_Detected_Accepted_Elevated_Smoke",
    "polluted_dust": "Samples_Aerosol_Detected_Accepted_Polluted_Dust",
}
ALTITUDE_BINS = {"0_2km": (0, 2), "2_5km": (2, 5), "5_10km": (5, 10), "10_15km": (10, 15)}


def month_key(title: str) -> str:
    match = re.search(r"\.(\d{4})-(\d{2})([DN])\.hdf$", title)
    if not match:
        raise ValueError(f"Unexpected CALIOP title: {title}")
    return f"{match.group(1)}-{match.group(2)}{match.group(3)}"


def https_data_url(granule: dict) -> str:
    for link in granule.get("links", []):
        href = link.get("href", "")
        if href.endswith(".hdf") and "data.asdc.earthdata.nasa.gov" in href:
            return href
    raise FileNotFoundError(f"No CALIOP HDF URL for {granule.get('title')}")


def month_after(month: str) -> str:
    return (pd.Period(month, freq="M") + 1).strftime("%Y-%m")


def output_paths() -> tuple[Path, Path, Path]:
    if PRODUCT == "V4-20" and START_MONTH == "2010-01" and END_MONTH == "2020-07":
        return (
            CALIOP_DIR / "caliop_aerosol_typing_granules_2010_2020.csv",
            CALIOP_DIR / "caliop_aerosol_typing_monthly_2010_2020.csv",
            CALIOP_DIR / "caliop_download_status.csv",
        )
    tag = f"{START_MONTH.replace('-', '')}_{END_MONTH.replace('-', '')}_{PRODUCT_CONFIG['tag']}"
    return (
        CALIOP_DIR / f"caliop_aerosol_typing_granules_{tag}.csv",
        CALIOP_DIR / f"caliop_aerosol_typing_monthly_{tag}.csv",
        CALIOP_DIR / f"caliop_download_status_{tag}.csv",
    )


def list_granules() -> list[dict]:
    response = requests.get(
        CMR_GRANULES,
        params={
            "collection_concept_id": COLLECTION,
            "temporal": f"{START_MONTH}-01T00:00:00Z,{month_after(END_MONTH)}-01T00:00:00Z",
            "page_size": 2000,
            "sort_key": "start_date",
        },
        timeout=60,
    )
    response.raise_for_status()
    granules = response.json()["feed"].get("entry", [])
    return [g for g in granules if START_MONTH <= month_key(g["title"])[:7] <= END_MONTH]


def download_file(url: str, target: Path) -> None:
    if target.exists() and target.stat().st_size > 100_000_000:
        return
    tmp = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, 5):
        try:
            with requests.Session() as session:
                with session.get(url, stream=True, timeout=(60, 900)) as response:
                    response.raise_for_status()
                    with tmp.open("wb") as handle:
                        for chunk in response.iter_content(8 * 1024 * 1024):
                            if chunk:
                                handle.write(chunk)
            break
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 4:
                raise
    tmp.replace(target)


def clean_float(data: np.ndarray, valid_min: float = 0.0) -> np.ndarray:
    arr = np.asarray(data, dtype=float)
    arr[arr < valid_min] = np.nan
    return arr


def clean_count(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data, dtype=float)
    arr[arr < 0] = 0.0
    return arr


def extract_granule(path: Path, key: str, url: str) -> dict:
    hdf = SD(str(path), SDC.READ)
    lat = np.asarray(hdf.select("Latitude_Midpoint")[:], dtype=float).reshape(-1)
    lon = np.asarray(hdf.select("Longitude_Midpoint")[:], dtype=float).reshape(-1)
    alt = np.asarray(hdf.select("Altitude_Midpoint")[:], dtype=float).reshape(-1)
    lat_mask = (lat >= CENTRAL_ASIA["lat_min"]) & (lat <= CENTRAL_ASIA["lat_max"])
    lon_mask = (lon >= CENTRAL_ASIA["lon_min"]) & (lon <= CENTRAL_ASIA["lon_max"])
    lat_idx = int(np.argmin(np.abs(lat - DUSHANBE["lat"])))
    lon_idx = int(np.argmin(np.abs(lon - DUSHANBE["lon"])))
    region = np.ix_(lat_mask, lon_mask)
    row = {
        "granule": key,
        "month": key[:7],
        "orbit": "day" if key.endswith("D") else "night",
        "source_url": url,
        "dushanbe_grid_lat": lat[lat_idx],
        "dushanbe_grid_lon": lon[lon_idx],
    }
    for label, variable in AOD_TYPES.items():
        arr = clean_float(hdf.select(variable)[:])
        row[f"dushanbe_{label}_aod"] = float(arr[lat_idx, lon_idx])
        row[f"regional_{label}_aod"] = float(np.nanmean(arr[region]))
    for label in ("dust", "elevated_smoke", "polluted_dust"):
        denom = row["regional_total_aod"]
        row[f"regional_{label}_aod_fraction"] = row[f"regional_{label}_aod"] / denom if denom > 0 else np.nan

    searched = clean_count(hdf.select("Samples_Searched")[:])
    for label, variable in SAMPLE_TYPES.items():
        detected = clean_count(hdf.select(variable)[:])
        for bin_name, (low, high) in ALTITUDE_BINS.items():
            alt_mask = (alt >= low) & (alt < high)
            numerator = detected[lat_mask][:, lon_mask][:, :, alt_mask].sum()
            denominator = searched[lat_mask][:, lon_mask][:, :, alt_mask].sum()
            row[f"regional_{label}_detection_fraction_{bin_name}"] = float(numerator / denominator) if denominator else np.nan
    hdf.end()
    return row


def process_granule(granule: dict) -> dict:
    key = month_key(granule["title"])
    url = https_data_url(granule)
    target = RAW_DIR / granule["title"]
    print(f"downloading {key}", flush=True)
    download_file(url, target)
    row = extract_granule(target, key, url)
    target.unlink(missing_ok=True)
    print(f"ready {key}", flush=True)
    return row


def main() -> None:
    raw_output, monthly_output, status_output = output_paths()
    rows = pd.read_csv(raw_output).to_dict("records") if raw_output.exists() else []
    done = {row["granule"] for row in rows}
    status_rows = pd.read_csv(status_output).to_dict("records") if status_output.exists() else []
    granules = [g for g in list_granules() if month_key(g["title"]) not in done]
    print(f"product {PRODUCT} collection {COLLECTION}")
    print(f"window {START_MONTH} to {END_MONTH}")
    print(f"pending {len(granules)} CALIOP granules with {MAX_WORKERS} workers")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_granule, granule): month_key(granule["title"]) for granule in granules}
        for future in as_completed(futures):
            key = futures[future]
            try:
                rows.append(future.result())
                status_rows.append({"granule": key, "status": "ok", "message": ""})
            except Exception as exc:
                status_rows.append({"granule": key, "status": "failed", "message": str(exc)[:500]})
                print(f"failed {key}: {exc}", flush=True)
            frame = pd.DataFrame(rows).sort_values(["month", "orbit"])
            frame.to_csv(raw_output, index=False)
            numeric = frame.drop(columns=["granule", "orbit", "source_url"], errors="ignore")
            monthly = numeric.groupby("month", as_index=False).mean(numeric_only=True)
            monthly.to_csv(monthly_output, index=False)
            pd.DataFrame(status_rows).drop_duplicates("granule", keep="last").sort_values("granule").to_csv(status_output, index=False)


if __name__ == "__main__":
    main()

