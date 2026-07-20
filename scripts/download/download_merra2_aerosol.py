from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path

import pandas as pd
import requests
import xarray as xr

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data"
MERRA_DIR = DATA_DIR / "merra2" / "aerosol"
RAW_DIR = MERRA_DIR / "raw"
MERRA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

CMR_GRANULES = "https://cmr.earthdata.nasa.gov/search/granules.json"
M2TMNXAER_COLLECTION = "C1276812866-GES_DISC"
DUSHANBE = {"lat": 38.56, "lon": 68.86}
CENTRAL_ASIA = {"lat_min": 35.0, "lat_max": 50.0, "lon_min": 55.0, "lon_max": 90.0}
MAX_WORKERS = int(os.environ.get("MERRA2_WORKERS", "4"))


def granule_for_month(year: int, month: int) -> dict:
    start = f"{year:04d}-{month:02d}-01T00:00:00Z"
    end = f"{year + (month == 12):04d}-{1 if month == 12 else month + 1:02d}-01T00:00:00Z"
    response = requests.get(
        CMR_GRANULES,
        params={
            "collection_concept_id": M2TMNXAER_COLLECTION,
            "temporal": f"{start},{end}",
            "page_size": 1,
        },
        timeout=30,
    )
    response.raise_for_status()
    entries = response.json()["feed"].get("entry", [])
    if not entries:
        raise FileNotFoundError(f"No MERRA-2 aerosol granule for {year}-{month:02d}")
    return entries[0]


def https_data_url(granule: dict) -> str:
    for link in granule.get("links", []):
        href = link.get("href", "")
        rel = link.get("rel", "")
        if "data#" in rel and href.endswith(".nc4") and "data.gesdisc.earthdata.nasa.gov" in href:
            return href
    raise FileNotFoundError(f"No HTTPS data URL for {granule.get('title')}")


def download_file(url: str, target: Path) -> None:
    if target.exists() and target.stat().st_size > 1_000_000:
        return
    tmp = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, 6):
        try:
            with requests.Session() as session:
                with session.get(url, stream=True, timeout=(60, 900)) as response:
                    response.raise_for_status()
                    with tmp.open("wb") as handle:
                        for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                            if chunk:
                                handle.write(chunk)
            break
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 5:
                raise
    tmp.replace(target)


def tau_variables(ds: xr.Dataset) -> list[str]:
    candidates = []
    for name in ds.data_vars:
        upper = name.upper()
        if "TAU" in upper or "AOD" in upper:
            if {"time", "lat", "lon"}.issubset(set(ds[name].dims)):
                candidates.append(name)
    return sorted(candidates)


def extract_month(nc_path: Path, month: str, source_url: str) -> dict:
    with xr.open_dataset(nc_path) as ds:
        variables = tau_variables(ds)
        point = ds.sel(lat=DUSHANBE["lat"], lon=DUSHANBE["lon"], method="nearest")
        regional = ds.sel(
            lat=slice(CENTRAL_ASIA["lat_min"], CENTRAL_ASIA["lat_max"]),
            lon=slice(CENTRAL_ASIA["lon_min"], CENTRAL_ASIA["lon_max"]),
        )
        row = {"month": month, "source_url": source_url}
        for name in variables:
            row[f"dushanbe_{name}"] = float(point[name].mean(skipna=True).values)
            row[f"regional_{name}"] = float(regional[name].mean(skipna=True).values)
        return row


def process_month(year: int, month_num: int) -> dict:
    month = f"{year:04d}-{month_num:02d}"
    granule = granule_for_month(year, month_num)
    url = https_data_url(granule)
    nc_path = RAW_DIR / f"{granule['title'].split(':')[-1]}"
    print(f"downloading {month}", flush=True)
    download_file(url, nc_path)
    row = extract_month(nc_path, month, url)
    nc_path.unlink(missing_ok=True)
    print(f"ready {month}", flush=True)
    return row


def target_months(done: set[str]) -> list[tuple[int, int]]:
    months = []
    for year in range(2010, 2026):
        for month_num in range(1, 13):
            if year == 2025 and month_num > 10:
                continue
            month = f"{year:04d}-{month_num:02d}"
            if month not in done:
                months.append((year, month_num))
    return months


def main() -> None:
    output = MERRA_DIR / "merra2_aerosol_monthly_2010_2025.csv"
    status_path = MERRA_DIR / "merra2_download_status.csv"
    rows = pd.read_csv(output).to_dict("records") if output.exists() else []
    done = {row["month"] for row in rows}
    status_rows = pd.read_csv(status_path).to_dict("records") if status_path.exists() else []

    work = target_months(done)
    print(f"pending {len(work)} months with {MAX_WORKERS} workers")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_month, year, month_num): f"{year:04d}-{month_num:02d}" for year, month_num in work}
        for future in as_completed(futures):
            month = futures[future]
            try:
                rows.append(future.result())
                done.add(month)
                status_rows.append({"month": month, "status": "ok", "message": ""})
            except Exception as exc:
                status_rows.append({"month": month, "status": "failed", "message": str(exc)[:500]})
                print(f"failed {month}: {exc}", flush=True)
            pd.DataFrame(rows).sort_values("month").to_csv(output, index=False)
            pd.DataFrame(status_rows).drop_duplicates("month", keep="last").sort_values("month").to_csv(status_path, index=False)


if __name__ == "__main__":
    main()

