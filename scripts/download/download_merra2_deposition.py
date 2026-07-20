from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path

import pandas as pd
import requests
import xarray as xr

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data"
MERRA_DIR = DATA_DIR / "merra2" / "deposition"
RAW_DIR = MERRA_DIR / "raw"
MERRA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

CMR_GRANULES = "https://cmr.earthdata.nasa.gov/search/granules.json"
M2TMNXADG_COLLECTION = "C1276812865-GES_DISC"
MAX_WORKERS = int(os.environ.get("MERRA2_ADG_WORKERS", "4"))

DOMAINS = {
    "central_asia": {"lat_min": 35.0, "lat_max": 50.0, "lon_min": 55.0, "lon_max": 90.0},
    "pamir": {"lat_min": 36.5, "lat_max": 39.7, "lon_min": 68.0, "lon_max": 75.5},
    "tien_shan": {"lat_min": 40.0, "lat_max": 44.8, "lon_min": 68.0, "lon_max": 85.5},
}

GROUP_PREFIXES = {
    "dust_emission": ("DUEM",),
    "dust_dry_deposition": ("DUDP",),
    "dust_wet_deposition": ("DUWT",),
    "bc_dry_deposition": ("BCDP",),
    "bc_wet_deposition": ("BCWT",),
    "oc_dry_deposition": ("OCDP",),
    "oc_wet_deposition": ("OCWT",),
    "sulfate_dry_deposition": ("SUDP",),
    "sulfate_wet_deposition": ("SUWT",),
}


def granule_for_month(year: int, month: int) -> dict:
    start = f"{year:04d}-{month:02d}-01T00:00:00Z"
    end = f"{year + (month == 12):04d}-{1 if month == 12 else month + 1:02d}-01T00:00:00Z"
    response = requests.get(
        CMR_GRANULES,
        params={"collection_concept_id": M2TMNXADG_COLLECTION, "temporal": f"{start},{end}", "page_size": 1},
        timeout=30,
    )
    response.raise_for_status()
    entries = response.json()["feed"].get("entry", [])
    if not entries:
        raise FileNotFoundError(f"No MERRA-2 ADG granule for {year}-{month:02d}")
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
    target.unlink(missing_ok=True)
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


def variables_for_group(ds: xr.Dataset, prefixes: tuple[str, ...]) -> list[str]:
    return sorted(
        name
        for name in ds.data_vars
        if not name.startswith("Var_")
        and any(name.startswith(prefix) for prefix in prefixes)
        and {"lat", "lon"}.issubset(ds[name].dims)
    )


def domain_mean(ds: xr.Dataset, variable: str, domain: dict[str, float]) -> float:
    sub = ds[variable].sel(lat=slice(domain["lat_min"], domain["lat_max"]), lon=slice(domain["lon_min"], domain["lon_max"]))
    return float(sub.mean(skipna=True).values)


def extract_month(nc_path: Path, month: str, source_url: str) -> dict:
    with xr.open_dataset(nc_path) as ds:
        row = {"month": month, "source_url": source_url}
        for group, prefixes in GROUP_PREFIXES.items():
            names = variables_for_group(ds, prefixes)
            row[f"{group}_variables"] = " ".join(names)
            for domain_name, domain in DOMAINS.items():
                row[f"{domain_name}_{group}"] = sum(domain_mean(ds, name, domain) for name in names)
        return row


def process_month(year: int, month_num: int) -> dict:
    month = f"{year:04d}-{month_num:02d}"
    granule = granule_for_month(year, month_num)
    url = https_data_url(granule)
    nc_path = RAW_DIR / granule["title"].split(":")[-1]
    print(f"downloading ADG {month}", flush=True)
    download_file(url, nc_path)
    row = extract_month(nc_path, month, url)
    nc_path.unlink(missing_ok=True)
    print(f"ready ADG {month}", flush=True)
    return row


def target_months(done: set[str]) -> list[tuple[int, int]]:
    work = []
    for year in range(2010, 2026):
        for month_num in range(1, 13):
            if year == 2025 and month_num > 10:
                continue
            month = f"{year:04d}-{month_num:02d}"
            if month not in done:
                work.append((year, month_num))
    return work


def self_check(output: Path) -> None:
    frame = pd.read_csv(output)
    assert len(frame) >= 180, "expected long MERRA-2 ADG monthly coverage"
    assert frame["central_asia_dust_dry_deposition"].notna().any()
    assert frame["pamir_dust_wet_deposition"].notna().any()


def main() -> None:
    output = MERRA_DIR / "merra2_deposition_monthly_2010_2025.csv"
    status_path = MERRA_DIR / "merra2_deposition_download_status.csv"
    rows = pd.read_csv(output).to_dict("records") if output.exists() else []
    done = {row["month"] for row in rows}
    status_rows = pd.read_csv(status_path).to_dict("records") if status_path.exists() else []

    work = target_months(done)
    print(f"pending {len(work)} MERRA-2 ADG months with {MAX_WORKERS} workers")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_month, year, month_num): f"{year:04d}-{month_num:02d}" for year, month_num in work}
        for future in as_completed(futures):
            month = futures[future]
            try:
                rows.append(future.result())
                status_rows.append({"month": month, "status": "ok", "message": ""})
            except Exception as exc:
                status_rows.append({"month": month, "status": "failed", "message": str(exc)[:500]})
                print(f"failed ADG {month}: {exc}", flush=True)
            pd.DataFrame(rows).drop_duplicates("month", keep="last").sort_values("month").to_csv(output, index=False)
            pd.DataFrame(status_rows).drop_duplicates("month", keep="last").sort_values("month").to_csv(status_path, index=False)
    if work:
        self_check(output)


if __name__ == "__main__":
    main()

