from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import zipfile

import requests

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data"
STATION_DIR = DATA_DIR / "igra" / "stations"
STATION_DIR.mkdir(parents=True, exist_ok=True)
STATIONS = [
    "KZM00036872",
    "KZM00038341",
    "KZM00038064",
    "KZM00035394",
    "KZM00035671",
    "CHM00051709",
    "CHM00051828",
    "CHM00051463",
    "IRM00040745",
]
BASE_URL = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-por"
MAX_WORKERS = int(os.environ.get("IGRA_WORKERS", "2"))


def download_station(station: str) -> str:
    txt = STATION_DIR / f"{station}-data.txt"
    if txt.exists() and txt.stat().st_size > 1_000_000:
        return f"exists {station}"
    zip_path = STATION_DIR / f"{station}-data.txt.zip"
    url = f"{BASE_URL}/{station}-data.txt.zip"
    tmp = zip_path.with_suffix(zip_path.suffix + ".part")
    for attempt in range(1, 5):
        try:
            with requests.get(url, stream=True, timeout=(60, 900)) as response:
                response.raise_for_status()
                with tmp.open("wb") as handle:
                    for chunk in response.iter_content(4 * 1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            tmp.replace(zip_path)
            break
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 4:
                raise
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(STATION_DIR)
    return f"ready {station} {txt.stat().st_size}"


def main() -> None:
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(download_station, station): station for station in STATIONS}
        for future in as_completed(futures):
            station = futures[future]
            try:
                print(future.result(), flush=True)
            except Exception as exc:
                print(f"failed {station}: {exc}", flush=True)


if __name__ == "__main__":
    main()

