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
# Sounding-derived parameters (parcel-method mixed-layer height, used for the radiosonde
# boundary-layer reference); igra2-derived-format.txt, NOAA NCEI.
DERIVED_DIR = DATA_DIR / "igra" / "derived"
DERIVED_DIR.mkdir(parents=True, exist_ok=True)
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
# Remaining IGRA2 stations inside 35-50 N, 55-90 E with records after 2010 (NOAA station list of
# 2026-09-22); used only for the extended-network sensitivity of the stability index.
EXTENDED_STATIONS = [
    "AFM00040911",  # Mazar-i-Sharif
    "AFM00040913",  # Kunduz
    "CHM00051076",  # Altay
    "CHM00051156",  # Hoboksar
    "CHM00051243",  # Karamay
    "CHM00051431",  # Yining
    "CHM00051644",  # Kuqa
    "CHM00051656",  # Korla
    "CHM00051777",  # Ruoqiang
    "CHM00051839",  # Minfeng
    "KZM00036870",  # Almaty OGMS (ended 2011)
    "PKM00041506",  # Chitral
    "PKM00041515",  # Drosh
]
BASE_URL = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-por"
DERIVED_URL = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/derived-por"
MAX_WORKERS = int(os.environ.get("IGRA_WORKERS", "2"))
SEGMENT_WORKERS = int(os.environ.get("IGRA_SEGMENT_WORKERS", "24"))


def fetch_segmented(url: str, target: Path, segment_bytes: int = 2 * 1024 * 1024) -> None:
    """Download url to target as parallel byte-range requests.

    NCEI serves each connection at roughly 30 KB/s regardless of client bandwidth, and the limit
    is per connection, so the file is split into ranges fetched concurrently and reassembled.
    The assembled size is checked against Content-Length before the file is accepted.
    """
    head = requests.head(url, timeout=60, allow_redirects=True)
    head.raise_for_status()
    size = int(head.headers["Content-Length"])
    ranges = [(start, min(start + segment_bytes, size) - 1) for start in range(0, size, segment_bytes)]

    def fetch(bounds: tuple[int, int]) -> tuple[int, bytes]:
        start, end = bounds
        for attempt in range(1, 6):
            try:
                response = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=(60, 600))
                response.raise_for_status()
                if response.status_code != 206 or len(response.content) != end - start + 1:
                    raise OSError(f"bad range response for {start}-{end}")
                return start, response.content
            except Exception:
                if attempt == 5:
                    raise
        raise AssertionError("unreachable")

    with target.open("wb") as handle:
        handle.truncate(size)
        with ThreadPoolExecutor(max_workers=SEGMENT_WORKERS) as pool:
            for start, content in pool.map(fetch, ranges):
                handle.seek(start)
                handle.write(content)
    if target.stat().st_size != size:
        target.unlink(missing_ok=True)
        raise OSError(f"size mismatch for {url}")


def download_station(station: str, kind: str = "data") -> str:
    """kind="data" for soundings (data-por), "drvd" for derived parameters (derived-por)."""
    target_dir, base_url = (STATION_DIR, BASE_URL) if kind == "data" else (DERIVED_DIR, DERIVED_URL)
    txt = target_dir / f"{station}-{kind}.txt"
    if txt.exists() and txt.stat().st_size > 100_000:
        return f"exists {station} {kind}"
    zip_path = target_dir / f"{station}-{kind}.txt.zip"
    url = f"{base_url}/{station}-{kind}.txt.zip"
    tmp = zip_path.with_suffix(zip_path.suffix + ".part")
    fetch_segmented(url, tmp)
    tmp.replace(zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(target_dir)
    return f"ready {station} {kind} {txt.stat().st_size}"


def main() -> None:
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        jobs = [(station, "data") for station in STATIONS + EXTENDED_STATIONS] + [(station, "drvd") for station in STATIONS]
        futures = {executor.submit(download_station, station, kind): f"{station} {kind}" for station, kind in jobs}
        for future in as_completed(futures):
            station = futures[future]
            try:
                print(future.result(), flush=True)
            except Exception as exc:
                print(f"failed {station}: {exc}", flush=True)


if __name__ == "__main__":
    main()

