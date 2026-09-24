from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, UTC
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[2]
MANIFEST = BASE_DIR / "outputs" / "tables" / "trajectories" / "full_source_attribution_manifest.csv"
OUT_DIR = BASE_DIR / "Data" / "hysplit" / "met" / "gdas1"
STATUS_OUT = OUT_DIR / "gdas1_download_status.csv"
MANIFEST_OUT = OUT_DIR / "gdas1_required_files.csv"

S3_BASE = "https://noaa-oar-arl-hysplit-pds.s3.amazonaws.com"
MONTH_ABBR = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


@dataclass(frozen=True)
class RequiredFile:
    key: str
    filename: str
    year: int
    month: int
    week: int


def month_week(day: int) -> int:
    return min((day - 1) // 7 + 1, 5)


def gdas1_key(date: datetime) -> RequiredFile:
    month = MONTH_ABBR[date.month - 1]
    yy = f"{date.year % 100:02d}"
    week = month_week(date.day)
    filename = f"gdas1.{month}{yy}.w{week}"
    return RequiredFile(key=f"gdas1/{date.year}/{filename}", filename=filename, year=date.year, month=date.month, week=week)


def dates_between(start: datetime, end: datetime) -> list[datetime]:
    lo, hi = sorted([start, end])
    days = []
    current = datetime(lo.year, lo.month, lo.day)
    stop = datetime(hi.year, hi.month, hi.day)
    while current <= stop:
        days.append(current)
        current += timedelta(days=1)
    return days


def required_from_manifest() -> list[RequiredFile]:
    if not MANIFEST.exists():
        raise FileNotFoundError(f"Missing source-attribution manifest: {MANIFEST}")
    manifest = pd.read_csv(MANIFEST)
    needed = set()
    for row in manifest.itertuples(index=False):
        start = pd.Timestamp(row.start_time_utc).to_pydatetime()
        end = start + timedelta(hours=float(row.duration_hours))
        for date in dates_between(start, end):
            needed.add(gdas1_key(date))
    return sorted(needed, key=lambda item: (item.year, item.month, item.week))


def required_from_range(start_month: str, end_month: str) -> list[RequiredFile]:
    periods = pd.period_range(start_month, end_month, freq="M")
    needed = set()
    for period in periods:
        month_start = period.to_timestamp().to_pydatetime()
        month_end = (period + 1).to_timestamp().to_pydatetime() - timedelta(days=1)
        for date in dates_between(month_start, month_end):
            needed.add(gdas1_key(date))
    return sorted(needed, key=lambda item: (item.year, item.month, item.week))


def object_size(key: str) -> int | None:
    response = requests.get(
        S3_BASE,
        params={"list-type": "2", "prefix": key, "max-keys": "1"},
        timeout=60,
    )
    response.raise_for_status()
    root = ET.fromstring(response.text)
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    for content in root.findall("s3:Contents", ns):
        found_key = content.findtext("s3:Key", default="", namespaces=ns)
        if found_key == key:
            return int(content.findtext("s3:Size", default="0", namespaces=ns))
    return None


SEGMENT_BYTES = 4 * 1024 * 1024
SEGMENT_WORKERS = int(os.environ.get("HYSPLIT_GDAS1_SEGMENT_WORKERS", "24"))


def fetch_ranges(url: str, target: Path, size: int) -> None:
    """Download url as parallel byte ranges; a single connection to the bucket is throttled
    to tens of KB/s, so each ~600 MB weekly file is split and reassembled."""
    ranges = [(start, min(start + SEGMENT_BYTES, size) - 1) for start in range(0, size, SEGMENT_BYTES)]

    def fetch(bounds: tuple[int, int]) -> tuple[int, bytes]:
        start, end = bounds
        for attempt in range(1, 6):
            try:
                response = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=(60, 900))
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


def download_one(item: RequiredFile, dry_run: bool) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / item.filename
    url = f"{S3_BASE}/{item.key}"
    try:
        size = object_size(item.key)
        if size is None:
            return {
                "key": item.key,
                "filename": item.filename,
                "status": "missing_remote",
                "message": "Object was not listed in NOAA public S3 bucket.",
                "bytes": 0,
                "path": str(path.resolve()),
            }
        if path.exists() and path.stat().st_size == size:
            return {
                "key": item.key,
                "filename": item.filename,
                "status": "exists",
                "message": "",
                "bytes": size,
                "path": str(path.resolve()),
            }
        if dry_run:
            return {
                "key": item.key,
                "filename": item.filename,
                "status": "planned",
                "message": "Dry run; file not downloaded.",
                "bytes": size,
                "path": str(path.resolve()),
            }
        tmp = path.with_suffix(path.suffix + ".part")
        fetch_ranges(url, tmp, size)
        if tmp.stat().st_size != size:
            raise IOError(f"Downloaded {tmp.stat().st_size} bytes but remote object is {size} bytes")
        tmp.replace(path)
        return {
            "key": item.key,
            "filename": item.filename,
            "status": "downloaded",
            "message": "",
            "bytes": size,
            "path": str(path.resolve()),
        }
    except Exception as exc:
        return {
            "key": item.key,
            "filename": item.filename,
            "status": "failed",
            "message": str(exc)[:500],
            "bytes": 0,
            "path": str(path.resolve()),
        }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    start_month = os.environ.get("HYSPLIT_GDAS1_START_MONTH")
    end_month = os.environ.get("HYSPLIT_GDAS1_END_MONTH")
    if start_month and end_month:
        required = required_from_range(start_month, end_month)
        target_source = f"range:{start_month}:{end_month}"
    else:
        required = required_from_manifest()
        target_source = str(MANIFEST)
    dry_run = os.environ.get("HYSPLIT_GDAS1_DRY_RUN", "0").lower() in {"1", "true", "yes"}
    workers = max(1, int(os.environ.get("HYSPLIT_GDAS1_WORKERS", "4")))
    manifest = pd.DataFrame([item.__dict__ for item in required])
    manifest["target_source"] = target_source
    manifest.to_csv(MANIFEST_OUT, index=False)

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_one, item, dry_run) for item in required]
        for future in as_completed(futures):
            rows.append(future.result())
    status = pd.DataFrame(rows).sort_values(["key"]).reset_index(drop=True)
    status["completed_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    status["dry_run"] = dry_run
    status.to_csv(STATUS_OUT, index=False)
    total_gb = status["bytes"].sum() / 1_000_000_000
    counts = status["status"].value_counts().to_dict()
    print(f"Required GDAS1 files: {len(required)}; total listed size: {total_gb:.2f} GB; statuses: {counts}")
    print(f"Manifest: {MANIFEST_OUT}")
    print(f"Status: {STATUS_OUT}")


if __name__ == "__main__":
    main()
