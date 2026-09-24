"""Download CATS-ISS L2O 5 km layer granules (Mode 7.2, V3-01, day and night) crossing the study domain.

Granules are listed through NASA CMR with the domain bounding box and fetched from the NASA ASDC
with the Earthdata bearer token (EARTHDATA_TOKEN or Earthdata in .env). Raw HDF5 files go to
Data/cats/raw/ (ignored by git); the granule manifest with sizes and status is kept in
Data/cats/cats_l2o_05kmlay_granules.csv.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).resolve().parents[2]
OUT_DIR = BASE / "Data" / "cats"
RAW_DIR = OUT_DIR / "raw"
MANIFEST = OUT_DIR / "cats_l2o_05kmlay_granules.csv"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
COLLECTIONS = {  # CATS-ISS_L2O_{N,D}-M7.2-V3-01_05kmLay
    "night": "C3880593226-LARC_CLOUD",
    "day": "C3880593097-LARC_CLOUD",
}
BBOX = "55,35,90,50"
WORKERS = int(os.environ.get("CATS_WORKERS", "16"))


def token() -> str:
    env = BASE / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("//"):
                continue
            sep = "=" if "=" in s else ":" if ":" in s else None
            if sep:
                key, value = s.split(sep, 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    value = os.environ.get("EARTHDATA_TOKEN") or os.environ.get("Earthdata")
    if not value:
        raise RuntimeError("Missing Earthdata bearer token (EARTHDATA_TOKEN or Earthdata in .env)")
    return value


def list_granules() -> pd.DataFrame:
    rows = []
    for mode, concept in COLLECTIONS.items():
        search_after = None
        while True:
            headers = {"CMR-Search-After": search_after} if search_after else {}
            r = requests.get(CMR, params={"collection_concept_id": concept, "bounding_box": BBOX,
                                          "page_size": 2000}, headers=headers, timeout=120)
            r.raise_for_status()
            entries = r.json()["feed"]["entry"]
            for e in entries:
                url = next(l["href"] for l in e["links"] if l["href"].endswith(".hdf5") and "asdc" in l["href"])
                rows.append({"mode": mode, "granule": e["title"], "url": url, "cmr_size_mb": float(e.get("granule_size") or 0)})
            search_after = r.headers.get("CMR-Search-After")
            if not entries or not search_after:
                break
    return pd.DataFrame(rows).drop_duplicates("granule").sort_values("granule").reset_index(drop=True)


def fetch(row: pd.Series, headers: dict) -> dict:
    target = RAW_DIR / row["granule"]
    for attempt in range(1, 5):
        try:
            with requests.get(row["url"], headers=headers, stream=True, timeout=(60, 600)) as r:
                r.raise_for_status()
                size = int(r.headers.get("Content-Length", 0))
                if target.exists() and size and target.stat().st_size == size:
                    return {"granule": row["granule"], "bytes": size, "status": "exists"}
                tmp = target.with_suffix(".part")
                with tmp.open("wb") as handle:
                    for chunk in r.iter_content(1 << 20):
                        handle.write(chunk)
            if size and tmp.stat().st_size != size:
                raise OSError(f"size {tmp.stat().st_size} != {size}")
            tmp.replace(target)
            return {"granule": row["granule"], "bytes": target.stat().st_size, "status": "downloaded"}
        except Exception as exc:  # retried, then recorded
            error = str(exc)[:200]
    return {"granule": row["granule"], "bytes": 0, "status": f"failed: {error}"}


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    granules = list_granules()
    headers = {"Authorization": f"Bearer {token()}"}
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(fetch, row, headers) for _, row in granules.iterrows()]
        results = [f.result() for f in as_completed(futures)]
    manifest = granules.merge(pd.DataFrame(results), on="granule")
    manifest.to_csv(MANIFEST, index=False)
    print(manifest.status.str.split(":").str[0].value_counts().to_string())


if __name__ == "__main__":
    main()
