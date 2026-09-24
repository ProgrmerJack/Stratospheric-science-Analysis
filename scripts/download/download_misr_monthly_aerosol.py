"""Download MISR Level 3 monthly Component Global Aerosol files (MIL3MAEN V004, 0.5 deg, F15_0032).

Lists granules through NASA CMR (July 2010 onward; the standard V004 series ends in September 2022),
downloads them from the NASA ASDC with the Earthdata bearer token, and keeps only the study-domain
subset (30-55 N, 45-100 E) of the aerosol variables needed, so the raw ~60 MB global files are not
retained. Output: Data/misr/misr_mil3maen_domain_2010_2022.nc and a granule manifest CSV.
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import requests
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_cats_l2o_layers import token  # noqa: E402

BASE = Path(__file__).resolve().parents[2]
OUT_DIR = BASE / "Data" / "misr"
OUT = OUT_DIR / "misr_mil3maen_domain_2010_2022.nc"
MANIFEST = OUT_DIR / "misr_mil3maen_granules.csv"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
VARIABLES = ["Aerosol_Optical_Depth", "Aerosol_Optical_Depth_Count", "Small_Mode_Aerosol_Optical_Depth",
             "Medium_Mode_Aerosol_Optical_Depth", "Large_Mode_Aerosol_Optical_Depth",
             "Nonspherical_Aerosol_Optical_Depth"]
LAT, LON = (30.0, 55.0), (45.0, 100.0)


def list_granules() -> pd.DataFrame:
    r = requests.get(CMR, params={"short_name": "MIL3MAEN", "version": "004", "page_size": 500,
                                  "temporal": "2010-07-01T00:00:00Z,2025-10-31T23:59:59Z"}, timeout=120)
    r.raise_for_status()
    rows = []
    for e in r.json()["feed"]["entry"]:
        if not e["title"].endswith("_F15_0032.nc"):  # the 0.5-degree F08 duplicate series stops in 2017
            continue
        url = next(l["href"] for l in e["links"] if l["href"].endswith(".nc"))
        rows.append({"month": e["time_start"][:7], "granule": e["title"], "url": url})
    return pd.DataFrame(rows).sort_values("month").reset_index(drop=True)


def subset(path: Path, month: str) -> xr.Dataset:
    ds = xr.open_dataset(path, group="Aerosol_Parameter_Average")
    ds = ds[VARIABLES].isel(Optical_Depth_Range=0)  # 'all' AOD range
    ds = ds.sel(Latitude=slice(LAT[1], LAT[0]) if ds.Latitude[0] > ds.Latitude[-1] else slice(*LAT),
                Longitude=slice(*LON)).load()
    ds.close()
    return ds.expand_dims(month=[month])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    granules = list_granules()
    headers = {"Authorization": f"Bearer {token()}"}
    parts, status = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for row in granules.itertuples():
            target = Path(tmp) / row.granule
            for attempt in range(4):
                try:
                    r = requests.get(row.url, headers=headers, timeout=(60, 900))
                    r.raise_for_status()
                    if int(r.headers.get("Content-Length", len(r.content))) != len(r.content):
                        raise OSError("size mismatch")
                    target.write_bytes(r.content)
                    parts.append(subset(target, row.month))
                    status.append({"month": row.month, "granule": row.granule, "bytes": len(r.content), "status": "ok"})
                    target.unlink()
                    break
                except Exception as exc:  # retried, then recorded
                    error = str(exc)[:200]
            else:
                status.append({"month": row.month, "granule": row.granule, "bytes": 0, "status": f"failed: {error}"})
            print(status[-1]["month"], status[-1]["status"], flush=True)
    xr.concat(parts, dim="month").to_netcdf(OUT)
    pd.DataFrame(status).to_csv(MANIFEST, index=False)


if __name__ == "__main__":
    main()
