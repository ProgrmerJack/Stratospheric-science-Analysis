from __future__ import annotations

from pathlib import Path
import zipfile

import cdsapi

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data"
REANALYSIS_DIR = DATA_DIR / "era5"
REANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

YEARS = [str(year) for year in range(2010, 2026)]
MONTHS = [f"{month:02d}" for month in range(1, 13)]
CENTRAL_ASIA_AREA = [50, 55, 35, 90]  # north, west, south, east
TRAJECTORY_AREA = [55, 25, 20, 100]


def retrieve_if_missing(dataset: str, request: dict, target: Path) -> None:
    if target.exists() and target.stat().st_size > 0:
        print(f"exists {target}")
        extract_zip_if_needed(target)
        return
    print(f"downloading {target}")
    cdsapi.Client(quiet=False).retrieve(dataset, request, str(target))
    print(f"ready {target} {target.stat().st_size}")
    extract_zip_if_needed(target)


def extract_zip_if_needed(target: Path) -> None:
    with target.open("rb") as handle:
        signature = handle.read(2)
    if signature != b"PK":
        return
    outdir = target.with_suffix("")
    outdir.mkdir(exist_ok=True)
    with zipfile.ZipFile(target) as archive:
        archive.extractall(outdir)
        print(f"extracted {target} to {outdir}")


def download_era5_monthly_pressure() -> None:
    retrieve_if_missing(
        "reanalysis-era5-pressure-levels-monthly-means",
        {
            "product_type": "monthly_averaged_reanalysis",
            "variable": [
                "temperature",
                "u_component_of_wind",
                "v_component_of_wind",
                "geopotential",
            ],
            "pressure_level": ["925", "850", "700", "500", "300", "100"],
            "year": YEARS,
            "month": MONTHS,
            "time": "00:00",
            "area": CENTRAL_ASIA_AREA,
            "format": "netcdf",
        },
        REANALYSIS_DIR / "era5_central_asia_monthly_pressure_2010_2025.nc",
    )


def download_era5_monthly_single() -> None:
    retrieve_if_missing(
        "reanalysis-era5-single-levels-monthly-means",
        {
            "product_type": "monthly_averaged_reanalysis",
            "variable": [
                "boundary_layer_height",
                "surface_pressure",
                "10m_u_component_of_wind",
                "10m_v_component_of_wind",
                "total_precipitation",
            ],
            "year": YEARS,
            "month": MONTHS,
            "time": "00:00",
            "area": CENTRAL_ASIA_AREA,
            "format": "netcdf",
        },
        REANALYSIS_DIR / "era5_central_asia_monthly_single_2010_2025.nc",
    )


def download_era5_event_winds() -> None:
    retrieve_if_missing(
        "reanalysis-era5-pressure-levels",
        {
            "product_type": "reanalysis",
            "variable": ["u_component_of_wind", "v_component_of_wind", "geopotential"],
            "pressure_level": ["850", "700", "500"],
            "year": "2019",
            "month": "11",
            "day": [f"{day:02d}" for day in range(1, 31)],
            "time": ["00:00", "06:00", "12:00", "18:00"],
            "area": TRAJECTORY_AREA,
            "format": "netcdf",
        },
        REANALYSIS_DIR / "era5_event_winds_2019_11.nc",
    )


def main() -> None:
    download_era5_monthly_pressure()
    download_era5_monthly_single()
    download_era5_event_winds()


if __name__ == "__main__":
    main()

