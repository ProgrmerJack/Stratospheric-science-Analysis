from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

BASE_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
for _table_group in ("ingest", "validation", "regimes", "impacts", "trajectories"):
    (TABLE_DIR / _table_group).mkdir(parents=True, exist_ok=True)
CHART_DIR = OUTPUT_DIR / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)
EVENT_WINDS = BASE_DIR / "Data" / "era5" / "era5_event_winds_2019_11.nc"
DUSHANBE = {"lat": 38.56, "lon": 68.86}
STATION_INVENTORY = TABLE_DIR / "ingest" / "igra_station_inventory.csv"
START_TIME = np.datetime64("2019-11-15T12:00:00")
DT_SECONDS = 6 * 3600
STEPS = 20


def source_region(lat: float, lon: float) -> str:
    if 58 <= lon <= 70 and 42 <= lat <= 48:
        return "Aral-Caspian dust corridor"
    if 55 <= lon <= 68 and 35 <= lat < 42:
        return "Karakum-Kyzylkum lowlands"
    if 60 <= lon <= 75 and 25 <= lat < 35:
        return "Iran-Afghanistan plateau"
    if 75 <= lon <= 90 and 35 <= lat <= 45:
        return "Tarim/Taklamakan sector"
    if lon < 55:
        return "westerly/Caspian inflow"
    return "Central Asian free troposphere"


def step_back(lat: float, lon: float, u: float, v: float) -> tuple[float, float]:
    lat_new = lat - (v * DT_SECONDS) / 111_320.0
    lon_new = lon - (u * DT_SECONDS) / (111_320.0 * np.cos(np.deg2rad(lat)))
    return lat_new, lon_new


def trajectory_for_level(ds: xr.Dataset, level: int) -> list[dict]:
    lat = DUSHANBE["lat"]
    lon = DUSHANBE["lon"]
    time = START_TIME
    rows = []
    for step in range(STEPS + 1):
        sample = ds.sel(valid_time=time, pressure_level=level, latitude=lat, longitude=lon, method="nearest")
        u = float(sample["u"].values)
        v = float(sample["v"].values)
        z = float(sample["z"].values) / 9.80665
        rows.append(
            {
                "step": step,
                "time": pd.Timestamp(time).isoformat(),
                "pressure_hPa": level,
                "lat": lat,
                "lon": lon,
                "u_ms": u,
                "v_ms": v,
                "geopotential_height_m": z,
                "source_region": source_region(lat, lon),
            }
        )
        lat, lon = step_back(lat, lon, u, v)
        time = time - np.timedelta64(DT_SECONDS, "s")
    return rows


def plot_trajectories(df: pd.DataFrame) -> None:
    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=180, subplot_kw={"projection": proj})
    ax.set_extent([45, 92, 24, 52], crs=proj)
    ax.add_feature(cfeature.LAND, facecolor="#f4efe4", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#d8eef7", zorder=0)
    ax.add_feature(cfeature.BORDERS, linewidth=0.55, edgecolor="#555555")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.45, edgecolor="#555555")
    ax.add_feature(cfeature.LAKES, facecolor="#d8eef7", edgecolor="#7aa6b8", linewidth=0.4)
    ax.text(79.5, 39.2, "Taklamakan", fontsize=7, color="#8c6d31", transform=proj)
    ax.text(62.0, 41.6, "Kyzylkum", fontsize=7, color="#8c6d31", transform=proj)
    ax.text(58.0, 38.0, "Karakum", fontsize=7, color="#8c6d31", transform=proj)
    ax.text(71.0, 42.6, "Tien Shan", fontsize=7, color="#5f5f5f", transform=proj)
    ax.text(70.0, 37.1, "Pamir", fontsize=7, color="#5f5f5f", transform=proj)
    if STATION_INVENTORY.exists():
        stations = pd.read_csv(STATION_INVENTORY)
        used = stations[stations["used_in_stability_analysis"].astype(str).str.lower().eq("true")]
        ax.scatter(
            used["lon"],
            used["lat"],
            marker="^",
            s=26,
            color="#2f5d8c",
            edgecolor="white",
            linewidth=0.3,
            transform=proj,
            label="IGRA stations",
        )
    for level, group in df.groupby("pressure_hPa"):
        ax.plot(group["lon"], group["lat"], marker="o", linewidth=1.8, markersize=3, transform=proj, label=f"{level} hPa")
        ax.text(group.iloc[-1]["lon"], group.iloc[-1]["lat"], f"{level}", fontsize=8, transform=proj)
    ax.scatter([DUSHANBE["lon"]], [DUSHANBE["lat"]], s=50, color="black", marker="*", transform=proj, label="Dushanbe")
    gl = ax.gridlines(draw_labels=True, linewidth=0.25, color="gray", alpha=0.5, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Central Asia domain and suggestive ERA5 back trajectories")
    ax.legend(frameon=True, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "era5_back_trajectories_2019_11.png")
    plt.close(fig)


def main() -> None:
    with xr.open_dataset(EVENT_WINDS) as ds:
        rows = []
        for level in [850, 700, 500]:
            rows.extend(trajectory_for_level(ds, level))
    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "trajectories" / "trajectory_2019_11.csv", index=False)
    summary = (
        df[df["step"] == STEPS][["pressure_hPa", "lat", "lon", "source_region"]]
        .rename(columns={"lat": "five_day_back_lat", "lon": "five_day_back_lon"})
        .sort_values("pressure_hPa", ascending=False)
    )
    summary.to_csv(TABLE_DIR / "trajectories" / "trajectory_2019_11_summary.csv", index=False)
    plot_trajectories(df)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

