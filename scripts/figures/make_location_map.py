"""Study-area map: radiosonde, AERONET and OpenAQ sites, the Dushanbe receptor and dust-source boxes.

Coordinates: IGRA stations from the NOAA IGRA2 station list of 2026-09-22 (which corrects
ALMATY AS to 43.3636 N); AERONET sites from the Level 2.0 file headers; OpenAQ sensors from
the OpenAQ v3 API (Data/openaq/openaq_sensor_locations.csv). Shading is MERRA-2 model surface
height (PHIS / g); borders and lakes are Natural Earth 1:50m (public domain).
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import netCDF4
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
CHART_DIR = BASE_DIR / "outputs" / "charts"
OUT = CHART_DIR / "study_location_map.png"
STATION_LIST = BASE_DIR / "Data" / "igra" / "metadata" / "igra2-station-list_2026-09-22.txt"
CONSTANTS = BASE_DIR / "Data" / "merra2" / "constants" / "MERRA2_101.const_2d_asm_Nx.00000000.nc4"
AERONET = BASE_DIR / "outputs" / "tables" / "ingest" / "aeronet_site_coverage.csv"
OPENAQ = BASE_DIR / "Data" / "openaq" / "openaq_sensor_locations.csv"
NATURAL_EARTH = BASE_DIR / "Data" / "naturalearth"

EXTENT = (44.0, 96.0, 24.0, 54.0)  # lon_min, lon_max, lat_min, lat_max
DOMAIN = (55.0, 90.0, 35.0, 50.0)
RECEPTOR = (68.86, 38.56)
IGRA_USED = {"CHM00051463": "Urumqi", "KZM00035394": "Karaganda", "KZM00035671": "Zhezkazgan",
             "KZM00036872": "Almaty AS", "KZM00038064": "Kyzylorda", "KZM00038341": "Taraz"}
IGRA_EXCLUDED = {"CHM00051709": "Kashi", "CHM00051828": "Hotan", "IRM00040745": "Mashhad"}
# Same boxes and priority order as hysplit_ensemble_source_attribution.source_region.
SOURCE_BOXES = [  # lon0, lon1, lat0, lat1, name, colour, label position
    (58, 70, 42, 48, "Aral–Caspian", "#E15759", (58.3, 47.2)),
    (55, 68, 35, 42, "Karakum–Kyzylkum", "#F28E2B", (55.3, 41.2)),
    (60, 75, 25, 35, "Iran–Afghanistan", "#B07AA1", (60.3, 25.4)),
    (75, 90, 35, 45, "Tarim/Taklamakan", "#EDC948", (75.3, 35.3)),
]
LABEL_OFFSETS = {"Urumqi": (0.6, 0.4), "Karaganda": (0.6, 0.3), "Zhezkazgan": (0.6, 0.3), "Almaty AS": (0.6, 0.6),
                 "Kyzylorda": (-1.0, 0.6), "Taraz": (-2.9, 0.5), "Kashi": (0.6, 0.3), "Hotan": (0.6, -0.9),
                 "Mashhad": (0.6, 0.25), "Dushanbe": (-4.9, -1.3), "Issyk-Kul": (0.7, -1.0),
                 "Tashkent": (-4.3, -1.0), "Almaty": (0.8, -0.2), "Bishkek": (-1.4, 0.6)}


def station_coordinates(ids: list[str]) -> pd.DataFrame:
    rows = {}
    for line in STATION_LIST.read_text().splitlines():
        if line[0:11] in ids:
            rows[line[0:11]] = (float(line[21:30]), float(line[12:20]))
    missing = set(ids) - set(rows)
    if missing:
        raise ValueError(f"Stations missing from the IGRA list: {sorted(missing)}")
    return pd.DataFrame([(i, *rows[i]) for i in ids], columns=["id", "lon", "lat"])


def terrain():
    with netCDF4.Dataset(CONSTANTS) as ds:
        lat = np.asarray(ds["lat"][:], dtype=float)
        lon = np.asarray(ds["lon"][:], dtype=float)
        height = np.asarray(ds["PHIS"][:], dtype=float).squeeze() / 9.80665 / 1000.0
    iy = (lat >= EXTENT[2] - 1) & (lat <= EXTENT[3] + 1)
    ix = (lon >= EXTENT[0] - 1) & (lon <= EXTENT[1] + 1)
    return lon[ix], lat[iy], height[np.ix_(iy, ix)]


def label(ax, x, y, text, **kwargs):
    dx, dy = LABEL_OFFSETS.get(text, (0.5, 0.3))
    ax.text(x + dx, y + dy, text, fontsize=6.5, zorder=8,
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.75}, **kwargs)


def main() -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
                         "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300, constrained_layout=True)
    lon, lat, height = terrain()
    mesh = ax.pcolormesh(lon, lat, np.clip(height, 0, None), cmap="Greys", vmin=0, vmax=6.5, shading="nearest", alpha=0.55, zorder=0)
    countries = gpd.read_file(NATURAL_EARTH / "ne_50m_admin_0_countries.zip")
    lakes = gpd.read_file(NATURAL_EARTH / "ne_50m_lakes.zip")
    lakes.plot(ax=ax, color="#A6CEE3", edgecolor="#6BAED6", linewidth=0.3, zorder=1)
    countries.boundary.plot(ax=ax, color="#555555", linewidth=0.35, zorder=2)

    for lon0, lon1, lat0, lat1, name, color, (tx, ty) in SOURCE_BOXES:
        ax.add_patch(Rectangle((lon0, lat0), lon1 - lon0, lat1 - lat0, facecolor=color, alpha=0.18, edgecolor=color, linewidth=1.0, zorder=3))
        ax.text(tx, ty, name, fontsize=6.5, color="black", zorder=4, style="italic")
    ax.add_patch(Rectangle((DOMAIN[0], DOMAIN[2]), DOMAIN[1] - DOMAIN[0], DOMAIN[3] - DOMAIN[2], fill=False,
                           edgecolor="black", linestyle="--", linewidth=1.0, zorder=4))

    used = station_coordinates(list(IGRA_USED))
    excluded = station_coordinates(list(IGRA_EXCLUDED))
    ax.scatter(used.lon, used.lat, marker="^", s=38, color="black", edgecolor="white", linewidth=0.5, zorder=7.5)
    ax.scatter(excluded.lon, excluded.lat, marker="^", s=38, facecolor="white", edgecolor="black", zorder=7.5)
    for frame, names, color in [(used, IGRA_USED, "black"), (excluded, IGRA_EXCLUDED, "#555555")]:
        for row in frame.itertuples():
            label(ax, row.lon, row.lat, names[row.id], color=color)

    aeronet = pd.read_csv(AERONET)
    aeronet = aeronet[aeronet["site"].isin(["Dushanbe", "Issyk-Kul"])]
    ax.scatter(aeronet.longitude, aeronet.latitude, marker="o", s=34, color="#D62728", edgecolor="white", linewidth=0.5, zorder=7)
    for row in aeronet.itertuples():
        label(ax, row.longitude, row.latitude, row.site, color="#D62728")

    cities = pd.read_csv(OPENAQ).groupby("city")[["latitude", "longitude"]].mean().reset_index()
    ax.scatter(cities.longitude, cities.latitude, marker="s", s=22, color="#1F77B4", edgecolor="white", linewidth=0.5, zorder=7)
    for row in cities.itertuples():
        if row.city != "Dushanbe":
            label(ax, row.longitude, row.latitude, row.city, color="#1F77B4")
    ax.scatter(*RECEPTOR, marker="*", s=120, color="#FFD700", edgecolor="black", linewidth=0.6, zorder=9)

    ax.set_xlim(EXTENT[0], EXTENT[1])
    ax.set_ylim(EXTENT[2], EXTENT[3])
    ax.set_aspect(1.0 / np.cos(np.deg2rad(39.0)))
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    handles = [Line2D([], [], marker="^", color="black", linestyle="none", label="IGRA station used (6)"),
               Line2D([], [], marker="^", markerfacecolor="white", markeredgecolor="black", linestyle="none", label="IGRA station excluded (3)"),
               Line2D([], [], marker="o", color="#D62728", linestyle="none", label="AERONET site"),
               Line2D([], [], marker="s", color="#1F77B4", linestyle="none", label="OpenAQ city"),
               Line2D([], [], marker="*", color="#FFD700", markeredgecolor="black", markersize=9, linestyle="none", label="Dushanbe receptor"),
               Line2D([], [], color="black", linestyle="--", label="Study domain"),
               Patch(facecolor="#BBBBBB", alpha=0.5, label="Dust-source box")]
    ax.legend(handles=handles, loc="lower right", fontsize=6.5, frameon=True, framealpha=0.9)
    fig.colorbar(mesh, ax=ax, shrink=0.75, pad=0.01, label="Model surface height (km)")
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    assert OUT.exists() and OUT.stat().st_size > 0
    print(f"wrote {OUT.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
