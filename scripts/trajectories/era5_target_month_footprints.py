from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data"
OUTPUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
OUT_DIR = TABLE_DIR / "trajectories"
CHART_DIR = OUTPUT_DIR / "charts"

ERA5_PRESSURE = DATA_DIR / "era5" / "era5_central_asia_monthly_pressure_2010_2025.nc"
TARGET_MONTHS = OUT_DIR / "source_attribution_target_months.csv"
FOOTPRINT_TABLE = OUT_DIR / "era5_target_month_footprints.csv"
SOURCE_SUMMARY = OUT_DIR / "era5_target_month_source_summary.csv"
FOOTPRINT_FIGURE = CHART_DIR / "era5_target_month_source_footprints.png"
FOOTPRINT_FIGURE_PDF = CHART_DIR / "era5_target_month_source_footprints.pdf"

DUSHANBE = {"lat": 38.56, "lon": 68.86}
PRESSURE_LEVELS = (850, 700, 500)
DT_SECONDS = 6 * 3600
STEPS = 20

CATEGORY_ORDER = (
    "coarse_dust_transport",
    "mixed_stagnation_dust",
    "fine_mode_stagnation",
)
CATEGORY_LABELS = {
    "coarse_dust_transport": "Coarse dust",
    "mixed_stagnation_dust": "Mixed",
    "fine_mode_stagnation": "Fine stagnation",
}
REGION_ORDER = (
    "Aral-Caspian dust corridor",
    "Karakum-Kyzylkum lowlands",
    "Iran-Afghanistan plateau",
    "Tarim/Taklamakan sector",
    "westerly/Caspian inflow",
    "Central Asian free troposphere",
)
REGION_COLORS = {
    "Aral-Caspian dust corridor": "#E69F00",
    "Karakum-Kyzylkum lowlands": "#D55E00",
    "Iran-Afghanistan plateau": "#CC79A7",
    "Tarim/Taklamakan sector": "#0072B2",
    "westerly/Caspian inflow": "#56B4E9",
    "Central Asian free troposphere": "#999999",
}
CATEGORY_COLORS = {
    "coarse_dust_transport": "#D55E00",
    "mixed_stagnation_dust": "#009E73",
    "fine_mode_stagnation": "#0072B2",
}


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
    cos_lat = max(float(np.cos(np.deg2rad(lat))), 0.1)
    lat_new = lat - (v * DT_SECONDS) / 111_320.0
    lon_new = lon - (u * DT_SECONDS) / (111_320.0 * cos_lat)
    return lat_new, lon_new


def month_start(month: str) -> np.datetime64:
    return np.datetime64(f"{month}-01")


def sample_wind(
    ds: xr.Dataset, month: str, pressure_hpa: int, lat: float, lon: float
) -> tuple[float, float, float, float, float, bool]:
    lat_min = float(ds.latitude.min())
    lat_max = float(ds.latitude.max())
    lon_min = float(ds.longitude.min())
    lon_max = float(ds.longitude.max())
    sample_lat = float(np.clip(lat, lat_min, lat_max))
    sample_lon = float(np.clip(lon, lon_min, lon_max))
    clipped = not (np.isclose(sample_lat, lat) and np.isclose(sample_lon, lon))
    sample = ds.sel(
        valid_time=month_start(month),
        pressure_level=float(pressure_hpa),
        latitude=sample_lat,
        longitude=sample_lon,
        method="nearest",
    )
    return (
        float(sample["u"].values),
        float(sample["v"].values),
        float(sample["z"].values) / 9.80665,
        sample_lat,
        sample_lon,
        clipped,
    )


def target_rows() -> pd.DataFrame:
    targets = pd.read_csv(TARGET_MONTHS)
    missing = set(CATEGORY_ORDER).difference(targets["target_category"].dropna().unique())
    if missing:
        raise ValueError(f"Missing target categories: {sorted(missing)}")
    return targets.sort_values(["target_category", "rank_within_category", "month"]).reset_index(drop=True)


def trajectory_for_target(ds: xr.Dataset, target: pd.Series, pressure_hpa: int) -> list[dict]:
    lat = DUSHANBE["lat"]
    lon = DUSHANBE["lon"]
    rows: list[dict] = []
    for step in range(STEPS + 1):
        u, v, z, sample_lat, sample_lon, clipped = sample_wind(ds, target["month"], pressure_hpa, lat, lon)
        rows.append(
            {
                "month": target["month"],
                "season": target["season"],
                "regime": target["regime"],
                "target_category": target["target_category"],
                "rank_within_category": int(target["rank_within_category"]),
                "priority_score": float(target["priority_score"]),
                "pressure_hPa": pressure_hpa,
                "step": step,
                "age_hour": step * DT_SECONDS / 3600,
                "lat": lat,
                "lon": lon,
                "u_ms": u,
                "v_ms": v,
                "geopotential_height_m": z,
                "source_region": source_region(lat, lon),
                "sample_lat": sample_lat,
                "sample_lon": sample_lon,
                "sample_clipped_to_era5_domain": clipped,
            }
        )
        lat, lon = step_back(lat, lon, u, v)
    return rows


def make_footprints(targets: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    with xr.open_dataset(ERA5_PRESSURE) as ds:
        for _, target in targets.iterrows():
            for pressure_hpa in PRESSURE_LEVELS:
                rows.extend(trajectory_for_target(ds, target, pressure_hpa))
    footprints = pd.DataFrame(rows)
    category_sort = {category: i for i, category in enumerate(CATEGORY_ORDER)}
    footprints["category_sort"] = footprints["target_category"].map(category_sort)
    return footprints.sort_values(["category_sort", "rank_within_category", "pressure_hPa", "step"]).drop(
        columns="category_sort"
    )


def summarize_sources(footprints: pd.DataFrame) -> pd.DataFrame:
    summary = (
        footprints.groupby(["target_category", "pressure_hPa", "source_region"], as_index=False)
        .agg(
            point_count=("source_region", "size"),
            target_month_count=("month", "nunique"),
            mean_priority_score=("priority_score", "mean"),
            clipped_point_count=("sample_clipped_to_era5_domain", "sum"),
        )
        .sort_values(["target_category", "pressure_hPa", "source_region"])
    )
    totals = summary.groupby(["target_category", "pressure_hPa"])["point_count"].transform("sum")
    summary["residence_fraction"] = summary["point_count"] / totals
    order = {region: i for i, region in enumerate(REGION_ORDER)}
    summary["source_region_order"] = summary["source_region"].map(order).fillna(99).astype(int)
    return summary.sort_values(["target_category", "pressure_hPa", "source_region_order"]).drop(
        columns="source_region_order"
    )


def source_region_boxes() -> Iterable[tuple[str, float, float, float, float]]:
    yield "Aral-Caspian", 58, 42, 12, 6
    yield "Karakum-Kyzylkum", 55, 35, 13, 7
    yield "Iran-Afghanistan", 60, 25, 15, 10
    yield "Tarim/Taklamakan", 75, 35, 15, 10


def draw_map_panel(ax: plt.Axes, top_footprints: pd.DataFrame) -> None:
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        proj = ccrs.PlateCarree()
        ax.set_extent([45, 92, 24, 52], crs=proj)
        ax.add_feature(cfeature.LAND, facecolor="#f7f4ef", zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor="#d7edf5", zorder=0)
        ax.add_feature(cfeature.BORDERS, linewidth=0.45, edgecolor="#555555")
        ax.add_feature(cfeature.COASTLINE, linewidth=0.35, edgecolor="#555555")
        ax.add_feature(cfeature.LAKES, facecolor="#d7edf5", edgecolor="#88aebf", linewidth=0.35)
        transform = proj
        gridlines = ax.gridlines(draw_labels=True, linewidth=0.25, color="#999999", alpha=0.45, linestyle="--")
        gridlines.top_labels = False
        gridlines.right_labels = False
    except Exception:
        transform = ax.transData
        ax.set_xlim(45, 92)
        ax.set_ylim(24, 52)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.grid(True, linewidth=0.25, color="#cccccc", alpha=0.6)

    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D

    for label, lon, lat, width, height in source_region_boxes():
        ax.add_patch(
            Rectangle(
                (lon, lat),
                width,
                height,
                fill=False,
                linestyle=":",
                linewidth=0.8,
                edgecolor="#666666",
                transform=transform,
            )
        )
        ax.text(lon + 0.3, lat + height - 0.8, label, fontsize=6.5, color="#555555", transform=transform)

    linestyle_by_level = {850: "-", 700: "--", 500: ":"}
    for (category, pressure), group in top_footprints.groupby(["target_category", "pressure_hPa"], sort=False):
        group = group.sort_values("step")
        ax.plot(
            group["lon"],
            group["lat"],
            color=CATEGORY_COLORS[category],
            linestyle=linestyle_by_level[int(pressure)],
            linewidth=1.3,
            alpha=0.95,
            transform=transform,
        )
    ax.scatter(
        [DUSHANBE["lon"]],
        [DUSHANBE["lat"]],
        marker="*",
        s=55,
        color="black",
        edgecolor="white",
        linewidth=0.4,
        transform=transform,
        zorder=5,
    )
    ax.text(DUSHANBE["lon"] + 0.5, DUSHANBE["lat"] + 0.3, "Dushanbe", fontsize=7, transform=transform)
    ax.set_title("Top-ranked monthly-mean back trajectories", fontsize=9)
    category_handles = [
        Line2D([0], [0], color=CATEGORY_COLORS[category], lw=1.4, label=CATEGORY_LABELS[category])
        for category in CATEGORY_ORDER
    ]
    level_handles = [
        Line2D([0], [0], color="#333333", lw=1.2, linestyle=linestyle_by_level[level], label=f"{level} hPa")
        for level in PRESSURE_LEVELS
    ]
    first_legend = ax.legend(
        handles=category_handles,
        frameon=True,
        fontsize=6,
        title="Top target",
        title_fontsize=6,
        loc="lower left",
        handlelength=1.7,
    )
    ax.add_artist(first_legend)
    ax.legend(
        handles=level_handles,
        frameon=True,
        fontsize=6,
        title="Level",
        title_fontsize=6,
        loc="lower right",
        handlelength=1.7,
    )


def draw_residence_panel(ax: plt.Axes, footprints: pd.DataFrame) -> None:
    residence = (
        footprints.groupby(["target_category", "source_region"], as_index=False)
        .size()
        .rename(columns={"size": "point_count"})
    )
    residence["residence_fraction"] = residence["point_count"] / residence.groupby("target_category")[
        "point_count"
    ].transform("sum")
    pivot = (
        residence.pivot(index="target_category", columns="source_region", values="residence_fraction")
        .reindex(index=CATEGORY_ORDER, columns=REGION_ORDER)
        .fillna(0.0)
    )
    y = np.arange(len(pivot.index))
    left = np.zeros(len(pivot.index))
    for region in REGION_ORDER:
        values = pivot[region].to_numpy()
        ax.barh(
            y,
            values,
            left=left,
            height=0.62,
            color=REGION_COLORS[region],
            edgecolor="white",
            linewidth=0.4,
            label=region,
        )
        left += values
    ax.set_yticks(y)
    ax.set_yticklabels([CATEGORY_LABELS[category] for category in pivot.index])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Residence fraction")
    ax.set_title("All targets and pressure levels", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, -0.45), ncol=2)


def plot_footprints(footprints: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    top = footprints[footprints["rank_within_category"].eq(1)].copy()
    try:
        import cartopy.crs as ccrs

        fig = plt.figure(figsize=(7.2, 3.6), dpi=300)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.35)
        ax_map = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
        ax_bar = fig.add_subplot(gs[0, 1])
    except Exception:
        fig, (ax_map, ax_bar) = plt.subplots(1, 2, figsize=(7.2, 3.6), dpi=300, gridspec_kw={"wspace": 0.35})
    draw_map_panel(ax_map, top)
    draw_residence_panel(ax_bar, footprints)
    ax_map.text(-0.08, 1.03, "a", transform=ax_map.transAxes, fontsize=10, fontweight="bold")
    ax_bar.text(-0.16, 1.03, "b", transform=ax_bar.transAxes, fontsize=10, fontweight="bold")
    fig.suptitle("ERA5 monthly-mean proxy source footprints for ranked aerosol-regime targets", fontsize=9, y=0.98)
    fig.savefig(FOOTPRINT_FIGURE, bbox_inches="tight")
    fig.savefig(FOOTPRINT_FIGURE_PDF, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    targets = target_rows()
    footprints = make_footprints(targets)
    summary = summarize_sources(footprints)
    footprints.to_csv(FOOTPRINT_TABLE, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)
    plot_footprints(footprints)

    assert footprints["target_category"].nunique() == 3
    assert set(PRESSURE_LEVELS).issubset(set(footprints["pressure_hPa"]))
    assert FOOTPRINT_TABLE.exists() and FOOTPRINT_TABLE.stat().st_size > 0
    assert SOURCE_SUMMARY.exists() and SOURCE_SUMMARY.stat().st_size > 0
    assert FOOTPRINT_FIGURE.exists() and FOOTPRINT_FIGURE.stat().st_size > 0

    top_regions = (
        summary.sort_values("residence_fraction", ascending=False)
        .groupby(["target_category", "pressure_hPa"], as_index=False)
        .first()[["target_category", "pressure_hPa", "source_region", "residence_fraction"]]
        .sort_values(["target_category", "pressure_hPa"])
    )
    print(top_regions.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
