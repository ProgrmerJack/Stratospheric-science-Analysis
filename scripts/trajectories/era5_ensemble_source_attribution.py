from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR / "scripts" / "trajectories"))

from era5_target_month_footprints import (  # noqa: E402
    CATEGORY_COLORS,
    CATEGORY_LABELS,
    CATEGORY_ORDER,
    DUSHANBE,
    ERA5_PRESSURE,
    REGION_COLORS,
    REGION_ORDER,
    source_region,
    step_back,
    target_rows,
)

TABLE_DIR = BASE_DIR / "outputs" / "tables"
OUT_DIR = TABLE_DIR / "trajectories"
CHART_DIR = BASE_DIR / "outputs" / "charts"

POINTS_OUT = OUT_DIR / "era5_ensemble_source_points.csv"
SUMMARY_OUT = OUT_DIR / "era5_ensemble_source_summary.csv"
DOMINANT_OUT = OUT_DIR / "era5_ensemble_member_dominant_source.csv"
FIGURE_OUT = CHART_DIR / "era5_ensemble_source_attribution.png"
FIGURE_PDF_OUT = CHART_DIR / "era5_ensemble_source_attribution.pdf"

PRESSURE_LEVELS = (925, 850, 700, 500)
START_OFFSETS_DEG = (-0.5, 0.0, 0.5)
DURATION_DAYS = (3, 5, 7)
DT_HOURS = 6


class Era5ArraySampler:
    def __init__(self, ds: xr.Dataset) -> None:
        self.lats = ds.latitude.values.astype(float)
        self.lons = ds.longitude.values.astype(float)
        self.lat_min = float(np.min(self.lats))
        self.lat_max = float(np.max(self.lats))
        self.lon_min = float(np.min(self.lons))
        self.lon_max = float(np.max(self.lons))
        self.time_index = {
            str(pd.Timestamp(value).to_period("M")): i for i, value in enumerate(ds.valid_time.values)
        }
        self.level_index = {int(level): i for i, level in enumerate(ds.pressure_level.values)}
        self.u = ds["u"].values
        self.v = ds["v"].values
        self.z = ds["z"].values / 9.80665

    def sample(
        self, month: str, pressure_hpa: int, lat: float, lon: float
    ) -> tuple[float, float, float, float, float, bool]:
        sample_lat = float(np.clip(lat, self.lat_min, self.lat_max))
        sample_lon = float(np.clip(lon, self.lon_min, self.lon_max))
        clipped = not (np.isclose(sample_lat, lat) and np.isclose(sample_lon, lon))
        time_idx = self.time_index[month]
        level_idx = self.level_index[int(pressure_hpa)]
        lat_idx = int(np.abs(self.lats - sample_lat).argmin())
        lon_idx = int(np.abs(self.lons - sample_lon).argmin())
        return (
            float(self.u[time_idx, level_idx, lat_idx, lon_idx]),
            float(self.v[time_idx, level_idx, lat_idx, lon_idx]),
            float(self.z[time_idx, level_idx, lat_idx, lon_idx]),
            float(self.lats[lat_idx]),
            float(self.lons[lon_idx]),
            clipped,
        )


def ensemble_member_id(
    pressure_hpa: int, lat_offset: float, lon_offset: float, duration_days: int
) -> str:
    return f"p{pressure_hpa}_d{duration_days}_lat{lat_offset:+.1f}_lon{lon_offset:+.1f}"


def trajectory_member(
    sampler: Era5ArraySampler,
    target: pd.Series,
    pressure_hpa: int,
    lat_offset: float,
    lon_offset: float,
    duration_days: int,
) -> list[dict]:
    lat = DUSHANBE["lat"] + lat_offset
    lon = DUSHANBE["lon"] + lon_offset
    rows: list[dict] = []
    steps = int(duration_days * 24 / DT_HOURS)
    member_id = ensemble_member_id(pressure_hpa, lat_offset, lon_offset, duration_days)
    for step in range(steps + 1):
        u, v, z, sample_lat, sample_lon, clipped = sampler.sample(target["month"], pressure_hpa, lat, lon)
        rows.append(
            {
                "month": target["month"],
                "season": target["season"],
                "regime": target["regime"],
                "target_category": target["target_category"],
                "rank_within_category": int(target["rank_within_category"]),
                "priority_score": float(target["priority_score"]),
                "pressure_hPa": pressure_hpa,
                "duration_days": duration_days,
                "start_lat_offset_deg": lat_offset,
                "start_lon_offset_deg": lon_offset,
                "ensemble_member_id": member_id,
                "step": step,
                "age_hour": step * DT_HOURS,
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


def make_ensemble_points(targets: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    with xr.open_dataset(ERA5_PRESSURE) as ds:
        available_levels = set(int(level) for level in ds.pressure_level.values)
        missing = set(PRESSURE_LEVELS).difference(available_levels)
        if missing:
            raise ValueError(f"ERA5 pressure levels missing: {sorted(missing)}")
        sampler = Era5ArraySampler(ds)
        for _, target in targets.iterrows():
            for pressure_hpa in PRESSURE_LEVELS:
                for duration_days in DURATION_DAYS:
                    for lat_offset in START_OFFSETS_DEG:
                        for lon_offset in START_OFFSETS_DEG:
                            rows.extend(
                                trajectory_member(
                                    sampler,
                                    target,
                                    pressure_hpa,
                                    lat_offset,
                                    lon_offset,
                                    duration_days,
                                )
                            )
    out = pd.DataFrame(rows)
    category_sort = {category: i for i, category in enumerate(CATEGORY_ORDER)}
    return (
        out.assign(category_sort=out["target_category"].map(category_sort))
        .sort_values(
            [
                "category_sort",
                "rank_within_category",
                "pressure_hPa",
                "duration_days",
                "start_lat_offset_deg",
                "start_lon_offset_deg",
                "step",
            ]
        )
        .drop(columns="category_sort")
    )


def summarize_residence(points: pd.DataFrame) -> pd.DataFrame:
    summary = (
        points.groupby(["target_category", "pressure_hPa", "duration_days", "source_region"], as_index=False)
        .agg(
            point_count=("source_region", "size"),
            target_month_count=("month", "nunique"),
            ensemble_member_count=("ensemble_member_id", "nunique"),
            mean_priority_score=("priority_score", "mean"),
            clipped_point_count=("sample_clipped_to_era5_domain", "sum"),
        )
        .sort_values(["target_category", "pressure_hPa", "duration_days", "source_region"])
    )
    totals = summary.groupby(["target_category", "pressure_hPa", "duration_days"])["point_count"].transform("sum")
    summary["residence_fraction"] = summary["point_count"] / totals
    order = {region: i for i, region in enumerate(REGION_ORDER)}
    return (
        summary.assign(source_region_order=summary["source_region"].map(order).fillna(99).astype(int))
        .sort_values(["target_category", "pressure_hPa", "duration_days", "source_region_order"])
        .drop(columns="source_region_order")
    )


def summarize_dominant_members(points: pd.DataFrame) -> pd.DataFrame:
    member_regions = (
        points.groupby(
            [
                "month",
                "target_category",
                "pressure_hPa",
                "duration_days",
                "ensemble_member_id",
                "source_region",
            ],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "point_count"})
    )
    member_regions["member_point_total"] = member_regions.groupby(
        ["month", "target_category", "pressure_hPa", "duration_days", "ensemble_member_id"]
    )["point_count"].transform("sum")
    member_regions["member_residence_fraction"] = member_regions["point_count"] / member_regions["member_point_total"]
    dominant = (
        member_regions.sort_values(
            [
                "month",
                "target_category",
                "pressure_hPa",
                "duration_days",
                "ensemble_member_id",
                "member_residence_fraction",
            ],
            ascending=[True, True, True, True, True, False],
        )
        .groupby(["month", "target_category", "pressure_hPa", "duration_days", "ensemble_member_id"], as_index=False)
        .first()
    )
    summary = (
        dominant.groupby(["target_category", "pressure_hPa", "duration_days", "source_region"], as_index=False)
        .agg(
            dominant_member_count=("ensemble_member_id", "size"),
            target_month_count=("month", "nunique"),
            mean_member_residence_fraction=("member_residence_fraction", "mean"),
        )
    )
    totals = summary.groupby(["target_category", "pressure_hPa", "duration_days"])[
        "dominant_member_count"
    ].transform("sum")
    summary["dominant_member_fraction"] = summary["dominant_member_count"] / totals
    order = {region: i for i, region in enumerate(REGION_ORDER)}
    return (
        summary.assign(source_region_order=summary["source_region"].map(order).fillna(99).astype(int))
        .sort_values(["target_category", "pressure_hPa", "duration_days", "source_region_order"])
        .drop(columns="source_region_order")
    )


def aggregate_for_plot(summary: pd.DataFrame) -> pd.DataFrame:
    agg = summary.groupby(["target_category", "source_region"], as_index=False)["point_count"].sum()
    agg["residence_fraction"] = agg["point_count"] / agg.groupby("target_category")["point_count"].transform("sum")
    return agg


def plot_stacked_residence(ax: plt.Axes, plot_data: pd.DataFrame) -> None:
    pivot = (
        plot_data.pivot(index="target_category", columns="source_region", values="residence_fraction")
        .reindex(index=CATEGORY_ORDER, columns=REGION_ORDER)
        .fillna(0)
    )
    y = np.arange(len(pivot))
    left = np.zeros(len(pivot))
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
    ax.set_title("All ensemble members")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_height_sensitivity(ax: plt.Axes, summary: pd.DataFrame) -> None:
    coarse = summary[summary["target_category"].eq("coarse_dust_transport")]
    agg = coarse.groupby(["pressure_hPa", "source_region"], as_index=False)["point_count"].sum()
    agg["residence_fraction"] = agg["point_count"] / agg.groupby("pressure_hPa")["point_count"].transform("sum")
    pivot = (
        agg.pivot(index="pressure_hPa", columns="source_region", values="residence_fraction")
        .reindex(index=list(PRESSURE_LEVELS), columns=REGION_ORDER)
        .fillna(0)
    )
    x = np.arange(len(pivot))
    bottom = np.zeros(len(pivot))
    for region in REGION_ORDER:
        values = pivot[region].to_numpy()
        ax.bar(
            x,
            values,
            bottom=bottom,
            color=REGION_COLORS[region],
            edgecolor="white",
            linewidth=0.4,
            label=region,
        )
        bottom += values
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(level)}" for level in pivot.index])
    ax.set_xlabel("Pressure level (hPa)")
    ax.set_ylabel("Residence fraction")
    ax.set_ylim(0, 1)
    ax.set_title("Coarse-dust height sensitivity")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_figure(summary: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=300, constrained_layout=True)
    plot_stacked_residence(axes[0], aggregate_for_plot(summary))
    plot_height_sensitivity(axes[1], summary)
    axes[0].text(-0.16, 1.04, "a", transform=axes[0].transAxes, fontsize=10, fontweight="bold")
    axes[1].text(-0.14, 1.04, "b", transform=axes[1].transAxes, fontsize=10, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=6.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.savefig(FIGURE_OUT, bbox_inches="tight")
    fig.savefig(FIGURE_PDF_OUT, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    targets = target_rows()
    points = make_ensemble_points(targets)
    summary = summarize_residence(points)
    dominant = summarize_dominant_members(points)
    points.to_csv(POINTS_OUT, index=False)
    summary.to_csv(SUMMARY_OUT, index=False)
    dominant.to_csv(DOMINANT_OUT, index=False)
    save_figure(summary)

    assert points["target_category"].nunique() == 3
    assert set(PRESSURE_LEVELS).issubset(set(points["pressure_hPa"]))
    assert set(DURATION_DAYS).issubset(set(points["duration_days"]))
    assert points["ensemble_member_id"].nunique() == len(PRESSURE_LEVELS) * len(DURATION_DAYS) * len(
        START_OFFSETS_DEG
    ) ** 2
    assert summary["residence_fraction"].between(0, 1).all()
    assert DOMINANT_OUT.exists() and DOMINANT_OUT.stat().st_size > 0
    assert FIGURE_OUT.exists() and FIGURE_OUT.stat().st_size > 0

    top_regions = (
        aggregate_for_plot(summary)
        .sort_values("residence_fraction", ascending=False)
        .groupby("target_category", as_index=False)
        .first()[["target_category", "source_region", "residence_fraction"]]
        .sort_values("target_category")
    )
    print(top_regions.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
