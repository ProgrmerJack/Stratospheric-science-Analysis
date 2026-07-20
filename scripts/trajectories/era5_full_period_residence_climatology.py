from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR / "scripts" / "trajectories"))

from era5_ensemble_source_attribution import (  # noqa: E402
    DURATION_DAYS,
    PRESSURE_LEVELS,
    START_OFFSETS_DEG,
    Era5ArraySampler,
    trajectory_member,
)
from era5_target_month_footprints import (  # noqa: E402
    ERA5_PRESSURE,
    REGION_COLORS,
    REGION_ORDER,
)

TABLE_DIR = BASE_DIR / "outputs" / "tables"
REGIME_MONTHLY = TABLE_DIR / "regimes" / "aerosol_regime_monthly.csv"
OUT_DIR = TABLE_DIR / "trajectories"
CHART_DIR = BASE_DIR / "outputs" / "charts"

POINTS_OUT = OUT_DIR / "era5_full_period_residence_points.csv"
SUMMARY_OUT = OUT_DIR / "era5_full_period_residence_summary.csv"
DOMINANT_OUT = OUT_DIR / "era5_full_period_dominant_source_summary.csv"
FIGURE_OUT = CHART_DIR / "era5_full_period_residence_climatology.png"
FIGURE_PDF_OUT = CHART_DIR / "era5_full_period_residence_climatology.pdf"

REGIME_ORDER = [
    "Fine-mode stagnation",
    "Coarse dust transport",
    "Mixed stagnation-dust",
    "Transition",
    "Weak/background",
]
REGIME_CATEGORY = {
    "Fine-mode stagnation": "fine_mode_stagnation",
    "Coarse dust transport": "coarse_dust_transport",
    "Mixed stagnation-dust": "mixed_stagnation_dust",
    "Transition": "transition",
    "Weak/background": "weak_background",
}


def all_month_targets() -> pd.DataFrame:
    regimes = pd.read_csv(REGIME_MONTHLY)
    targets = regimes[["month", "season", "regime"]].dropna(subset=["month", "season", "regime"]).copy()
    targets["target_category"] = targets["regime"].map(REGIME_CATEGORY).fillna("unclassified")
    targets["priority_score"] = 0.0
    targets["rank_within_category"] = targets.groupby("target_category").cumcount() + 1
    return targets.sort_values(["month"]).reset_index(drop=True)


def make_points(targets: pd.DataFrame) -> pd.DataFrame:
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
    points = pd.DataFrame(rows)
    regime_order = {regime: i for i, regime in enumerate(REGIME_ORDER)}
    return (
        points.assign(_regime_order=points["regime"].map(regime_order).fillna(99))
        .sort_values(
            [
                "_regime_order",
                "month",
                "pressure_hPa",
                "duration_days",
                "start_lat_offset_deg",
                "start_lon_offset_deg",
                "step",
            ]
        )
        .drop(columns="_regime_order")
    )


def summarize_residence(points: pd.DataFrame) -> pd.DataFrame:
    summary = (
        points.groupby(["regime", "pressure_hPa", "duration_days", "source_region"], as_index=False)
        .agg(
            point_count=("source_region", "size"),
            month_count=("month", "nunique"),
            ensemble_member_count=("ensemble_member_id", "nunique"),
            clipped_point_count=("sample_clipped_to_era5_domain", "sum"),
        )
    )
    totals = summary.groupby(["regime", "pressure_hPa", "duration_days"])["point_count"].transform("sum")
    summary["residence_fraction"] = summary["point_count"] / totals
    regime_order = {regime: i for i, regime in enumerate(REGIME_ORDER)}
    region_order = {region: i for i, region in enumerate(REGION_ORDER)}
    return (
        summary.assign(
            _regime_order=summary["regime"].map(regime_order).fillna(99),
            _region_order=summary["source_region"].map(region_order).fillna(99),
        )
        .sort_values(["_regime_order", "pressure_hPa", "duration_days", "_region_order"])
        .drop(columns=["_regime_order", "_region_order"])
    )


def summarize_dominant_members(points: pd.DataFrame) -> pd.DataFrame:
    member_regions = (
        points.groupby(
            ["month", "regime", "pressure_hPa", "duration_days", "ensemble_member_id", "source_region"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "point_count"})
    )
    member_regions["member_point_total"] = member_regions.groupby(
        ["month", "regime", "pressure_hPa", "duration_days", "ensemble_member_id"]
    )["point_count"].transform("sum")
    member_regions["member_residence_fraction"] = member_regions["point_count"] / member_regions[
        "member_point_total"
    ]
    dominant = (
        member_regions.sort_values(
            [
                "month",
                "regime",
                "pressure_hPa",
                "duration_days",
                "ensemble_member_id",
                "member_residence_fraction",
            ],
            ascending=[True, True, True, True, True, False],
        )
        .groupby(["month", "regime", "pressure_hPa", "duration_days", "ensemble_member_id"], as_index=False)
        .first()
    )
    summary = (
        dominant.groupby(["regime", "pressure_hPa", "duration_days", "source_region"], as_index=False)
        .agg(
            dominant_member_count=("ensemble_member_id", "size"),
            month_count=("month", "nunique"),
            mean_member_residence_fraction=("member_residence_fraction", "mean"),
        )
    )
    totals = summary.groupby(["regime", "pressure_hPa", "duration_days"])["dominant_member_count"].transform(
        "sum"
    )
    summary["dominant_member_fraction"] = summary["dominant_member_count"] / totals
    regime_order = {regime: i for i, regime in enumerate(REGIME_ORDER)}
    region_order = {region: i for i, region in enumerate(REGION_ORDER)}
    return (
        summary.assign(
            _regime_order=summary["regime"].map(regime_order).fillna(99),
            _region_order=summary["source_region"].map(region_order).fillna(99),
        )
        .sort_values(["_regime_order", "pressure_hPa", "duration_days", "_region_order"])
        .drop(columns=["_regime_order", "_region_order"])
    )


def aggregate_for_plot(summary: pd.DataFrame) -> pd.DataFrame:
    agg = summary.groupby(["regime", "source_region"], as_index=False)["point_count"].sum()
    agg["residence_fraction"] = agg["point_count"] / agg.groupby("regime")["point_count"].transform("sum")
    return agg


def plot_summary(summary: pd.DataFrame) -> None:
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
    plot_data = aggregate_for_plot(summary)
    pivot = (
        plot_data.pivot(index="regime", columns="source_region", values="residence_fraction")
        .reindex(index=[regime for regime in REGIME_ORDER if regime in set(plot_data["regime"])], columns=REGION_ORDER)
        .fillna(0.0)
    )

    coarse = summary[summary["regime"].eq("Coarse dust transport")]
    height = coarse.groupby(["pressure_hPa", "source_region"], as_index=False)["point_count"].sum()
    height["residence_fraction"] = height["point_count"] / height.groupby("pressure_hPa")[
        "point_count"
    ].transform("sum")
    height_pivot = (
        height.pivot(index="pressure_hPa", columns="source_region", values="residence_fraction")
        .reindex(index=list(PRESSURE_LEVELS), columns=REGION_ORDER)
        .fillna(0.0)
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=300, constrained_layout=True)
    y = np.arange(len(pivot))
    left = np.zeros(len(pivot))
    for region in REGION_ORDER:
        values = pivot[region].to_numpy()
        axes[0].barh(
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
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(pivot.index)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1)
    axes[0].set_xlabel("Residence fraction")
    axes[0].set_title("All 2010-2025 months")

    x = np.arange(len(height_pivot))
    bottom = np.zeros(len(height_pivot))
    for region in REGION_ORDER:
        values = height_pivot[region].to_numpy()
        axes[1].bar(
            x,
            values,
            bottom=bottom,
            color=REGION_COLORS[region],
            edgecolor="white",
            linewidth=0.4,
            label=region,
        )
        bottom += values
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(int(level)) for level in height_pivot.index])
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("Pressure level (hPa)")
    axes[1].set_ylabel("Residence fraction")
    axes[1].set_title("Coarse-dust height sensitivity")
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].text(-0.16, 1.04, "a", transform=axes[0].transAxes, fontsize=10, fontweight="bold")
    axes[1].text(-0.16, 1.04, "b", transform=axes[1].transAxes, fontsize=10, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=6.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.savefig(FIGURE_OUT, bbox_inches="tight")
    fig.savefig(FIGURE_PDF_OUT, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    targets = all_month_targets()
    points = make_points(targets)
    summary = summarize_residence(points)
    dominant = summarize_dominant_members(points)
    points.to_csv(POINTS_OUT, index=False)
    summary.to_csv(SUMMARY_OUT, index=False)
    dominant.to_csv(DOMINANT_OUT, index=False)
    plot_summary(summary)

    assert targets["month"].nunique() >= 180
    assert points["month"].nunique() == targets["month"].nunique()
    assert set(PRESSURE_LEVELS).issubset(set(points["pressure_hPa"]))
    assert summary["residence_fraction"].between(0, 1).all()
    assert DOMINANT_OUT.exists() and DOMINANT_OUT.stat().st_size > 0
    assert FIGURE_OUT.exists() and FIGURE_OUT.stat().st_size > 0

    top_regions = (
        aggregate_for_plot(summary)
        .sort_values("residence_fraction", ascending=False)
        .groupby("regime", as_index=False)
        .first()[["regime", "source_region", "residence_fraction"]]
    )
    print(top_regions.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
