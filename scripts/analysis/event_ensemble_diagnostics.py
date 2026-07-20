from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
TABLE_DIR = BASE_DIR / "outputs" / "tables"
VALIDATION_DIR = TABLE_DIR / "validation"
IMPACT_DIR = TABLE_DIR / "impacts"
TRAJ_DIR = TABLE_DIR / "trajectories"
CHART_DIR = BASE_DIR / "outputs" / "charts"

VERTICAL_PATH = VALIDATION_DIR / "caliop_vertical_regime_monthly.csv"
PM_PATH = IMPACT_DIR / "openaq_pm25_regime_monthly.csv"
RADIATIVE_PATH = IMPACT_DIR / "vertical_profile_radiative_sensitivity_monthly.csv"
TRAJECTORY_POINTS = TRAJ_DIR / "era5_full_period_residence_points.csv"
HYSPLIT_CASES = TRAJ_DIR / "hysplit_ready_cases_summary.csv"

EVENTS_OUT = VALIDATION_DIR / "event_ensemble_top10_months.csv"
SOURCE_OUT = VALIDATION_DIR / "event_ensemble_source_residence_summary.csv"
SUMMARY_OUT = VALIDATION_DIR / "event_ensemble_regime_summary.csv"
FIGURE_OUT = CHART_DIR / "event_ensemble_diagnostics.png"
FIGURE_PDF_OUT = CHART_DIR / "event_ensemble_diagnostics.pdf"

EVENT_ORDER = [
    "elevated_dust_transport",
    "near_surface_stagnation",
    "mixed_dust_pollution",
]
EVENT_LABELS = {
    "elevated_dust_transport": "Elevated dust",
    "near_surface_stagnation": "Near-surface stagnation",
    "mixed_dust_pollution": "Mixed dust-pollution",
}


def pct_rank(frame: pd.DataFrame, column: str, invert: bool = False) -> pd.Series:
    values = pd.to_numeric(frame.get(column), errors="coerce")
    ranks = values.rank(pct=True)
    return 1 - ranks if invert else ranks


def mean_score(parts: list[pd.Series]) -> pd.Series:
    return pd.concat(parts, axis=1).mean(axis=1, skipna=True)


def load_monthly() -> pd.DataFrame:
    vertical = pd.read_csv(VERTICAL_PATH)
    pm = pd.read_csv(PM_PATH)
    pm_month = (
        pm.groupby("month", as_index=False)
        .agg(
            mean_pm25_ugm3=("pm25_ugm3", "mean"),
            mean_pm25_anom_ugm3=("pm25_anom_ugm3", "mean"),
            pm_city_count=("city", "nunique"),
        )
    )
    df = vertical.merge(pm_month, on="month", how="left")
    if RADIATIVE_PATH.exists():
        rad = pd.read_csv(RADIATIVE_PATH)
        rad = rad[rad["scenario"].eq("caliop_constrained")].copy()
        keep = [
            "month",
            "caliop_minus_merra2_absorption_center_altitude_km",
            "caliop_minus_merra2_near_surface_heating_fraction_0_2km",
            "caliop_minus_merra2_max_layer_heating_k_day",
        ]
        df = df.merge(rad[[c for c in keep if c in rad.columns]].drop_duplicates("month"), on="month", how="left")
    if HYSPLIT_CASES.exists():
        cases = pd.read_csv(HYSPLIT_CASES)
        case_months = cases["case"].astype(str).str.extract(r"(\d{4})_(\d{2})").dropna()
        hysplit_months = set(case_months[0] + "-" + case_months[1])
        df["hysplit_ready_case_available"] = df["month"].isin(hysplit_months)
    else:
        df["hysplit_ready_case_available"] = False
    return df


def select_events(df: pd.DataFrame) -> pd.DataFrame:
    # NON-CIRCULAR DESIGN: event classes are ranked using ONLY meteorology and
    # column-aerosol variables. CALIOP vertical structure, surface PM anomaly and
    # trajectory residence are deliberately excluded from selection so that any
    # difference in those quantities between classes is an independent consequence
    # of the meteorology/column-aerosol definition, not a re-use of the selection
    # variables. (Previously the elevated-dust score used CALIOP center altitude and
    # elevated fractions, and the stagnation score used CALIOP near-surface fraction
    # and PM anomaly, which made the reported vertical/PM contrasts partly circular.)
    elevated_score = mean_score(
        [
            pct_rank(df, "regional_DUEXTTAU"),        # column dust extinction (MERRA-2)
            pct_rank(df, "regional_dust_aod"),        # column dust AOD (CALIOP-typed)
            pct_rank(df, "era5_dushanbe_blh_m"),      # deep boundary layer -> mixing/transport
            pct_rank(df, "era5_dushanbe_wind10_ms"),  # stronger winds -> transport
        ]
    )
    near_surface_score = mean_score(
        [
            pct_rank(df, "theta_gradient_med"),                   # strong lower-tropo stability
            pct_rank(df, "era5_dushanbe_blh_m", invert=True),     # shallow boundary layer
            pct_rank(df, "FineModeFraction_500nm[eta]"),          # fine-dominated column
            pct_rank(df, "era5_dushanbe_wind10_ms", invert=True), # weak winds -> stagnation
        ]
    )
    mixed_score = mean_score(
        [
            pct_rank(df, "regional_polluted_dust_aod"),
            pct_rank(df, "regional_dust_aod"),
            pct_rank(df, "Fine_Mode_AOD_500nm[tau_f]"),
            pct_rank(df, "FineModeFraction_500nm[eta]"),
            pct_rank(df, "theta_gradient_med"),
        ]
    )
    specs = [
        (
            "elevated_dust_transport",
            df["regime"].isin(["Coarse dust transport", "Transition"]),
            elevated_score,
        ),
        (
            "near_surface_stagnation",
            df["regime"].isin(["Fine-mode stagnation", "Mixed stagnation-dust"]),
            near_surface_score,
        ),
        ("mixed_dust_pollution", df["regime"].eq("Mixed stagnation-dust"), mixed_score),
    ]
    rows = []
    keep = [
        "month",
        "season",
        "regime",
        "theta_gradient_med",
        "era5_dushanbe_blh_m",
        "regional_DUEXTTAU",
        "regional_dust_aod",
        "regional_polluted_dust_aod",
        "FineModeFraction_500nm[eta]",
        "dust_plus_polluted_dust_center_altitude_km",
        "dust_plus_polluted_dust_near_surface_fraction_0_2km",
        "dust_plus_polluted_dust_free_troposphere_fraction_2_5km",
        "dust_plus_polluted_dust_above_blh_fraction",
        "mean_pm25_ugm3",
        "mean_pm25_anom_ugm3",
        "pm_city_count",
        "caliop_minus_merra2_absorption_center_altitude_km",
        "caliop_minus_merra2_near_surface_heating_fraction_0_2km",
        "caliop_minus_merra2_max_layer_heating_k_day",
        "hysplit_ready_case_available",
    ]
    for event_type, mask, score in specs:
        sub = df.loc[mask, [c for c in keep if c in df.columns]].copy()
        sub["event_type"] = event_type
        sub["event_score"] = score[mask]
        sub = sub.sort_values("event_score", ascending=False).head(10)
        sub["rank_within_event_type"] = np.arange(1, len(sub) + 1)
        rows.append(sub)
    return pd.concat(rows, ignore_index=True).sort_values(["event_type", "rank_within_event_type"])


def source_summary(events: pd.DataFrame) -> pd.DataFrame:
    if not TRAJECTORY_POINTS.exists():
        return pd.DataFrame()
    points = pd.read_csv(
        TRAJECTORY_POINTS,
        usecols=["month", "pressure_hPa", "duration_days", "source_region", "ensemble_member_id"],
    )
    joined = points.merge(events[["month", "event_type"]], on="month", how="inner")
    if joined.empty:
        return pd.DataFrame()
    summary = (
        joined.groupby(["event_type", "source_region"], as_index=False)
        .agg(
            point_count=("source_region", "size"),
            month_count=("month", "nunique"),
            ensemble_member_count=("ensemble_member_id", "nunique"),
        )
        .sort_values(["event_type", "source_region"])
    )
    summary["residence_fraction"] = summary["point_count"] / summary.groupby("event_type")[
        "point_count"
    ].transform("sum")
    return summary.sort_values(["event_type", "residence_fraction"], ascending=[True, False])


def event_summary(events: pd.DataFrame) -> pd.DataFrame:
    return (
        events.groupby("event_type", as_index=False)
        .agg(
            months=("month", "nunique"),
            mean_center_altitude_km=("dust_plus_polluted_dust_center_altitude_km", "mean"),
            mean_near_surface_fraction=("dust_plus_polluted_dust_near_surface_fraction_0_2km", "mean"),
            mean_above_blh_fraction=("dust_plus_polluted_dust_above_blh_fraction", "mean"),
            mean_pm25_anom_ugm3=("mean_pm25_anom_ugm3", "mean"),
            hysplit_ready_cases=("hysplit_ready_case_available", "sum"),
        )
        .sort_values("event_type")
    )


def plot(events: pd.DataFrame, sources: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=300, constrained_layout=True)
    summary = event_summary(events).set_index("event_type").reindex(EVENT_ORDER)
    x = np.arange(len(summary))
    axes[0].bar(x - 0.18, summary["mean_center_altitude_km"], width=0.36, label="Center altitude")
    axes[0].bar(x + 0.18, summary["mean_near_surface_fraction"], width=0.36, label="0-2 km fraction")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([EVENT_LABELS[e] for e in summary.index], rotation=25, ha="right")
    axes[0].set_title("Top-10 event vertical structure")
    axes[0].legend(frameon=False, fontsize=7)
    axes[0].grid(axis="y", color="#DDDDDD", linewidth=0.4)

    if not sources.empty:
        top = sources.sort_values("residence_fraction", ascending=False).groupby("event_type").head(3)
        pivot = top.pivot(index="event_type", columns="source_region", values="residence_fraction").reindex(EVENT_ORDER).fillna(0)
        bottom = np.zeros(len(pivot))
        for region in pivot.columns:
            values = pivot[region].to_numpy()
            axes[1].bar(np.arange(len(pivot)), values, bottom=bottom, label=region)
            bottom += values
        axes[1].set_xticks(np.arange(len(pivot)))
        axes[1].set_xticklabels([EVENT_LABELS[e] for e in pivot.index], rotation=25, ha="right")
        axes[1].set_ylim(0, min(1.0, max(0.1, bottom.max() * 1.15)))
        axes[1].legend(frameon=False, fontsize=5.8, loc="upper left")
    axes[1].set_title("Dominant ERA5 residence regions")
    axes[1].grid(axis="y", color="#DDDDDD", linewidth=0.4)
    for idx, ax in enumerate(axes):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(-0.16, 1.04, chr(97 + idx), transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.savefig(FIGURE_OUT, bbox_inches="tight")
    fig.savefig(FIGURE_PDF_OUT, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    events = select_events(load_monthly())
    sources = source_summary(events)
    summary = event_summary(events)
    events.to_csv(EVENTS_OUT, index=False)
    sources.to_csv(SOURCE_OUT, index=False)
    summary.to_csv(SUMMARY_OUT, index=False)
    plot(events, sources)

    assert events["event_type"].nunique() == 3
    assert events.groupby("event_type")["month"].nunique().min() == 10
    assert SUMMARY_OUT.exists() and SUMMARY_OUT.stat().st_size > 0
    assert FIGURE_OUT.exists() and FIGURE_OUT.stat().st_size > 0
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
