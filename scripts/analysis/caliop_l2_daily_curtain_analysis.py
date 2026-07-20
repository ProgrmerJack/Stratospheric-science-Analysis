from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data" / "caliop" / "l2"
TABLE_DIR = BASE_DIR / "outputs" / "tables"
VALIDATION_DIR = TABLE_DIR / "validation"
CHART_DIR = BASE_DIR / "outputs" / "charts"

PROFILE_IN = DATA_DIR / "caliop_l2_curtain_profiles_daily.csv"
REGIME_IN = TABLE_DIR / "regimes" / "aerosol_regime_monthly.csv"
EVENTS_IN = VALIDATION_DIR / "event_ensemble_top10_months.csv"

DAILY_OUT = VALIDATION_DIR / "caliop_l2_daily_curtain_summary.csv"
MONTHLY_OUT = VALIDATION_DIR / "caliop_l2_monthly_curtain_summary.csv"
REGIME_OUT = VALIDATION_DIR / "caliop_l2_regime_curtain_summary.csv"
STATUS_OUT = VALIDATION_DIR / "caliop_l2_daily_curtain_analysis_status.csv"
FIGURE_OUT = CHART_DIR / "caliop_l2_daily_curtain_analysis.png"
FIGURE_PDF_OUT = CHART_DIR / "caliop_l2_daily_curtain_analysis.pdf"

BINS = ["0_2km", "2_5km", "5_10km", "10_15km"]
REGIME_ORDER = [
    "Fine-mode stagnation",
    "Coarse dust transport",
    "Mixed stagnation-dust",
    "Transition",
    "Weak/background",
]


def blocked(message: str) -> None:
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"status": "blocked", "message": message}]).to_csv(STATUS_OUT, index=False)
    print(message)


def weighted_mean(group: pd.DataFrame, column: str) -> float:
    values = group[column].to_numpy(float)
    weights = group["profile_count"].to_numpy(float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return np.nan
    return float(np.average(values[mask], weights=weights[mask]))


def make_daily(profiles: pd.DataFrame) -> pd.DataFrame:
    usable = profiles[profiles["mean_profile_extinction_sum"].gt(0)].copy()
    rows = []
    for date, group in usable.groupby("date"):
        row = {
            "date": date,
            "granules": group["granule"].nunique(),
            "profile_count": int(group["profile_count"].sum()),
            "mean_profile_extinction_sum": weighted_mean(group, "mean_profile_extinction_sum"),
            "aerosol_extinction_center_altitude_km": weighted_mean(
                group, "aerosol_extinction_center_altitude_km"
            ),
        }
        for label in BINS:
            row[f"extinction_fraction_{label}"] = weighted_mean(group, f"extinction_fraction_{label}")
        rows.append(row)
    return pd.DataFrame(rows).sort_values("date")


def join_context(daily: pd.DataFrame) -> pd.DataFrame:
    out = daily.copy()
    out["month"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m")
    if REGIME_IN.exists():
        regimes = pd.read_csv(REGIME_IN)[["month", "regime", "season"]]
        out = out.merge(regimes, on="month", how="left")
    if EVENTS_IN.exists():
        events = pd.read_csv(EVENTS_IN)[["month", "event_type"]].drop_duplicates()
        event_types = events.groupby("month")["event_type"].apply(lambda s: ";".join(sorted(set(s))))
        out = out.merge(event_types.rename("event_types"), on="month", how="left")
    return out


def summarize_monthly(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for month, group in daily.groupby("month"):
        row = {
            "month": month,
            "days": group["date"].nunique(),
            "granules": group["granules"].sum(),
            "profile_count": group["profile_count"].sum(),
            "regime": group["regime"].dropna().iloc[0] if "regime" in group and group["regime"].notna().any() else pd.NA,
            "aerosol_extinction_center_altitude_km": weighted_mean(group, "aerosol_extinction_center_altitude_km"),
        }
        for label in BINS:
            row[f"extinction_fraction_{label}"] = weighted_mean(group, f"extinction_fraction_{label}")
        rows.append(row)
    return pd.DataFrame(rows).sort_values("month")


def summarize_regime(monthly: pd.DataFrame) -> pd.DataFrame:
    if "regime" not in monthly or monthly["regime"].isna().all():
        return pd.DataFrame()
    out = (
        monthly.dropna(subset=["regime"])
        .groupby("regime", as_index=False)
        .agg(
            months=("month", "nunique"),
            days=("days", "sum"),
            granules=("granules", "sum"),
            profile_count=("profile_count", "sum"),
            mean_center_altitude_km=("aerosol_extinction_center_altitude_km", "mean"),
            mean_near_surface_fraction=("extinction_fraction_0_2km", "mean"),
            mean_free_troposphere_fraction=("extinction_fraction_2_5km", "mean"),
        )
    )
    return (
        out.assign(_order=out["regime"].map({r: i for i, r in enumerate(REGIME_ORDER)}).fillna(99))
        .sort_values("_order")
        .drop(columns="_order")
    )


def plot(daily: pd.DataFrame) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), dpi=300, constrained_layout=True)
    x = pd.to_datetime(daily["date"])
    axes[0].plot(x, daily["aerosol_extinction_center_altitude_km"], marker="o", linewidth=1)
    axes[0].set_ylabel("Extinction center altitude (km)")
    axes[0].set_title("Daily CALIOP L2 curtain height")
    axes[1].plot(x, daily["extinction_fraction_0_2km"], marker="o", linewidth=1, label="0-2 km")
    axes[1].plot(x, daily["extinction_fraction_2_5km"], marker="o", linewidth=1, label="2-5 km")
    axes[1].set_ylabel("Extinction fraction")
    axes[1].set_title("Daily vertical fractions")
    axes[1].legend(frameon=False, fontsize=7)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(color="#DDDDDD", linewidth=0.4)
        ax.tick_params(axis="x", rotation=30)
    fig.savefig(FIGURE_OUT)
    fig.savefig(FIGURE_PDF_OUT)
    plt.close(fig)


def main() -> None:
    if not PROFILE_IN.exists():
        blocked(f"Missing CALIOP Level 2 profile table: {PROFILE_IN}")
        return
    profiles = pd.read_csv(PROFILE_IN)
    daily = make_daily(profiles)
    if daily.empty:
        blocked("CALIOP Level 2 table contains no positive-extinction Central Asia curtains.")
        return
    daily = join_context(daily)
    monthly = summarize_monthly(daily)
    regime = summarize_regime(monthly)
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(DAILY_OUT, index=False)
    monthly.to_csv(MONTHLY_OUT, index=False)
    regime.to_csv(REGIME_OUT, index=False)
    pd.DataFrame(
        [{"status": "ok", "message": "", "days": daily["date"].nunique(), "granules": int(daily["granules"].sum())}]
    ).to_csv(STATUS_OUT, index=False)
    plot(daily)
    assert DAILY_OUT.exists() and MONTHLY_OUT.exists() and FIGURE_OUT.exists()
    print(monthly.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
