from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
TABLE_DIR = BASE_DIR / "outputs" / "tables"
OUT_DIR = TABLE_DIR / "impacts"
CHART_DIR = BASE_DIR / "outputs" / "charts"

INPUT = OUT_DIR / "openaq_pm25_regime_monthly.csv"
CITY_MONTH_OUT = OUT_DIR / "openaq_pm25_exposure_city_monthly.csv"
SUMMARY_OUT = OUT_DIR / "openaq_pm25_exposure_regime_summary.csv"
TOTALS_OUT = OUT_DIR / "openaq_pm25_exposure_regime_totals.csv"
FIGURE_OUT = CHART_DIR / "openaq_pm25_exposure_screening.png"
FIGURE_PDF_OUT = CHART_DIR / "openaq_pm25_exposure_screening.pdf"

# Severity screen: fraction of city-months whose MONTHLY MEAN exceeds 15 ug/m3.
# 15 is the numerical value of the WHO 2021 24-hour guideline, used here only as a
# recognisable severity level for monthly means. This is NOT a 24-hour-exceedance
# metric (that needs daily data); OpenAQ here is monthly. The WHO annual guideline
# (5 ug/m3) is the timescale-matched long-term metric and is exceeded in nearly every
# populated city-month, so it does not discriminate regimes.
PM25_SEVERITY_LEVEL_UGM3 = 15.0
REGIME_ORDER = [
    "Fine-mode stagnation",
    "Coarse dust transport",
    "Mixed stagnation-dust",
    "Transition",
    "Weak/background",
]
REGIME_COLORS = {
    "Fine-mode stagnation": "#0072B2",
    "Coarse dust transport": "#D55E00",
    "Mixed stagnation-dust": "#009E73",
    "Transition": "#999999",
    "Weak/background": "#CC79A7",
}


def load_city_months() -> pd.DataFrame:
    df = pd.read_csv(INPUT)
    month_start = pd.to_datetime(df["month"] + "-01")
    df["days_in_month"] = month_start.dt.days_in_month
    df["positive_pm25_anom_ugm3"] = df["pm25_anom_ugm3"].clip(lower=0)
    df["pm25_burden_ugm3_day"] = df["pm25_ugm3"] * df["days_in_month"]
    df["positive_anom_burden_ugm3_day"] = df["positive_pm25_anom_ugm3"] * df["days_in_month"]
    df["monthly_mean_gt15_screen"] = df["pm25_ugm3"] > PM25_SEVERITY_LEVEL_UGM3
    return df


def summarize_city_regime(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["city", "regime"], as_index=False)
        .agg(
            months=("month", "nunique"),
            mean_pm25_ugm3=("pm25_ugm3", "mean"),
            mean_pm25_anom_ugm3=("pm25_anom_ugm3", "mean"),
            mean_positive_pm25_anom_ugm3=("positive_pm25_anom_ugm3", "mean"),
            total_pm25_burden_ugm3_day=("pm25_burden_ugm3_day", "sum"),
            total_positive_anom_burden_ugm3_day=("positive_anom_burden_ugm3_day", "sum"),
            monthly_mean_gt15_months=("monthly_mean_gt15_screen", "sum"),
            monthly_mean_gt15_fraction=("monthly_mean_gt15_screen", "mean"),
            median_coverage_percent=("coverage_percent", "median"),
        )
        .sort_values(["city", "regime"])
    )


def summarize_regime_totals(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby("regime", as_index=False)
        .agg(
            city_months=("month", "count"),
            cities=("city", "nunique"),
            mean_pm25_ugm3=("pm25_ugm3", "mean"),
            mean_pm25_anom_ugm3=("pm25_anom_ugm3", "mean"),
            total_positive_anom_burden_ugm3_day=("positive_anom_burden_ugm3_day", "sum"),
            monthly_mean_gt15_fraction=("monthly_mean_gt15_screen", "mean"),
        )
        .sort_values("regime")
    )
    total_city_months = out["city_months"].sum()
    total_burden = out["total_positive_anom_burden_ugm3_day"].sum()
    out["city_month_share"] = out["city_months"] / total_city_months
    out["positive_anom_burden_share"] = np.where(
        total_burden > 0, out["total_positive_anom_burden_ugm3_day"] / total_burden, np.nan
    )
    order = {regime: i for i, regime in enumerate(REGIME_ORDER)}
    return out.assign(_order=out["regime"].map(order).fillna(99)).sort_values("_order").drop(columns="_order")


def plot_exposure(totals: pd.DataFrame) -> None:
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
    totals = totals.set_index("regime").reindex([r for r in REGIME_ORDER if r in totals["regime"].values])
    colors = [REGIME_COLORS[r] for r in totals.index]
    x = np.arange(len(totals))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=300, constrained_layout=True)
    width = 0.36
    axes[0].bar(x - width / 2, totals["city_month_share"], width, color="#BBBBBB", label="Observed city-months")
    axes[0].bar(
        x + width / 2,
        totals["positive_anom_burden_share"],
        width,
        color=colors,
        label="Positive anomaly burden",
    )
    axes[0].set_ylabel("Share")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(totals.index, rotation=35, ha="right")
    axes[0].set_ylim(0, max(0.55, float(totals["positive_anom_burden_share"].max()) * 1.15))
    axes[0].legend(frameon=False, fontsize=7)
    axes[0].set_title("Exposure-burden concentration")

    axes[1].bar(x, totals["monthly_mean_gt15_fraction"], color=colors)
    axes[1].set_ylabel("Fraction of city-months")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(totals.index, rotation=35, ha="right")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Monthly mean > 15 ug m-3")
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.4)
    axes[0].text(-0.18, 1.04, "a", transform=axes[0].transAxes, fontsize=10, fontweight="bold")
    axes[1].text(-0.18, 1.04, "b", transform=axes[1].transAxes, fontsize=10, fontweight="bold")
    fig.savefig(FIGURE_OUT)
    fig.savefig(FIGURE_PDF_OUT)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    city_month = load_city_months()
    city_summary = summarize_city_regime(city_month)
    totals = summarize_regime_totals(city_month)
    city_month.to_csv(CITY_MONTH_OUT, index=False)
    city_summary.to_csv(SUMMARY_OUT, index=False)
    totals.to_csv(TOTALS_OUT, index=False)
    plot_exposure(totals)

    assert city_month["city"].nunique() >= 4
    assert city_month["regime"].nunique() >= 4
    assert totals["positive_anom_burden_share"].notna().any()
    assert FIGURE_OUT.exists() and FIGURE_OUT.stat().st_size > 0
    print(totals.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
