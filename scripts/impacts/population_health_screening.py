from __future__ import annotations

import os
from pathlib import Path

import ee
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data" / "population"
TABLE_DIR = BASE_DIR / "outputs" / "tables"
OUT_DIR = TABLE_DIR / "impacts"
CHART_DIR = BASE_DIR / "outputs" / "charts"

OPENAQ_CITY_MONTHS = OUT_DIR / "openaq_pm25_exposure_city_monthly.csv"
POPULATION_CACHE = DATA_DIR / "ghsl_city_buffer_population_2025.csv"
CITY_REGIME_OUT = OUT_DIR / "population_weighted_pm25_city_regime.csv"
REGIME_SUMMARY_OUT = OUT_DIR / "population_weighted_pm25_regime_summary.csv"
FIGURE_OUT = CHART_DIR / "population_weighted_pm25_health_screening.png"
FIGURE_PDF_OUT = CHART_DIR / "population_weighted_pm25_health_screening.pdf"

EE_PROJECT = os.environ.get("EE_PROJECT", "project-6304b1d4-77dd-4f92-823")
GHSL_COLLECTION = "JRC/GHSL/P2023A/GHS_POP"
POPULATION_YEAR = "2025"
MAIN_BUFFER_KM = 25
BUFFER_KM = (10, 25, 50)
RR_PER_10_UGM3 = 1.08
WHO_PM25_24H_UGM3 = 15.0

CITY_COORDS = {
    "Almaty": {"country": "KZ", "lat": 43.2383, "lon": 76.9455},
    "Bishkek": {"country": "KG", "lat": 42.8746, "lon": 74.5698},
    "Dushanbe": {"country": "TJ", "lat": 38.5598, "lon": 68.7870},
    "Tashkent": {"country": "UZ", "lat": 41.2995, "lon": 69.2401},
}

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


def initialize_ee() -> None:
    ee.Initialize(project=EE_PROJECT)


def population_features() -> ee.FeatureCollection:
    features = []
    for city, coords in CITY_COORDS.items():
        point = ee.Geometry.Point([coords["lon"], coords["lat"]])
        for buffer_km in BUFFER_KM:
            geom = point.buffer(buffer_km * 1000)
            features.append(
                ee.Feature(
                    geom,
                    {
                        "city": city,
                        "country": coords["country"],
                        "center_lat": coords["lat"],
                        "center_lon": coords["lon"],
                        "buffer_km": buffer_km,
                    },
                )
            )
    return ee.FeatureCollection(features)


def fetch_ghsl_population() -> pd.DataFrame:
    initialize_ee()
    image = (
        ee.ImageCollection(GHSL_COLLECTION)
        .filter(ee.Filter.eq("system:index", POPULATION_YEAR))
        .first()
        .select("population_count")
    )
    reduced = image.reduceRegions(
        collection=population_features(),
        reducer=ee.Reducer.sum(),
        scale=100,
        tileScale=4,
    )
    features = reduced.map(lambda feature: feature.setGeometry(None)).getInfo()["features"]
    rows = []
    for feature in features:
        props = feature["properties"]
        rows.append(
            {
                "city": props["city"],
                "country": props["country"],
                "center_lat": props["center_lat"],
                "center_lon": props["center_lon"],
                "buffer_km": int(props["buffer_km"]),
                "population_year": int(POPULATION_YEAR),
                "population_count": float(props.get("sum", np.nan)),
                "source_dataset": GHSL_COLLECTION,
                "source_band": "population_count",
                "source_note": "GHSL P2023A residential population count; circular city buffer around OpenAQ city.",
            }
        )
    return pd.DataFrame(rows).sort_values(["city", "buffer_km"]).reset_index(drop=True)


def load_population() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if POPULATION_CACHE.exists():
        pop = pd.read_csv(POPULATION_CACHE)
        if set(CITY_COORDS).issubset(set(pop["city"])) and set(BUFFER_KM).issubset(set(pop["buffer_km"])):
            return pop
    pop = fetch_ghsl_population()
    pop.to_csv(POPULATION_CACHE, index=False)
    return pop


def load_open_aq() -> pd.DataFrame:
    df = pd.read_csv(OPENAQ_CITY_MONTHS)
    needed = ["city", "month", "regime", "pm25_ugm3", "pm25_anom_ugm3", "days_in_month"]
    missing = set(needed).difference(df.columns)
    if missing:
        raise ValueError(f"Missing OpenAQ columns: {sorted(missing)}")
    return df.dropna(subset=needed).copy()


def add_health_screen_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["positive_pm25_anom_ugm3"] = out["pm25_anom_ugm3"].clip(lower=0)
    out["person_days"] = out["population_count"] * out["days_in_month"]
    out["pm25_person_days"] = out["pm25_ugm3"] * out["person_days"]
    out["pm25_anom_person_days"] = out["pm25_anom_ugm3"] * out["person_days"]
    out["positive_anom_person_days"] = out["positive_pm25_anom_ugm3"] * out["person_days"]
    beta = np.log(RR_PER_10_UGM3)
    out["rr_screen_positive_anom"] = np.exp(beta * out["positive_pm25_anom_ugm3"] / 10.0)
    out["excess_relative_risk_percent"] = (out["rr_screen_positive_anom"] - 1.0) * 100.0
    out["attributable_fraction_screen"] = (out["rr_screen_positive_anom"] - 1.0) / out["rr_screen_positive_anom"]
    out["risk_weighted_person_days"] = out["person_days"] * out["attributable_fraction_screen"]
    out["who_24h_screen_exceeded"] = out["pm25_ugm3"] > WHO_PM25_24H_UGM3
    return out


def weighted_mean(group: pd.DataFrame, value: str, weight: str = "person_days") -> float:
    weights = group[weight].to_numpy(dtype=float)
    values = group[value].to_numpy(dtype=float)
    total = np.nansum(weights)
    if total <= 0:
        return np.nan
    return float(np.nansum(values * weights) / total)


def summarize_city_regime(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (city, buffer_km, regime), group in df.groupby(["city", "buffer_km", "regime"], sort=False):
        rows.append(
            {
                "city": city,
                "buffer_km": buffer_km,
                "regime": regime,
                "months": group["month"].nunique(),
                "population_count": group["population_count"].iloc[0],
                "person_days": group["person_days"].sum(),
                "mean_pm25_ugm3": group["pm25_ugm3"].mean(),
                "mean_pm25_anom_ugm3": group["pm25_anom_ugm3"].mean(),
                "mean_positive_pm25_anom_ugm3": group["positive_pm25_anom_ugm3"].mean(),
                "mean_excess_relative_risk_percent": group["excess_relative_risk_percent"].mean(),
                "risk_weighted_person_days": group["risk_weighted_person_days"].sum(),
                "who_24h_screen_fraction": group["who_24h_screen_exceeded"].mean(),
            }
        )
    order = {regime: i for i, regime in enumerate(REGIME_ORDER)}
    return (
        pd.DataFrame(rows)
        .assign(_order=lambda d: d["regime"].map(order).fillna(99))
        .sort_values(["city", "buffer_km", "_order"])
        .drop(columns="_order")
    )


def summarize_regimes(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (buffer_km, regime), group in df.groupby(["buffer_km", "regime"], sort=False):
        person_days = group["person_days"].sum()
        rows.append(
            {
                "buffer_km": buffer_km,
                "regime": regime,
                "city_months": len(group),
                "cities": group["city"].nunique(),
                "person_days": person_days,
                "population_weighted_pm25_ugm3": weighted_mean(group, "pm25_ugm3"),
                "population_weighted_pm25_anom_ugm3": weighted_mean(group, "pm25_anom_ugm3"),
                "population_weighted_positive_pm25_anom_ugm3": weighted_mean(
                    group, "positive_pm25_anom_ugm3"
                ),
                "population_weighted_excess_relative_risk_percent": weighted_mean(
                    group, "excess_relative_risk_percent"
                ),
                "population_weighted_attributable_fraction_percent": 100.0
                * weighted_mean(group, "attributable_fraction_screen"),
                "risk_weighted_person_days": group["risk_weighted_person_days"].sum(),
                "who_24h_screen_person_day_fraction": group.loc[
                    group["who_24h_screen_exceeded"], "person_days"
                ].sum()
                / person_days,
            }
        )
    out = pd.DataFrame(rows)
    out["person_day_share"] = out["person_days"] / out.groupby("buffer_km")["person_days"].transform("sum")
    total_risk = out.groupby("buffer_km")["risk_weighted_person_days"].transform("sum")
    out["risk_weighted_person_day_share"] = np.where(
        total_risk > 0, out["risk_weighted_person_days"] / total_risk, np.nan
    )
    order = {regime: i for i, regime in enumerate(REGIME_ORDER)}
    return (
        out.assign(_order=out["regime"].map(order).fillna(99))
        .sort_values(["buffer_km", "_order"])
        .drop(columns="_order")
    )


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
    main = summary[summary["buffer_km"].eq(MAIN_BUFFER_KM)].set_index("regime")
    main = main.reindex([regime for regime in REGIME_ORDER if regime in main.index])
    colors = [REGIME_COLORS[regime] for regime in main.index]
    x = np.arange(len(main))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=300, constrained_layout=True)
    axes[0].bar(
        x,
        main["population_weighted_positive_pm25_anom_ugm3"],
        color=colors,
        edgecolor="white",
        linewidth=0.5,
    )
    axes[0].axhline(0, color="black", linewidth=0.7)
    axes[0].set_ylabel("Population-weighted anomaly (ug m-3)")
    axes[0].set_title("Positive PM2.5 anomaly")

    width = 0.36
    axes[1].bar(x - width / 2, main["person_day_share"], width, color="#BBBBBB", label="Observed person-days")
    axes[1].bar(
        x + width / 2,
        main["risk_weighted_person_day_share"],
        width,
        color=colors,
        label="Risk-weighted person-days",
    )
    axes[1].set_ylabel("Share")
    axes[1].set_ylim(0, max(0.65, float(main["risk_weighted_person_day_share"].max()) * 1.15))
    axes[1].set_title("Dose-response screen")
    axes[1].legend(frameon=False, fontsize=7)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(main.index, rotation=35, ha="right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.4)
    axes[0].text(-0.18, 1.04, "a", transform=axes[0].transAxes, fontsize=10, fontweight="bold")
    axes[1].text(-0.18, 1.04, "b", transform=axes[1].transAxes, fontsize=10, fontweight="bold")
    fig.savefig(FIGURE_OUT)
    fig.savefig(FIGURE_PDF_OUT)
    plt.close(fig)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    pop = load_population()
    openaq = load_open_aq()
    merged = openaq.merge(pop, on="city", how="inner", validate="many_to_many")
    if set(openaq["city"].unique()).difference(merged["city"].unique()):
        missing = sorted(set(openaq["city"].unique()).difference(merged["city"].unique()))
        raise ValueError(f"Missing population for cities: {missing}")
    scored = add_health_screen_columns(merged)
    city_summary = summarize_city_regime(scored)
    regime_summary = summarize_regimes(scored)
    city_summary.to_csv(CITY_REGIME_OUT, index=False)
    regime_summary.to_csv(REGIME_SUMMARY_OUT, index=False)
    plot_summary(regime_summary)

    assert set(BUFFER_KM).issubset(set(regime_summary["buffer_km"]))
    assert set(CITY_COORDS).issubset(set(city_summary["city"]))
    assert (regime_summary["person_days"] > 0).all()
    assert regime_summary["population_weighted_pm25_ugm3"].notna().all()
    assert POPULATION_CACHE.exists() and POPULATION_CACHE.stat().st_size > 0
    assert FIGURE_OUT.exists() and FIGURE_OUT.stat().st_size > 0

    main_summary = regime_summary[regime_summary["buffer_km"].eq(MAIN_BUFFER_KM)]
    print(main_summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
