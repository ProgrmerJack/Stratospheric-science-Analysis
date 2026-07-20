from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data" / "health"
TABLE_DIR = BASE_DIR / "outputs" / "tables"
OUT_DIR = TABLE_DIR / "impacts"
CHART_DIR = BASE_DIR / "outputs" / "charts"

OPENAQ_CITY_MONTHS = OUT_DIR / "openaq_pm25_exposure_city_monthly.csv"
POPULATION_CACHE = BASE_DIR / "Data" / "population" / "ghsl_city_buffer_population_2025.csv"
MORTALITY_CACHE = DATA_DIR / "world_bank_crude_death_rate_latest.csv"
CITY_MONTH_OUT = OUT_DIR / "epidemiological_attribution_city_monthly.csv"
REGIME_SUMMARY_OUT = OUT_DIR / "epidemiological_attribution_regime_summary.csv"
FIGURE_OUT = CHART_DIR / "epidemiological_attribution_by_regime.png"
FIGURE_PDF_OUT = CHART_DIR / "epidemiological_attribution_by_regime.pdf"

WORLD_BANK_URL = (
    "https://api.worldbank.org/v2/country/KAZ;KGZ;TJK;UZB/"
    "indicator/SP.DYN.CDRT.IN?format=json&per_page=300"
)
WORLD_BANK_INDICATOR = "SP.DYN.CDRT.IN"
MAIN_BUFFER_KM = 25
COUNTRY_ALPHA2 = {"KAZ": "KZ", "KGZ": "KG", "TJK": "TJ", "UZB": "UZ"}
RR_SCENARIOS = {
    "low_rr_1p04": 1.04,
    "central_rr_1p08": 1.08,
    "high_rr_1p12": 1.12,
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


def fetch_world_bank_mortality() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(WORLD_BANK_URL, timeout=90) as response:
        payload = json.loads(response.read().decode("utf-8"))
    metadata, rows = payload
    records = []
    for item in rows:
        value = item.get("value")
        iso3 = item.get("countryiso3code")
        if value is None or iso3 not in COUNTRY_ALPHA2:
            continue
        records.append(
            {
                "country_name": item["country"]["value"],
                "country_alpha2": COUNTRY_ALPHA2[iso3],
                "country_iso3": iso3,
                "indicator": WORLD_BANK_INDICATOR,
                "indicator_name": item["indicator"]["value"],
                "year": int(item["date"]),
                "crude_death_rate_per_1000": float(value),
                "world_bank_last_updated": metadata.get("lastupdated"),
                "source_url": WORLD_BANK_URL,
            }
        )
    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("World Bank crude-death-rate request returned no usable values.")
    latest = (
        df.sort_values(["country_alpha2", "year"], ascending=[True, False])
        .groupby("country_alpha2", as_index=False)
        .first()
        .sort_values("country_alpha2")
    )
    latest.to_csv(MORTALITY_CACHE, index=False)
    return latest


def load_mortality() -> pd.DataFrame:
    if MORTALITY_CACHE.exists():
        cached = pd.read_csv(MORTALITY_CACHE)
        if "country" in cached.columns and "country_name" not in cached.columns:
            cached = cached.rename(columns={"country": "country_name"})
            cached.to_csv(MORTALITY_CACHE, index=False)
        if set(COUNTRY_ALPHA2.values()).issubset(set(cached["country_alpha2"])):
            return cached
    return fetch_world_bank_mortality()


def load_city_months() -> pd.DataFrame:
    pm = pd.read_csv(OPENAQ_CITY_MONTHS)
    pop = pd.read_csv(POPULATION_CACHE)
    mortality = load_mortality()
    required = {"city", "country", "month", "regime", "pm25_ugm3", "pm25_anom_ugm3", "days_in_month"}
    missing = required.difference(pm.columns)
    if missing:
        raise ValueError(f"Missing OpenAQ columns: {sorted(missing)}")
    pm = pm.dropna(subset=list(required)).copy()
    merged = pm.merge(pop, on=["city", "country"], how="inner", validate="many_to_many")
    merged = merged.merge(mortality, left_on="country", right_on="country_alpha2", how="inner")
    if merged.empty:
        raise ValueError("No city-month rows survived PM, population and mortality joins.")
    return merged


def attribution_rows(df: pd.DataFrame) -> pd.DataFrame:
    base = df.copy()
    base["positive_pm25_anom_ugm3"] = base["pm25_anom_ugm3"].clip(lower=0)
    base["person_days"] = base["population_count"] * base["days_in_month"]
    base["person_years"] = base["person_days"] / 365.25
    base["baseline_deaths"] = (
        base["population_count"] * base["crude_death_rate_per_1000"] / 1000.0 * base["days_in_month"] / 365.25
    )
    rows = []
    for scenario, rr_per_10 in RR_SCENARIOS.items():
        out = base.copy()
        beta = np.log(rr_per_10)
        out["scenario"] = scenario
        out["rr_per_10_ugm3"] = rr_per_10
        out["relative_risk_positive_anom"] = np.exp(beta * out["positive_pm25_anom_ugm3"] / 10.0)
        out["attributable_fraction"] = (
            out["relative_risk_positive_anom"] - 1.0
        ) / out["relative_risk_positive_anom"]
        out["attributed_deaths"] = out["baseline_deaths"] * out["attributable_fraction"]
        out["attributed_deaths_per_100k_person_years"] = np.where(
            out["person_years"] > 0,
            out["attributed_deaths"] / out["person_years"] * 100_000.0,
            np.nan,
        )
        rows.append(out)
    keep = [
        "city",
        "country",
        "month",
        "regime",
        "buffer_km",
        "population_year",
        "population_count",
        "pm25_ugm3",
        "pm25_anom_ugm3",
        "positive_pm25_anom_ugm3",
        "days_in_month",
        "person_days",
        "person_years",
        "country_iso3",
        "year",
        "crude_death_rate_per_1000",
        "baseline_deaths",
        "scenario",
        "rr_per_10_ugm3",
        "relative_risk_positive_anom",
        "attributable_fraction",
        "attributed_deaths",
        "attributed_deaths_per_100k_person_years",
        "source_url",
    ]
    return pd.concat(rows, ignore_index=True)[keep].sort_values(
        ["scenario", "buffer_km", "city", "month"]
    )


def weighted_mean(group: pd.DataFrame, value: str, weight: str = "person_days") -> float:
    values = group[value].to_numpy(dtype=float)
    weights = group[weight].to_numpy(dtype=float)
    total = np.nansum(weights)
    if total <= 0:
        return np.nan
    return float(np.nansum(values * weights) / total)


def summarize_regimes(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (buffer_km, scenario, regime), group in df.groupby(["buffer_km", "scenario", "regime"], sort=False):
        person_years = group["person_years"].sum()
        attributed = group["attributed_deaths"].sum()
        rows.append(
            {
                "buffer_km": buffer_km,
                "scenario": scenario,
                "regime": regime,
                "city_months": len(group),
                "cities": group["city"].nunique(),
                "person_days": group["person_days"].sum(),
                "person_years": person_years,
                "baseline_deaths": group["baseline_deaths"].sum(),
                "attributed_deaths": attributed,
                "attributed_deaths_per_100k_person_years": attributed / person_years * 100_000.0
                if person_years > 0
                else np.nan,
                "population_weighted_pm25_ugm3": weighted_mean(group, "pm25_ugm3"),
                "population_weighted_positive_pm25_anom_ugm3": weighted_mean(
                    group, "positive_pm25_anom_ugm3"
                ),
                "population_weighted_attributable_fraction_percent": 100.0
                * weighted_mean(group, "attributable_fraction"),
            }
        )
    out = pd.DataFrame(rows)
    out["person_day_share"] = out["person_days"] / out.groupby(["buffer_km", "scenario"])[
        "person_days"
    ].transform("sum")
    total_attr = out.groupby(["buffer_km", "scenario"])["attributed_deaths"].transform("sum")
    out["attributed_death_share"] = np.where(total_attr > 0, out["attributed_deaths"] / total_attr, np.nan)
    order = {regime: i for i, regime in enumerate(REGIME_ORDER)}
    scenario_order = {scenario: i for i, scenario in enumerate(RR_SCENARIOS)}
    return (
        out.assign(
            _regime_order=out["regime"].map(order).fillna(99),
            _scenario_order=out["scenario"].map(scenario_order).fillna(99),
        )
        .sort_values(["buffer_km", "_scenario_order", "_regime_order"])
        .drop(columns=["_regime_order", "_scenario_order"])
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
    main = summary[
        summary["buffer_km"].eq(MAIN_BUFFER_KM) & summary["scenario"].eq("central_rr_1p08")
    ].set_index("regime")
    main = main.reindex([regime for regime in REGIME_ORDER if regime in main.index])
    colors = [REGIME_COLORS[regime] for regime in main.index]
    x = np.arange(len(main))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=300, constrained_layout=True)
    axes[0].bar(x, main["attributed_deaths"], color=colors, edgecolor="white", linewidth=0.5)
    axes[0].set_ylabel("Attributed deaths in observed sample")
    axes[0].set_title("Scenario burden")

    axes[1].bar(
        x,
        main["attributed_deaths_per_100k_person_years"],
        color=colors,
        edgecolor="white",
        linewidth=0.5,
    )
    axes[1].set_ylabel("Deaths per 100,000 person-years")
    axes[1].set_title("Population-normalized burden")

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
    city_months = load_city_months()
    attributed = attribution_rows(city_months)
    summary = summarize_regimes(attributed)
    attributed.to_csv(CITY_MONTH_OUT, index=False)
    summary.to_csv(REGIME_SUMMARY_OUT, index=False)
    plot_summary(summary)

    assert set(RR_SCENARIOS).issubset(set(attributed["scenario"]))
    assert set(["KZ", "KG", "TJ", "UZ"]).issubset(set(attributed["country"]))
    assert attributed["attributed_deaths"].ge(0).all()
    assert summary["attributed_deaths"].ge(0).all()
    assert MORTALITY_CACHE.exists() and MORTALITY_CACHE.stat().st_size > 0
    assert FIGURE_OUT.exists() and FIGURE_OUT.stat().st_size > 0

    main_summary = summary[
        summary["buffer_km"].eq(MAIN_BUFFER_KM) & summary["scenario"].eq("central_rr_1p08")
    ]
    print(main_summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
