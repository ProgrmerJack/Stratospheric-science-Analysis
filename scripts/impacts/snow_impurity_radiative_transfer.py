from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
TABLE_DIR = BASE_DIR / "outputs" / "tables"
OUT_DIR = TABLE_DIR / "impacts"
CHART_DIR = BASE_DIR / "outputs" / "charts"

RADIATIVE_MONTHLY = OUT_DIR / "radiative_closure_monthly.csv"
PIXEL_SUMMARY = OUT_DIR / "pixel_snow_darkening_summary.csv"
MONTHLY_OUT = OUT_DIR / "snow_impurity_radiative_transfer_monthly.csv"
SUMMARY_OUT = OUT_DIR / "snow_impurity_radiative_transfer_regime_summary.csv"
FIGURE_OUT = CHART_DIR / "snow_impurity_radiative_transfer.png"
FIGURE_PDF_OUT = CHART_DIR / "snow_impurity_radiative_transfer.pdf"

DOMAINS = ("pamir", "tien_shan")
SCENARIO_COLUMNS = {
    "pixel_median_response": "mean_pixel_snow_albedo_anom_p50",
    "dark_tail_response": "mean_pixel_snow_albedo_anom_p10",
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


def response_coefficients() -> pd.DataFrame:
    pixel = pd.read_csv(PIXEL_SUMMARY)
    rows = []
    for _, row in pixel[pixel["domain"].isin(DOMAINS)].iterrows():
        dust_anom = float(row["mean_dust_dep_mg_m2_month_anom"])
        if dust_anom <= 0:
            continue
        for scenario, column in SCENARIO_COLUMNS.items():
            rows.append(
                {
                    "domain": row["domain"],
                    "scenario": scenario,
                    "training_target_months": int(row["target_months"]),
                    "training_dust_dep_anom_mg_m2_month": dust_anom,
                    "training_snow_albedo_anom": float(row[column]),
                    "albedo_response_per_mg_m2_month": float(row[column]) / dust_anom,
                    "training_snow_pixel_fraction_lt_minus_0p05": float(
                        row["mean_snow_pixel_fraction_lt_minus_0p05"]
                    ),
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError("No valid pixel-scale snow-darkening response coefficients were available.")
    return out


def make_monthly() -> pd.DataFrame:
    rad = pd.read_csv(RADIATIVE_MONTHLY)
    rad = rad[rad["domain"].isin(DOMAINS)].copy()
    rad["month_start"] = pd.to_datetime(rad["month"] + "-01")
    rad["days_in_month"] = rad["month_start"].dt.days_in_month
    rad["positive_dust_dep_anom_mg_m2_month"] = rad["dust_dep_mg_m2_month_anom"].clip(lower=0)
    coeffs = response_coefficients()
    df = rad.merge(coeffs, on="domain", how="inner")
    df["emulated_snow_albedo_perturbation"] = (
        df["positive_dust_dep_anom_mg_m2_month"] * df["albedo_response_per_mg_m2_month"]
    )
    df["emulated_snow_albedo_perturbation"] = df["emulated_snow_albedo_perturbation"].clip(lower=-0.25, upper=0.0)
    df["snow_pixel_sw_forcing_wm2"] = (
        -df["emulated_snow_albedo_perturbation"] * df["estimated_down_sw_clr_wm2"]
    )
    df["domain_mean_sw_forcing_wm2"] = df["snow_pixel_sw_forcing_wm2"] * df[
        "modis_snow_cover_fraction"
    ].clip(lower=0, upper=1)
    df["domain_energy_mj_m2_month"] = (
        df["domain_mean_sw_forcing_wm2"] * df["days_in_month"] * 86_400.0 / 1_000_000.0
    )
    keep = [
        "month",
        "domain",
        "regime",
        "season",
        "scenario",
        "dust_dep_mg_m2_month",
        "dust_dep_mg_m2_month_anom",
        "positive_dust_dep_anom_mg_m2_month",
        "training_target_months",
        "training_dust_dep_anom_mg_m2_month",
        "training_snow_albedo_anom",
        "albedo_response_per_mg_m2_month",
        "mcd43_wsa_shortwave_albedo_anom",
        "modis_snow_cover_fraction",
        "modis_snow_albedo_fraction_anom",
        "estimated_down_sw_clr_wm2",
        "emulated_snow_albedo_perturbation",
        "snow_pixel_sw_forcing_wm2",
        "domain_mean_sw_forcing_wm2",
        "domain_energy_mj_m2_month",
    ]
    return df[keep].sort_values(["domain", "scenario", "month"])


def summarize(monthly: pd.DataFrame) -> pd.DataFrame:
    summary = (
        monthly.groupby(["domain", "scenario", "regime"], as_index=False)
        .agg(
            months=("month", "nunique"),
            mean_dust_dep_mg_m2_month=("dust_dep_mg_m2_month", "mean"),
            mean_positive_dust_dep_anom_mg_m2_month=("positive_dust_dep_anom_mg_m2_month", "mean"),
            mean_emulated_snow_albedo_perturbation_pct=(
                "emulated_snow_albedo_perturbation",
                lambda s: 100.0 * s.mean(),
            ),
            mean_snow_pixel_sw_forcing_wm2=("snow_pixel_sw_forcing_wm2", "mean"),
            mean_domain_sw_forcing_wm2=("domain_mean_sw_forcing_wm2", "mean"),
            total_domain_energy_mj_m2=("domain_energy_mj_m2_month", "sum"),
            mean_observed_modis_snow_albedo_anom_pct=(
                "modis_snow_albedo_fraction_anom",
                lambda s: 100.0 * s.mean(),
            ),
        )
    )
    order = {regime: i for i, regime in enumerate(REGIME_ORDER)}
    scenario_order = {scenario: i for i, scenario in enumerate(SCENARIO_COLUMNS)}
    return (
        summary.assign(
            _regime_order=summary["regime"].map(order).fillna(99),
            _scenario_order=summary["scenario"].map(scenario_order).fillna(99),
        )
        .sort_values(["domain", "_scenario_order", "_regime_order"])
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
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=300, sharey=True, constrained_layout=True)
    for ax, domain in zip(axes, DOMAINS):
        main = summary[
            summary["domain"].eq(domain) & summary["scenario"].eq("pixel_median_response")
        ].set_index("regime")
        main = main.reindex([regime for regime in REGIME_ORDER if regime in main.index])
        y = np.arange(len(main))
        colors = [REGIME_COLORS[regime] for regime in main.index]
        ax.barh(
            y,
            main["mean_domain_sw_forcing_wm2"],
            color=colors,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.set_yticks(y)
        ax.set_yticklabels(main.index)
        ax.invert_yaxis()
        ax.set_xlabel("Domain mean SW forcing (W m-2)")
        ax.set_title(domain.replace("_", " ").title())
        ax.grid(axis="x", color="#DDDDDD", linewidth=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].text(-0.18, 1.04, "a", transform=axes[0].transAxes, fontsize=10, fontweight="bold")
    axes[1].text(-0.18, 1.04, "b", transform=axes[1].transAxes, fontsize=10, fontweight="bold")
    fig.savefig(FIGURE_OUT)
    fig.savefig(FIGURE_PDF_OUT)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    monthly = make_monthly()
    summary = summarize(monthly)
    monthly.to_csv(MONTHLY_OUT, index=False)
    summary.to_csv(SUMMARY_OUT, index=False)
    plot_summary(summary)

    assert set(DOMAINS).issubset(set(monthly["domain"]))
    assert set(SCENARIO_COLUMNS).issubset(set(monthly["scenario"]))
    assert monthly["domain_mean_sw_forcing_wm2"].ge(0).all()
    assert summary["mean_domain_sw_forcing_wm2"].ge(0).all()
    assert FIGURE_OUT.exists() and FIGURE_OUT.stat().st_size > 0
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
