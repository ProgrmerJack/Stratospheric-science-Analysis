from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
TABLE_DIR = BASE_DIR / "outputs" / "tables"
OUT_DIR = TABLE_DIR / "impacts"
VALIDATION_DIR = TABLE_DIR / "validation"
CHART_DIR = BASE_DIR / "outputs" / "charts"

VERTICAL_PATH = VALIDATION_DIR / "caliop_vertical_regime_monthly.csv"
CERES_PATH = OUT_DIR / "ceres_flux_regime_monthly.csv"
MONTHLY_OUT = OUT_DIR / "vertical_profile_radiative_sensitivity_monthly.csv"
SUMMARY_OUT = OUT_DIR / "vertical_profile_radiative_sensitivity_regime_summary.csv"
FIGURE_OUT = CHART_DIR / "vertical_profile_radiative_sensitivity.png"
FIGURE_PDF_OUT = CHART_DIR / "vertical_profile_radiative_sensitivity.pdf"

LAYERS = [
    ("0_2km", 0.0, 2.0, 1.0),
    ("2_5km", 2.0, 5.0, 3.5),
    ("5_10km", 5.0, 10.0, 7.5),
    ("10_15km", 10.0, 15.0, 12.5),
]
CALIOP_COLS = [f"dust_plus_polluted_dust_normalized_fraction_{label}" for label, *_ in LAYERS]
MERRA_COLS = [f"merra2_3d_dust_fraction_0_15norm_{label}" for label, *_ in LAYERS]
REGIME_ORDER = [
    "Fine-mode stagnation",
    "Coarse dust transport",
    "Mixed stagnation-dust",
    "Transition",
    "Weak/background",
]

SSA_DUST = 0.95
CP_AIR = 1004.0
GRAVITY = 9.80665
P0 = 101325.0
SCALE_HEIGHT_KM = 8.4


def daylight_mu0(month: str, latitude_deg: float = 42.0) -> float:
    date = pd.Timestamp(f"{month}-15")
    day = date.dayofyear
    lat = np.deg2rad(latitude_deg)
    decl = np.deg2rad(23.44) * np.sin(2 * np.pi * (day - 81) / 365.25)
    cos_h0 = np.clip(-np.tan(lat) * np.tan(decl), -1, 1)
    h0 = np.arccos(cos_h0)
    mean_mu = (
        h0 * np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.sin(h0)
    ) / max(h0, 1e-6)
    return float(np.clip(mean_mu, 0.18, 0.85))


def layer_air_mass_kg_m2(lower_km: float, upper_km: float) -> float:
    p_lower = P0 * np.exp(-lower_km / SCALE_HEIGHT_KM)
    p_upper = P0 * np.exp(-upper_km / SCALE_HEIGHT_KM)
    return float((p_lower - p_upper) / GRAVITY)


def normalized(values: pd.Series) -> np.ndarray:
    arr = values.astype(float).to_numpy()
    if not np.isfinite(arr).any() or np.nansum(arr) <= 0:
        return np.full(len(arr), np.nan)
    arr = np.nan_to_num(arr, nan=0.0)
    return arr / arr.sum()


def profile_radiative_metrics(row: pd.Series, scenario: str, profile: np.ndarray) -> dict:
    tau = float(row["regional_DUEXTTAU"])
    sw = float(row["central_asia_sfc_net_sw_clr_t_mon"])
    mu0 = daylight_mu0(row["month"])
    if not np.isfinite(tau) or not np.isfinite(sw) or not np.isfinite(profile).all():
        return {}

    absorption_tau = tau * (1 - SSA_DUST) * profile
    layer_absorption = sw * (1 - np.exp(-absorption_tau / mu0))
    centers = np.asarray([center for *_, center in LAYERS], dtype=float)
    masses = np.asarray([layer_air_mass_kg_m2(lower, upper) for _, lower, upper, _ in LAYERS])
    heating = layer_absorption / masses / CP_AIR * 86400.0
    total_absorption = float(layer_absorption.sum())
    forcing = -sw * (1 - np.exp(-tau / mu0))
    center = float(np.sum(layer_absorption * centers) / total_absorption) if total_absorption > 0 else np.nan
    near_surface_fraction = float(layer_absorption[0] / total_absorption) if total_absorption > 0 else np.nan

    out = {
        "month": row["month"],
        "regime": row["regime"],
        "scenario": scenario,
        "dust_aod": tau,
        "mu0": mu0,
        "surface_net_sw_clear_wm2": sw,
        "diagnostic_surface_sw_forcing_wm2": forcing,
        "atmospheric_absorption_wm2": total_absorption,
        "absorption_center_altitude_km": center,
        "near_surface_heating_fraction_0_2km": near_surface_fraction,
        "max_layer_heating_k_day": float(np.nanmax(heating)),
    }
    for value, heating_value, (label, *_rest) in zip(layer_absorption, heating, LAYERS):
        out[f"absorbed_sw_{label}_wm2"] = float(value)
        out[f"heating_rate_{label}_k_day"] = float(heating_value)
    return out


def make_monthly() -> pd.DataFrame:
    vertical = pd.read_csv(VERTICAL_PATH)
    ceres = pd.read_csv(CERES_PATH)[["month", "central_asia_sfc_net_sw_clr_t_mon"]]
    df = vertical.merge(ceres, on="month", how="left")
    rows = []
    for _, row in df.iterrows():
        caliop = normalized(row[CALIOP_COLS])
        merra = normalized(row[MERRA_COLS])
        for scenario, profile in [("merra2_native", merra), ("caliop_constrained", caliop)]:
            metrics = profile_radiative_metrics(row, scenario, profile)
            if metrics:
                rows.append(metrics)
    monthly = pd.DataFrame(rows)
    wide = monthly.pivot(index=["month", "regime"], columns="scenario")
    delta_rows = []
    for month, regime in wide.index:
        row = {"month": month, "regime": regime}
        for metric in [
            "diagnostic_surface_sw_forcing_wm2",
            "atmospheric_absorption_wm2",
            "absorption_center_altitude_km",
            "near_surface_heating_fraction_0_2km",
            "max_layer_heating_k_day",
        ]:
            cal = wide.loc[(month, regime), (metric, "caliop_constrained")]
            mer = wide.loc[(month, regime), (metric, "merra2_native")]
            row[f"caliop_minus_merra2_{metric}"] = cal - mer
        delta_rows.append(row)
    return monthly.merge(pd.DataFrame(delta_rows), on=["month", "regime"], how="left")


def bootstrap_ci(values: pd.Series, rng: np.random.Generator, reps: int = 2000) -> tuple[float, float]:
    arr = values.dropna().astype(float).to_numpy()
    if len(arr) < 2:
        return np.nan, np.nan
    draws = rng.choice(arr, size=(reps, len(arr)), replace=True).mean(axis=1)
    return tuple(np.quantile(draws, [0.025, 0.975]).astype(float))


def summarize(monthly: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(20260707)
    metrics = [
        "diagnostic_surface_sw_forcing_wm2",
        "atmospheric_absorption_wm2",
        "absorption_center_altitude_km",
        "near_surface_heating_fraction_0_2km",
        "max_layer_heating_k_day",
        "caliop_minus_merra2_absorption_center_altitude_km",
        "caliop_minus_merra2_near_surface_heating_fraction_0_2km",
        "caliop_minus_merra2_max_layer_heating_k_day",
    ]
    rows = []
    for (scenario, regime), group in monthly.groupby(["scenario", "regime"]):
        for metric in metrics:
            if metric not in group:
                continue
            values = group[metric].dropna()
            low, high = bootstrap_ci(values, rng)
            rows.append(
                {
                    "scenario": scenario,
                    "regime": regime,
                    "metric": metric,
                    "n": int(values.size),
                    "mean": float(values.mean()) if values.size else np.nan,
                    "median": float(values.median()) if values.size else np.nan,
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )
    order = {regime: idx for idx, regime in enumerate(REGIME_ORDER)}
    return (
        pd.DataFrame(rows)
        .assign(_order=lambda d: d["regime"].map(order).fillna(99))
        .sort_values(["metric", "scenario", "_order"])
        .drop(columns="_order")
    )


def plot(summary: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
    regimes = [r for r in REGIME_ORDER if r in set(summary["regime"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=300, constrained_layout=True)
    for ax, metric, title, xlabel in [
        (
            axes[0],
            "caliop_minus_merra2_absorption_center_altitude_km",
            "Heating-placement correction",
            "CALIOP - MERRA-2 (km)",
        ),
        (
            axes[1],
            "caliop_minus_merra2_near_surface_heating_fraction_0_2km",
            "Near-surface heating fraction correction",
            "CALIOP - MERRA-2",
        ),
    ]:
        sub = (
            summary[
                summary["scenario"].eq("caliop_constrained")
                & summary["metric"].eq(metric)
                & summary["regime"].isin(regimes)
            ]
            .set_index("regime")
            .reindex(regimes)
        )
        y = np.arange(len(sub))
        means = sub["mean"].to_numpy(dtype=float)
        ax.barh(y, means, color="#4C78A8")
        ax.errorbar(
            means,
            y,
            xerr=[means - sub["ci95_low"].to_numpy(dtype=float), sub["ci95_high"].to_numpy(dtype=float) - means],
            fmt="none",
            ecolor="black",
            linewidth=0.8,
            capsize=2,
        )
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(sub.index)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="#DDDDDD", linewidth=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].text(-0.16, 1.04, "a", transform=axes[0].transAxes, fontsize=10, fontweight="bold")
    axes[1].text(-0.16, 1.04, "b", transform=axes[1].transAxes, fontsize=10, fontweight="bold")
    fig.savefig(FIGURE_OUT, bbox_inches="tight")
    fig.savefig(FIGURE_PDF_OUT, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    monthly = make_monthly()
    summary = summarize(monthly)
    monthly.to_csv(MONTHLY_OUT, index=False)
    summary.to_csv(SUMMARY_OUT, index=False)
    plot(summary)

    assert monthly["scenario"].nunique() == 2
    assert monthly["month"].nunique() >= 150
    assert summary["metric"].str.contains("caliop_minus_merra2").any()
    assert FIGURE_OUT.exists() and FIGURE_OUT.stat().st_size > 0
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
