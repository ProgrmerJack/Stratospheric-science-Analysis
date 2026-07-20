from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

BASE_DIR = Path(__file__).resolve().parents[2]
TABLE_DIR = BASE_DIR / "outputs" / "tables"
REGIME_PATH = TABLE_DIR / "regimes" / "aerosol_regime_monthly.csv"
VALIDATION_DIR = TABLE_DIR / "validation"
CHART_DIR = BASE_DIR / "outputs" / "charts"
MERRA3D_PATH = BASE_DIR / "Data" / "merra2" / "vertical" / "merra2_3d_dust_profiles_monthly.csv"

MONTHLY_OUT = VALIDATION_DIR / "caliop_vertical_regime_monthly.csv"
SUMMARY_OUT = VALIDATION_DIR / "caliop_vertical_regime_summary.csv"
TESTS_OUT = VALIDATION_DIR / "caliop_vertical_stability_tests.csv"
BIAS_SUMMARY_OUT = VALIDATION_DIR / "caliop_merra2_vertical_bias_summary.csv"
FIGURE_OUT = CHART_DIR / "caliop_vertical_regime_diagnostics.png"
FIGURE_PDF_OUT = CHART_DIR / "caliop_vertical_regime_diagnostics.pdf"

REGIME_ORDER = [
    "Fine-mode stagnation",
    "Coarse dust transport",
    "Mixed stagnation-dust",
    "Transition",
    "Weak/background",
]
REGIME_COLORS = {
    "Fine-mode stagnation": "#3f6fa6",
    "Coarse dust transport": "#b67a32",
    "Mixed stagnation-dust": "#7b4f9e",
    "Transition": "#5b8f5a",
    "Weak/background": "#b9c2c9",
}
LAYERS = [
    ("0_2km", 0.0, 2.0, 1.0),
    ("2_5km", 2.0, 5.0, 3.5),
    ("5_10km", 5.0, 10.0, 7.5),
    ("10_15km", 10.0, 15.0, 12.5),
]
AEROSOL_TYPES = {
    "dust": ["regional_dust_detection_fraction"],
    "polluted_dust": ["regional_polluted_dust_detection_fraction"],
    "dust_plus_polluted_dust": [
        "regional_dust_detection_fraction",
        "regional_polluted_dust_detection_fraction",
    ],
}


def season(month: int) -> str:
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


def bin_values(row: pd.Series, prefixes: list[str]) -> np.ndarray:
    values: list[float] = []
    for label, *_ in LAYERS:
        total = 0.0
        found = False
        for prefix in prefixes:
            column = f"{prefix}_{label}"
            value = row.get(column)
            if pd.notna(value):
                total += float(value)
                found = True
        values.append(total if found else np.nan)
    return np.asarray(values, dtype=float)


def fraction_above_threshold(lower: float, upper: float, threshold: float) -> float:
    if not np.isfinite(threshold):
        return np.nan
    if threshold <= lower:
        return 1.0
    if threshold >= upper:
        return 0.0
    return (upper - threshold) / (upper - lower)


def profile_metrics(row: pd.Series, aerosol_type: str, prefixes: list[str]) -> dict[str, float]:
    raw = bin_values(row, prefixes)
    valid = np.isfinite(raw)
    if valid.sum() == 0 or np.nansum(raw) <= 0:
        return {
            f"{aerosol_type}_raw_detection_sum": np.nan,
            f"{aerosol_type}_center_altitude_km": np.nan,
            f"{aerosol_type}_near_surface_fraction_0_2km": np.nan,
            f"{aerosol_type}_free_troposphere_fraction_2_5km": np.nan,
            f"{aerosol_type}_elevated_fraction_gt_5km": np.nan,
            f"{aerosol_type}_above_blh_fraction": np.nan,
            **{f"{aerosol_type}_normalized_fraction_{label}": np.nan for label, *_ in LAYERS},
        }

    raw = np.where(valid, raw, 0.0)
    normalized = raw / raw.sum()
    centers = np.asarray([center for *_, center in LAYERS], dtype=float)
    blh_km = row.get("era5_dushanbe_blh_m")
    if pd.isna(blh_km):
        blh_km = row.get("era5_blh_m")
    blh_km = float(blh_km) / 1000.0 if pd.notna(blh_km) else np.nan
    above = []
    for _, lower, upper, _ in LAYERS:
        above.append(fraction_above_threshold(lower, upper, blh_km))
    above_arr = np.asarray(above, dtype=float)
    above_blh = float(np.nansum(normalized * above_arr)) if np.isfinite(above_arr).any() else np.nan

    out = {
        f"{aerosol_type}_raw_detection_sum": float(raw.sum()),
        f"{aerosol_type}_center_altitude_km": float(np.sum(normalized * centers)),
        f"{aerosol_type}_near_surface_fraction_0_2km": float(normalized[0]),
        f"{aerosol_type}_free_troposphere_fraction_2_5km": float(normalized[1]),
        f"{aerosol_type}_elevated_fraction_gt_5km": float(normalized[2] + normalized[3]),
        f"{aerosol_type}_above_blh_fraction": above_blh,
    }
    for idx, (label, *_rest) in enumerate(LAYERS):
        out[f"{aerosol_type}_normalized_fraction_{label}"] = float(normalized[idx])
    return out


def add_vertical_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    date = pd.to_datetime(out["month"])
    out["year"] = date.dt.year
    out["calendar_month"] = date.dt.month
    if "season" not in out:
        out["season"] = out["calendar_month"].map(season)
    rows = []
    for _, row in out.iterrows():
        metrics = {}
        for aerosol_type, prefixes in AEROSOL_TYPES.items():
            metrics.update(profile_metrics(row, aerosol_type, prefixes))
        rows.append(metrics)
    metrics_df = pd.DataFrame(rows, index=out.index)
    return pd.concat([out, metrics_df], axis=1)


def add_merra2_vertical_comparison(monthly: pd.DataFrame) -> pd.DataFrame:
    if not MERRA3D_PATH.exists():
        return monthly
    merra = pd.read_csv(MERRA3D_PATH)
    merra = merra[merra["scope"].eq("regional")].copy()
    keep = [
        "month",
        "dust_column_burden_kg_m2",
        "dust_burden_0_15km_kg_m2",
        "dust_center_altitude_km",
        "dust_fraction_0_15km",
        "dust_fraction_0_15norm_0_2km",
        "dust_fraction_0_15norm_2_5km",
        "dust_fraction_0_15norm_5_10km",
        "dust_fraction_0_15norm_10_15km",
    ]
    merra = merra[[column for column in keep if column in merra.columns]].rename(
        columns={column: f"merra2_3d_{column}" for column in keep if column != "month"}
    )
    out = monthly.merge(merra, on="month", how="left")
    caliop_cols = [f"dust_plus_polluted_dust_normalized_fraction_{label}" for label, *_ in LAYERS]
    merra_cols = [
        "merra2_3d_dust_fraction_0_15norm_0_2km",
        "merra2_3d_dust_fraction_0_15norm_2_5km",
        "merra2_3d_dust_fraction_0_15norm_5_10km",
        "merra2_3d_dust_fraction_0_15norm_10_15km",
    ]
    if all(column in out for column in merra_cols):
        caliop = out[caliop_cols].astype(float).to_numpy()
        model = out[merra_cols].astype(float).to_numpy()
        out["merra2_3d_caliop_vertical_overlap_score"] = np.nansum(np.minimum(caliop, model), axis=1)
        out.loc[np.isnan(caliop).all(axis=1) | np.isnan(model).all(axis=1), "merra2_3d_caliop_vertical_overlap_score"] = np.nan

        blh_km = out["era5_dushanbe_blh_m"].fillna(out.get("era5_blh_m")) / 1000.0
        above_values = []
        for idx, row in out.iterrows():
            profile = row[merra_cols].astype(float).to_numpy()
            if not np.isfinite(profile).any():
                above_values.append(np.nan)
                continue
            above = np.asarray(
                [fraction_above_threshold(lower, upper, float(blh_km.loc[idx])) for _, lower, upper, _ in LAYERS],
                dtype=float,
            )
            above_values.append(float(np.nansum(profile * above)))
        out["merra2_3d_dust_above_blh_fraction_0_15norm"] = above_values

    if "merra2_3d_dust_center_altitude_km" in out:
        out["merra2_3d_minus_caliop_center_altitude_bias_km"] = (
            out["merra2_3d_dust_center_altitude_km"] - out["dust_plus_polluted_dust_center_altitude_km"]
        )
    if "merra2_3d_dust_fraction_0_15norm_0_2km" in out:
        out["merra2_3d_minus_caliop_near_surface_fraction_bias"] = (
            out["merra2_3d_dust_fraction_0_15norm_0_2km"]
            - out["dust_plus_polluted_dust_near_surface_fraction_0_2km"]
        )
    if "merra2_3d_dust_above_blh_fraction_0_15norm" in out:
        out["merra2_3d_minus_caliop_above_blh_fraction_bias"] = (
            out["merra2_3d_dust_above_blh_fraction_0_15norm"]
            - out["dust_plus_polluted_dust_above_blh_fraction"]
        )
    return out


def bootstrap_ci(values: pd.Series, rng: np.random.Generator, reps: int = 2000) -> tuple[float, float]:
    arr = values.dropna().astype(float).to_numpy()
    if len(arr) < 2:
        return np.nan, np.nan
    draws = rng.choice(arr, size=(reps, len(arr)), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def summarize(monthly: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(20260707)
    metrics = [
        "center_altitude_km",
        "near_surface_fraction_0_2km",
        "free_troposphere_fraction_2_5km",
        "elevated_fraction_gt_5km",
        "above_blh_fraction",
    ]
    rows = []
    for aerosol_type in AEROSOL_TYPES:
        for regime, group in monthly.groupby("regime", dropna=False):
            for metric in metrics:
                column = f"{aerosol_type}_{metric}"
                values = group[column].dropna().astype(float)
                low, high = bootstrap_ci(values, rng)
                rows.append(
                    {
                        "aerosol_type": aerosol_type,
                        "regime": regime,
                        "metric": metric,
                        "n": int(values.size),
                        "mean": float(values.mean()) if values.size else np.nan,
                        "median": float(values.median()) if values.size else np.nan,
                        "ci95_low": low,
                        "ci95_high": high,
                    }
                )
    order = {name: idx for idx, name in enumerate(REGIME_ORDER)}
    return (
        pd.DataFrame(rows)
        .assign(_order=lambda d: d["regime"].map(order).fillna(99))
        .sort_values(["aerosol_type", "metric", "_order"])
        .drop(columns="_order")
    )


def bias_summary(monthly: pd.DataFrame) -> pd.DataFrame:
    if "merra2_3d_caliop_vertical_overlap_score" not in monthly:
        return pd.DataFrame(columns=["regime", "metric", "n", "mean", "median", "ci95_low", "ci95_high"])
    rng = np.random.default_rng(20260707)
    metrics = [
        "merra2_3d_caliop_vertical_overlap_score",
        "merra2_3d_minus_caliop_center_altitude_bias_km",
        "merra2_3d_minus_caliop_near_surface_fraction_bias",
        "merra2_3d_minus_caliop_above_blh_fraction_bias",
    ]
    rows = []
    for regime, group in monthly.groupby("regime", dropna=False):
        for metric in metrics:
            if metric not in group:
                continue
            values = group[metric].dropna().astype(float)
            low, high = bootstrap_ci(values, rng)
            rows.append(
                {
                    "regime": regime,
                    "metric": metric,
                    "n": int(values.size),
                    "mean": float(values.mean()) if values.size else np.nan,
                    "median": float(values.median()) if values.size else np.nan,
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )
    order = {name: idx for idx, name in enumerate(REGIME_ORDER)}
    return (
        pd.DataFrame(rows)
        .assign(_order=lambda d: d["regime"].map(order).fillna(99))
        .sort_values(["metric", "_order"])
        .drop(columns="_order")
    )


def month_anomaly(df: pd.DataFrame, column: str) -> pd.Series:
    return df[column] - df.groupby("calendar_month")[column].transform("mean")


def fit_hac(df: pd.DataFrame, y_col: str, predictors: list[str], label: str) -> dict[str, float | str | int]:
    cols = [y_col, *predictors]
    sub = df.dropna(subset=cols).copy()
    if len(sub) < max(24, len(predictors) + 6):
        return {
            "metric": y_col,
            "model": label,
            "n": len(sub),
            "adj_r2": np.nan,
            "aic": np.nan,
            "theta_gradient_anom_coef": np.nan,
            "theta_gradient_anom_p_hac12": np.nan,
            "blh_anom_coef": np.nan,
            "blh_anom_p_hac12": np.nan,
        }
    x = sm.add_constant(sub[predictors].astype(float), has_constant="add")
    y = sub[y_col].astype(float)
    fit = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
    return {
        "metric": y_col,
        "model": label,
        "n": int(len(sub)),
        "adj_r2": float(fit.rsquared_adj),
        "aic": float(fit.aic),
        "theta_gradient_anom_coef": float(fit.params.get("theta_gradient_anom", np.nan)),
        "theta_gradient_anom_p_hac12": float(fit.pvalues.get("theta_gradient_anom", np.nan)),
        "blh_anom_coef": float(fit.params.get("blh_anom", np.nan)),
        "blh_anom_p_hac12": float(fit.pvalues.get("blh_anom", np.nan)),
    }


def stability_tests(monthly: pd.DataFrame) -> pd.DataFrame:
    df = monthly.copy()
    base_predictors = {
        "theta_gradient_anom": "theta_gradient_med",
        "blh_anom": "era5_dushanbe_blh_m",
        "wind10_anom": "era5_dushanbe_wind10_ms",
        "precip_anom": "era5_dushanbe_total_precipitation_m",
        "dust_aod_anom": "regional_dust_aod",
        "polluted_dust_aod_anom": "regional_polluted_dust_aod",
    }
    for out_col, source_col in base_predictors.items():
        if source_col in df:
            df[out_col] = month_anomaly(df, source_col)
    metrics = [
        "dust_plus_polluted_dust_center_altitude_km",
        "dust_plus_polluted_dust_near_surface_fraction_0_2km",
        "dust_plus_polluted_dust_above_blh_fraction",
    ]
    for metric in metrics:
        df[f"{metric}_anom"] = month_anomaly(df, metric)
    rows = []
    for metric in metrics:
        y_col = f"{metric}_anom"
        rows.append(fit_hac(df, y_col, ["dust_aod_anom", "polluted_dust_aod_anom"], "aerosol_aod_only"))
        rows.append(
            fit_hac(
                df,
                y_col,
                ["theta_gradient_anom", "blh_anom", "wind10_anom", "precip_anom"],
                "meteorology_only",
            )
        )
        # Non-circular control: for the BLH-relative outcome, ERA5 BLH appears in BOTH
        # the response and the predictors. This model drops BLH so the meteorological
        # skill for the above-BLH fraction cannot be a mechanical BLH-in-outcome
        # artefact; for the BLH-independent outcomes (centre altitude, near-surface
        # fraction) it simply isolates the non-BLH meteorological contribution.
        rows.append(
            fit_hac(
                df,
                y_col,
                ["theta_gradient_anom", "wind10_anom", "precip_anom"],
                "meteorology_no_blh",
            )
        )
        rows.append(
            fit_hac(
                df,
                y_col,
                [
                    "theta_gradient_anom",
                    "blh_anom",
                    "wind10_anom",
                    "precip_anom",
                    "dust_aod_anom",
                    "polluted_dust_aod_anom",
                ],
                "meteorology_plus_aod",
            )
        )
    return pd.DataFrame(rows)


def plot(monthly: pd.DataFrame, summary: pd.DataFrame, tests: pd.DataFrame) -> None:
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
    regimes = [r for r in REGIME_ORDER if r in monthly["regime"].dropna().unique()]
    x = np.arange(len(regimes))
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.8), dpi=300, constrained_layout=True)
    axes = axes.ravel()

    bin_cols = [f"dust_plus_polluted_dust_normalized_fraction_{label}" for label, *_ in LAYERS]
    bin_labels = ["0-2 km", "2-5 km", "5-10 km", "10-15 km"]
    bin_colors = ["#4C78A8", "#F58518", "#72B7B2", "#9D755D"]
    bottom = np.zeros(len(regimes))
    for col, label, color in zip(bin_cols, bin_labels, bin_colors):
        values = monthly.groupby("regime")[col].mean().reindex(regimes).to_numpy(dtype=float)
        axes[0].bar(x, values, bottom=bottom, color=color, label=label)
        bottom += np.nan_to_num(values)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(regimes, rotation=30, ha="right")
    axes[0].set_ylabel("Normalized occurrence fraction")
    axes[0].set_title("CALIOP dust + polluted-dust vertical occurrence")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)

    merra_cols = [
        "merra2_3d_dust_fraction_0_15norm_0_2km",
        "merra2_3d_dust_fraction_0_15norm_2_5km",
        "merra2_3d_dust_fraction_0_15norm_5_10km",
        "merra2_3d_dust_fraction_0_15norm_10_15km",
    ]
    if all(col in monthly for col in merra_cols):
        bottom = np.zeros(len(regimes))
        for col, label, color in zip(merra_cols, bin_labels, bin_colors):
            values = monthly.groupby("regime")[col].mean().reindex(regimes).to_numpy(dtype=float)
            axes[1].bar(x, values, bottom=bottom, color=color, label=label)
            bottom += np.nan_to_num(values)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(regimes, rotation=30, ha="right")
        axes[1].set_ylabel("Normalized burden fraction")
        axes[1].set_title("MERRA-2 3D dust vertical burden")

        rng = np.random.default_rng(20260707)
        means, low, high = [], [], []
        for regime in regimes:
            values = monthly.loc[monthly["regime"].eq(regime), "merra2_3d_minus_caliop_center_altitude_bias_km"]
            means.append(float(values.mean()))
            ci_low, ci_high = bootstrap_ci(values, rng)
            low.append(ci_low)
            high.append(ci_high)
        means_arr = np.asarray(means, dtype=float)
        axes[2].bar(x, means_arr, color=[REGIME_COLORS[r] for r in regimes])
        axes[2].errorbar(
            x,
            means_arr,
            yerr=[means_arr - np.asarray(low, dtype=float), np.asarray(high, dtype=float) - means_arr],
            fmt="none",
            ecolor="black",
            linewidth=0.8,
            capsize=2,
        )
        axes[2].axhline(0, color="black", linewidth=0.7)
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(regimes, rotation=30, ha="right")
        axes[2].set_ylabel("Bias (km)")
        axes[2].set_title("MERRA-2 minus CALIOP layer height")
    else:
        for ax_idx, metric, title, ylabel in [
            (1, "center_altitude_km", "Occurrence-weighted layer height", "Altitude (km)"),
            (2, "above_blh_fraction", "Fraction above ERA5 Dushanbe BLH", "Fraction"),
        ]:
            sub = summary[
                summary["aerosol_type"].eq("dust_plus_polluted_dust")
                & summary["metric"].eq(metric)
                & summary["regime"].isin(regimes)
            ].set_index("regime").reindex(regimes)
            means = sub["mean"].to_numpy(dtype=float)
            err_low = means - sub["ci95_low"].to_numpy(dtype=float)
            err_high = sub["ci95_high"].to_numpy(dtype=float) - means
            axes[ax_idx].bar(x, means, color=[REGIME_COLORS[r] for r in regimes])
            axes[ax_idx].errorbar(x, means, yerr=[err_low, err_high], fmt="none", ecolor="black", linewidth=0.8, capsize=2)
            axes[ax_idx].set_xticks(x)
            axes[ax_idx].set_xticklabels(regimes, rotation=30, ha="right")
            axes[ax_idx].set_ylabel(ylabel)
            axes[ax_idx].set_title(title)

    r2 = tests.pivot(index="metric", columns="model", values="adj_r2")
    # Foreground only the two predictor-independent (valid) outcomes. The
    # boundary-layer-relative outcome is a circular specification (boundary-layer
    # height enters both the response and the predictors) and is documented in
    # SI Table S11 rather than shown here, so the figure cannot be misread.
    display_metrics = [
        "dust_plus_polluted_dust_center_altitude_km_anom",
        "dust_plus_polluted_dust_near_surface_fraction_0_2km_anom",
    ]
    labels = ["Layer height", "0-2 km share"]
    model_order = ["aerosol_aod_only", "meteorology_only", "meteorology_plus_aod"]
    model_labels = ["AOD", "Met", "Met + AOD"]
    width = 0.24
    for idx, model in enumerate(model_order):
        values = r2.reindex(display_metrics)[model].to_numpy(dtype=float)
        axes[3].bar(np.arange(len(labels)) + (idx - 1) * width, values, width=width, label=model_labels[idx])
    axes[3].axhline(0, color="black", linewidth=0.6)
    axes[3].set_xticks(np.arange(len(labels)))
    axes[3].set_xticklabels(labels, rotation=20, ha="right")
    axes[3].set_ylabel("Adjusted R2")
    axes[3].set_ylim(-0.05, 0.15)
    axes[3].set_title("Monthly-anomaly vertical predictability (both $\\approx$0)")
    axes[3].legend(frameon=False, fontsize=7)

    for idx, ax in enumerate(axes):
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(-0.14, 1.04, chr(97 + idx), transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.savefig(FIGURE_OUT, bbox_inches="tight")
    fig.savefig(FIGURE_PDF_OUT, bbox_inches="tight")
    plt.close(fig)


def self_check(monthly: pd.DataFrame, summary: pd.DataFrame, tests: pd.DataFrame) -> None:
    assert len(monthly) >= 150, "expected CALIOP-overlap monthly diagnostics"
    assert monthly["dust_plus_polluted_dust_center_altitude_km"].notna().sum() >= 100
    assert summary["n"].max() >= 20
    assert tests["adj_r2"].notna().any()
    for path in (MONTHLY_OUT, SUMMARY_OUT, TESTS_OUT, FIGURE_OUT, FIGURE_PDF_OUT):
        assert path.exists() and path.stat().st_size > 0, f"missing {path}"


def main() -> None:
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    regimes = pd.read_csv(REGIME_PATH)
    monthly = add_merra2_vertical_comparison(add_vertical_metrics(regimes))
    monthly.to_csv(MONTHLY_OUT, index=False)
    summary = summarize(monthly)
    summary.to_csv(SUMMARY_OUT, index=False)
    model_bias = bias_summary(monthly)
    model_bias.to_csv(BIAS_SUMMARY_OUT, index=False)
    tests = stability_tests(monthly)
    tests.to_csv(TESTS_OUT, index=False)
    plot(monthly, summary, tests)
    self_check(monthly, summary, tests)
    print(summary.query("aerosol_type == 'dust_plus_polluted_dust' and metric == 'center_altitude_km'").to_string(index=False))
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
