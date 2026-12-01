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
# Radiosonde parcel-method mixed-layer tops (process_near_space.radiosonde_mixed_layer_monthly).
RADIOSONDE_BL_PATH = TABLE_DIR / "ingest" / "igra_mixed_layer_monthly.csv"

MONTHLY_OUT = VALIDATION_DIR / "caliop_vertical_regime_monthly.csv"
SUMMARY_OUT = VALIDATION_DIR / "caliop_vertical_regime_summary.csv"
TESTS_OUT = VALIDATION_DIR / "caliop_vertical_stability_tests.csv"
BIAS_SUMMARY_OUT = VALIDATION_DIR / "caliop_merra2_vertical_bias_summary.csv"
SEASON_REGIME_OUT = VALIDATION_DIR / "vertical_season_regime_information.csv"
PROCESS_CLIMATOLOGY_OUT = VALIDATION_DIR / "seasonal_process_climatology.csv"
PROCESS_ANOMALY_OUT = VALIDATION_DIR / "seasonal_process_anomaly_correlations.csv"
DEPOSITION_PATH = BASE_DIR / "Data" / "merra2" / "deposition" / "merra2_deposition_monthly_2010_2025.csv"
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
# The CALIOP V5 L3 altitude grid stops at 12.05 km, so the nominal 10-15 km bin is
# only populated to 12.05 km. Midpoints of the populated ranges give a sensitivity
# test on the top-bin weight; the nominal midpoints above stay the published index
# because MERRA-2 is passed through the same weights for like-for-like comparison.
POPULATED_TOP_KM = 12.05
POPULATED_CENTERS = [1.0, 3.5, 7.5, 0.5 * (10.0 + POPULATED_TOP_KM)]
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
            f"{aerosol_type}_center_altitude_km_populated_top": np.nan,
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
        f"{aerosol_type}_center_altitude_km_populated_top": float(
            np.sum(normalized * np.asarray(POPULATED_CENTERS, dtype=float))
        ),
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
    """Join terrain-resolved MERRA-2 dust metrics and compare them with CALIOP like for like.

    Profile-shape comparisons use the same four AMSL bins as CALIOP (0-2, 2-5, 5-10 and
    10 km to the 12 km CALIOP top) and the same normalised-bin index; the physical MERRA-2
    mass centroids are reported separately above sea level and above ground.
    """
    if not MERRA3D_PATH.exists():
        return monthly
    merra = pd.read_csv(MERRA3D_PATH)
    merra = merra[merra["scope"].eq("regional")].copy()
    renames = {f"dust_fraction_amsl_norm_{label}": f"merra2_3d_dust_fraction_0_15norm_{label}" for label, *_ in LAYERS}
    keep = ["dust_column_burden_kg_m2", "dust_burden_support_kg_m2", "dust_center_altitude_amsl_km",
            "dust_center_altitude_agl_km", "dust_fraction_agl_0_2km", "dust_bin_index_center_amsl_km",
            "dust_fraction_above_collocated_blh", "dust_fraction_above_regional_blh",
            "dust_fraction_above_dushanbe_blh", "domain_mean_terrain_km"]
    renames.update({column: f"merra2_3d_{column}" for column in keep})
    merra = merra[["month", *renames]].rename(columns=renames)
    out = monthly.merge(merra, on="month", how="left")
    caliop_cols = [f"dust_plus_polluted_dust_normalized_fraction_{label}" for label, *_ in LAYERS]
    merra_cols = [f"merra2_3d_dust_fraction_0_15norm_{label}" for label, *_ in LAYERS]
    caliop = out[caliop_cols].astype(float).to_numpy()
    model = out[merra_cols].astype(float).to_numpy()
    out["merra2_3d_caliop_vertical_overlap_score"] = np.nansum(np.minimum(caliop, model), axis=1)
    out.loc[np.isnan(caliop).all(axis=1) | np.isnan(model).all(axis=1), "merra2_3d_caliop_vertical_overlap_score"] = np.nan
    blh_km = out["era5_dushanbe_blh_m"].fillna(out.get("era5_blh_m")) / 1000.0
    above_values = []
    for idx, row in out.iterrows():
        profile = row[merra_cols].astype(float).to_numpy()
        if not np.isfinite(profile).any() or not np.isfinite(blh_km.loc[idx]):
            above_values.append(np.nan)
            continue
        above = np.asarray([fraction_above_threshold(lower, upper, float(blh_km.loc[idx])) for _, lower, upper, _ in LAYERS])
        above_values.append(float(np.nansum(profile * above)))
    # Same normalised-bin formula and threshold as the published CALIOP above-BLH metric.
    out["merra2_3d_dust_above_blh_fraction_0_15norm"] = above_values
    out["merra2_3d_minus_caliop_center_altitude_bias_km"] = (
        out["merra2_3d_dust_bin_index_center_amsl_km"] - out["dust_plus_polluted_dust_center_altitude_km"])
    out["merra2_3d_minus_caliop_near_surface_fraction_bias"] = (
        out["merra2_3d_dust_fraction_0_15norm_0_2km"] - out["dust_plus_polluted_dust_near_surface_fraction_0_2km"])
    out["merra2_3d_minus_caliop_above_blh_fraction_bias"] = (
        out["merra2_3d_dust_above_blh_fraction_0_15norm"] - out["dust_plus_polluted_dust_above_blh_fraction"])
    return out


def add_blh_reference_variants(monthly: pd.DataFrame) -> pd.DataFrame:
    """CALIOP above-BLH fractions with the BLH (a height above ground) placed above sea level.

    The published metric compares ERA5 Dushanbe BLH directly with the AMSL CALIOP bins. The
    variants add a surface height: the AERONET Dushanbe site elevation for Dushanbe BLH, and the
    area-mean MERRA-2 model terrain of the domain for the domain-mean ERA5 BLH. The top bin is
    closed at the 12 km CALIOP data top rather than its nominal 15 km.
    """
    out = monthly.copy()
    columns = [f"dust_plus_polluted_dust_normalized_fraction_{label}" for label, *_ in LAYERS]
    edges = [(lower, min(upper, 12.0)) for _, lower, upper, _ in LAYERS]
    variants = {
        "dust_plus_polluted_dust_above_dushanbe_blh_amsl_fraction":
            out["Elevation(meters)"].median() / 1000.0 + out["era5_dushanbe_blh_m"] / 1000.0,
        "dust_plus_polluted_dust_above_regional_blh_amsl_fraction":
            out.get("merra2_3d_domain_mean_terrain_km", np.nan) + out["era5_blh_m"] / 1000.0,
    }
    # Radiosonde reference: station elevation plus parcel-method mixed-layer height, median over
    # the index stations (00/12 UTC mean, and 12 UTC alone as a sensitivity).
    if "radiosonde_bl_top_amsl_km" in out:
        variants["dust_plus_polluted_dust_above_radiosonde_bl_amsl_fraction"] = out["radiosonde_bl_top_amsl_km"]
        variants["dust_plus_polluted_dust_above_radiosonde_bl_12utc_amsl_fraction"] = out["radiosonde_bl_top_amsl_km_12utc"]
    for name, threshold in variants.items():
        values = []
        for idx, row in out.iterrows():
            profile = row[columns].astype(float).to_numpy()
            level = float(threshold.loc[idx]) if np.ndim(threshold) else float(threshold)
            if not np.isfinite(profile).any() or not np.isfinite(level):
                values.append(np.nan)
                continue
            values.append(float(np.nansum(profile * [fraction_above_threshold(lo, hi, level) for lo, hi in edges])))
        out[name] = values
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

    def collect(metric_names: list[str], generator: np.random.Generator) -> None:
        for aerosol_type in AEROSOL_TYPES:
            for regime, group in monthly.groupby("regime", dropna=False):
                for metric in metric_names:
                    column = f"{aerosol_type}_{metric}"
                    values = group[column].dropna().astype(float)
                    low, high = bootstrap_ci(values, generator)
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

    collect(metrics, rng)
    # Separate stream so that adding this sensitivity metric leaves the intervals of the
    # reported metrics above bit-identical.
    collect(["center_altitude_km_populated_top"], np.random.default_rng(20260922))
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
        "merra2_3d_dust_center_altitude_amsl_km",
        "merra2_3d_dust_center_altitude_agl_km",
        "merra2_3d_dust_fraction_agl_0_2km",
        "merra2_3d_dust_fraction_0_15norm_0_2km",
        "merra2_3d_dust_bin_index_center_amsl_km",
        "merra2_3d_dust_fraction_above_collocated_blh",
        "merra2_3d_dust_fraction_above_regional_blh",
        "dust_plus_polluted_dust_above_dushanbe_blh_amsl_fraction",
        "dust_plus_polluted_dust_above_regional_blh_amsl_fraction",
    ]
    rows = []
    # Identical months for both products: those with a CALIOP profile.
    sample = monthly[monthly["dust_plus_polluted_dust_center_altitude_km"].notna()]
    for regime, group in sample.groupby("regime", dropna=False):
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
    # Radiosonde-referenced fractions use their own generator so the intervals above stay bit-identical.
    radiosonde_rng = np.random.default_rng(20260923)
    for regime, group in sample.groupby("regime", dropna=False):
        for metric in ["dust_plus_polluted_dust_above_radiosonde_bl_amsl_fraction",
                       "dust_plus_polluted_dust_above_radiosonde_bl_12utc_amsl_fraction"]:
            if metric not in group:
                continue
            values = group[metric].dropna().astype(float)
            low, high = bootstrap_ci(values, radiosonde_rng)
            rows.append({"regime": regime, "metric": metric, "n": int(values.size),
                         "mean": float(values.mean()) if values.size else np.nan,
                         "median": float(values.median()) if values.size else np.nan,
                         "ci95_low": low, "ci95_high": high})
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
            "joint_wald_p_hac12": np.nan,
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
        # Joint HAC(12) Wald test that all predictor coefficients are zero.
        "joint_wald_p_hac12": float(fit.wald_test(np.eye(len(fit.params))[1:], scalar=True).pvalue),
    }


OUTCOMES = {
    # outcome column: (label, BLH anomaly column entering the outcome definition or None)
    "dust_plus_polluted_dust_center_altitude_km": ("CALIOP occurrence index centre (AMSL)", None),
    "dust_plus_polluted_dust_near_surface_fraction_0_2km": ("CALIOP 0-2 km AMSL occurrence fraction", None),
    "dust_plus_polluted_dust_above_blh_fraction": ("CALIOP above Dushanbe BLH (published)", "blh_anom"),
    "dust_plus_polluted_dust_above_dushanbe_blh_amsl_fraction": ("CALIOP above Dushanbe BLH + site elevation", "blh_anom"),
    "dust_plus_polluted_dust_above_regional_blh_amsl_fraction": ("CALIOP above domain-mean BLH + mean terrain", "regional_blh_anom"),
    "dust_plus_polluted_dust_above_radiosonde_bl_amsl_fraction": ("CALIOP above radiosonde mixed layer (00/12 UTC)", "radiosonde_blh_anom"),
    "dust_plus_polluted_dust_above_radiosonde_bl_12utc_amsl_fraction": ("CALIOP above radiosonde mixed layer (12 UTC)", "radiosonde_blh_12utc_anom"),
    "merra2_3d_dust_center_altitude_amsl_km": ("MERRA-2 mass centroid (AMSL)", None),
    "merra2_3d_dust_center_altitude_agl_km": ("MERRA-2 mass centroid (AGL)", None),
    "merra2_3d_dust_fraction_agl_0_2km": ("MERRA-2 0-2 km AGL mass fraction", None),
    "merra2_3d_dust_fraction_above_collocated_blh": ("MERRA-2 mass above collocated BLH", "regional_blh_anom"),
}


def stability_tests(monthly: pd.DataFrame) -> pd.DataFrame:
    """HAC(12) anomaly regressions of vertical outcomes on aerosol and meteorological anomalies.

    Rows use the months with a CALIOP profile. 'dushanbe' predictors reproduce the published design;
    'regional' predictors use domain-mean ERA5 BLH, 10 m wind and precipitation.
    """
    df = monthly.copy()
    sources = {
        "theta_gradient_anom": "theta_gradient_med",
        "blh_anom": "era5_dushanbe_blh_m",
        "wind10_anom": "era5_dushanbe_wind10_ms",
        "precip_anom": "era5_dushanbe_total_precipitation_m",
        "regional_blh_anom": "era5_blh_m",
        "regional_wind10_anom": "era5_wind10_ms",
        "regional_precip_anom": "era5_total_precipitation_m",
        "radiosonde_blh_anom": "radiosonde_mixed_layer_agl_m",
        "radiosonde_blh_12utc_anom": "radiosonde_mixed_layer_agl_m_12utc",
        "dust_aod_anom": "regional_dust_aod",
        "polluted_dust_aod_anom": "regional_polluted_dust_aod",
    }
    for out_col, source_col in sources.items():
        if source_col in df:
            df[out_col] = month_anomaly(df, source_col)
    met = {"dushanbe": ["blh_anom", "wind10_anom", "precip_anom"],
           "regional": ["regional_blh_anom", "regional_wind10_anom", "regional_precip_anom"]}
    rows = []
    caliop_months = df["dust_plus_polluted_dust_center_altitude_km"].notna()
    for metric, (label, _) in OUTCOMES.items():
        if metric not in df or df[metric].notna().sum() < 24:
            continue
        df[f"{metric}_anom"] = month_anomaly(df, metric)
        y_col = f"{metric}_anom"
        # Anomalies use all available months (as published); fits use the CALIOP months only,
        # so every outcome is evaluated on identical rows.
        df.loc[~caliop_months, y_col] = np.nan
        aod = ["dust_aod_anom", "polluted_dust_aod_anom"]
        scopes = dict(met)
        if "radiosonde" in metric:
            # Circularity test on the radiosonde reference: its own mixed-layer height as the BLH predictor.
            scopes["radiosonde"] = [OUTCOMES[metric][1], "regional_wind10_anom", "regional_precip_anom"]
        for scope, (blh, wind, precip) in scopes.items():
            specs = [("aerosol_aod_only", aod),
                     ("meteorology_only", ["theta_gradient_anom", blh, wind, precip]),
                     ("meteorology_no_blh", ["theta_gradient_anom", wind, precip]),
                     ("meteorology_plus_aod", ["theta_gradient_anom", blh, wind, precip, *aod])]
            # fit_hac reports the coefficient of the column named blh_anom.
            frame = df if blh == "blh_anom" else df.drop(columns="blh_anom").rename(columns={blh: "blh_anom"})
            for name, predictors in specs:
                if scope == "regional" and name == "aerosol_aod_only":
                    continue
                result = fit_hac(frame, y_col, ["blh_anom" if p == blh else p for p in predictors], name)
                rows.append({"outcome_label": label, "met_scope": scope, **result})
    return pd.DataFrame(rows)


def regime_permutation_p(y: np.ndarray, seasonal: np.ndarray, regime: np.ndarray, reps: int = 2000, seed: int = 20260922) -> float:
    """P for the regime SSR reduction when regime labels are shuffled only within each seasonal group."""
    def ssr_reduction(labels):
        base = pd.get_dummies(pd.Series(seasonal), drop_first=False).to_numpy(float)
        full = np.column_stack([base, pd.get_dummies(pd.Series(labels), drop_first=True).to_numpy(float)])
        ssr = []
        for x in (base, full):
            beta = np.linalg.lstsq(x, y, rcond=None)[0]
            ssr.append(float(np.sum((y - x @ beta) ** 2)))
        return ssr[0] - ssr[1]
    observed = ssr_reduction(regime)
    groups = [np.flatnonzero(seasonal == g) for g in np.unique(seasonal)]
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(reps):
        shuffled = regime.copy()
        for g in groups:
            shuffled[g] = regime[rng.permutation(g)]
        count += ssr_reduction(shuffled) >= observed - 1e-12
    return (count + 1) / (reps + 1)


def season_regime_information(monthly: pd.DataFrame, seed: int = 20260922, reps: int = 2000,
                              regime_col: str = "regime") -> pd.DataFrame:
    """Does the regime label explain vertical structure beyond the seasonal climatology?

    Nested OLS on identical months: seasonal fixed effects (calendar month, primary; or four
    seasons) versus the same plus regime fixed effects. Reported: adjusted R2 of both models,
    the classical nested F-test, a HAC(12) Wald test of the regime terms, leave-one-year-out
    RMSE of both models, and a year-block bootstrap interval for the RMSE reduction.
    """
    import statsmodels.formula.api as smf
    df = monthly[monthly["dust_plus_polluted_dust_center_altitude_km"].notna() & monthly[regime_col].notna()].copy()
    df = df.sort_values("month").reset_index(drop=True)
    df["regime"] = df[regime_col]
    rng = np.random.default_rng(seed)
    rows = []
    for metric, (label, _) in OUTCOMES.items():
        if metric not in df or "above" in metric:
            continue
        sub = df.dropna(subset=[metric]).rename(columns={metric: "y"})
        for seasonal in ["C(calendar_month)", "C(season)"]:
            base = smf.ols(f"y ~ {seasonal}", data=sub).fit()
            full = smf.ols(f"y ~ {seasonal} + C(regime)", data=sub).fit()
            hac = smf.ols(f"y ~ {seasonal} + C(regime)", data=sub).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
            names = [n for n in hac.params.index if n.startswith("C(regime)")]
            restriction = np.zeros((len(names), len(hac.params)))
            for i, n in enumerate(names):
                restriction[i, list(hac.params.index).index(n)] = 1.0
            wald = hac.wald_test(restriction, scalar=True)
            f_value, f_p, _ = full.compare_f_test(base)
            errors = {"base": np.full(len(sub), np.nan), "full": np.full(len(sub), np.nan)}
            for year in sorted(sub["year"].unique()):
                train, test = sub["year"] != year, sub["year"] == year
                for key, formula in [("base", f"y ~ {seasonal}"), ("full", f"y ~ {seasonal} + C(regime)")]:
                    fit = smf.ols(formula, data=sub[train]).fit()
                    errors[key][test.to_numpy()] = sub.loc[test, "y"].to_numpy() - fit.predict(sub[test]).to_numpy()
            years = sub["year"].to_numpy()
            levels = np.unique(years)
            sse = np.array([[np.sum(errors[k][years == y] ** 2) for k in ("base", "full")] for y in levels])
            counts = np.array([np.sum(years == y) for y in levels])
            draws = rng.integers(len(levels), size=(reps, len(levels)))
            boot = np.sqrt(sse[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None])
            reduction = 100 * (boot[:, 0] - boot[:, 1]) / boot[:, 0]
            rmse = np.sqrt(np.array([np.mean(errors["base"] ** 2), np.mean(errors["full"] ** 2)]))
            fine = "C(regime)[T.Fine-mode stagnation]"
            coarse = "C(regime)[T.Coarse dust transport]"
            contrast = np.zeros(len(hac.params))
            if coarse in hac.params.index:
                contrast[list(hac.params.index).index(coarse)] = 1.0
            if fine in hac.params.index:
                contrast[list(hac.params.index).index(fine)] -= 1.0
            est = float(contrast @ hac.params.to_numpy())
            se = float(np.sqrt(contrast @ hac.cov_params().to_numpy() @ contrast))
            group_col = seasonal[2:-1]
            permutation_p = regime_permutation_p(sub["y"].to_numpy(float), sub[group_col].to_numpy(),
                                                 sub["regime"].to_numpy(), seed=seed)
            rows.append({"classifier": regime_col, "outcome": metric, "outcome_label": label, "seasonal_terms": seasonal, "n": int(len(sub)),
                         "regime_levels": int(sub["regime"].nunique()),
                         "adj_r2_season_only": base.rsquared_adj, "adj_r2_season_plus_regime": full.rsquared_adj,
                         "partial_r2_regime": (base.ssr - full.ssr) / base.ssr,
                         "f_stat": f_value, "f_p": f_p, "hac12_wald_stat": float(wald.statistic), "hac12_wald_p": float(wald.pvalue),
                         "within_group_permutation_p": permutation_p,
                         "loyo_rmse_season_only": rmse[0], "loyo_rmse_season_plus_regime": rmse[1],
                         "loyo_rmse_reduction_percent": 100 * (rmse[0] - rmse[1]) / rmse[0],
                         "reduction_ci95_low": np.quantile(reduction, .025), "reduction_ci95_high": np.quantile(reduction, .975),
                         "coarse_minus_fine_adjusted": est, "coarse_minus_fine_ci95_low": est - 1.96 * se,
                         "coarse_minus_fine_ci95_high": est + 1.96 * se})
    return pd.DataFrame(rows)


PROCESS_DRIVERS = {
    "theta_gradient_med": "IGRA stability (K)",
    "era5_blh_m": "ERA5 domain-mean BLH (m)",
    "era5_wind10_ms": "ERA5 domain-mean 10 m wind (m s-1)",
    "era5_wind_700_ms": "ERA5 domain-mean 700 hPa wind (m s-1)",
    "era5_total_precipitation_m": "ERA5 domain-mean precipitation (m day-1)",
    "merra2_dust_emission_mg_m2_month": "MERRA-2 domain dust emission (mg m-2 month-1)",
    "merra2_dust_wet_deposition_mg_m2_month": "MERRA-2 domain dust wet deposition (mg m-2 month-1)",
}
PROCESS_OUTCOMES = {
    "regional_DUEXTTAU": "MERRA-2 dust AOD",
    "merra_fine_fraction": "MERRA-2 fine-species AOD fraction",
    "FineModeFraction_500nm[eta]": "Dushanbe AERONET fine-mode fraction",
    "Coarse_Mode_AOD_500nm[tau_c]": "Dushanbe AERONET coarse-mode AOD",
    "dust_plus_polluted_dust_center_altitude_km": "CALIOP occurrence centroid (AMSL, km)",
    "merra2_3d_dust_center_altitude_agl_km": "MERRA-2 dust mass centroid (AGL, km)",
    "merra2_3d_dust_fraction_agl_0_2km": "MERRA-2 0-2 km AGL dust fraction",
}


def add_process_variables(monthly: pd.DataFrame) -> pd.DataFrame:
    """MERRA-2 domain dust emission and wet deposition (kg m-2 s-1) as mg m-2 month-1."""
    deposition = pd.read_csv(DEPOSITION_PATH)[["month", "central_asia_dust_emission", "central_asia_dust_wet_deposition"]]
    seconds = pd.PeriodIndex(deposition["month"], freq="M").days_in_month * 86400.0
    deposition["merra2_dust_emission_mg_m2_month"] = deposition["central_asia_dust_emission"] * seconds * 1e6
    deposition["merra2_dust_wet_deposition_mg_m2_month"] = deposition["central_asia_dust_wet_deposition"] * seconds * 1e6
    return monthly.merge(deposition[["month", "merra2_dust_emission_mg_m2_month", "merra2_dust_wet_deposition_mg_m2_month"]],
                         on="month", how="left")


def process_diagnostics(monthly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Seasonal-cycle and monthly-anomaly coupling between candidate drivers and aerosol outcomes.

    The climatology is the calendar-month mean over 2010-07..2025-10 for each variable's available
    months. Anomaly correlations use calendar-month anomalies and the AR(1) effective sample size of
    validation_analysis.corr_stats.
    """
    from validation_analysis import corr_stats
    columns = [c for c in [*PROCESS_DRIVERS, *PROCESS_OUTCOMES] if c in monthly]
    climatology = monthly.groupby("calendar_month")[columns].agg(["mean", "count"])
    climatology.columns = [f"{c}_{stat}" for c, stat in climatology.columns]
    frame = monthly[["month", *columns]].copy()
    rows = []
    for driver in [c for c in PROCESS_DRIVERS if c in monthly]:
        for outcome in [c for c in PROCESS_OUTCOMES if c in monthly]:
            anomaly = frame[["month"]].copy()
            anomaly["x"] = month_anomaly(monthly, driver)
            anomaly["y"] = month_anomaly(monthly, outcome)
            seasonal = climatology[[f"{driver}_mean", f"{outcome}_mean"]].dropna()
            result = corr_stats(anomaly, "x", "y")
            rows.append({"driver": PROCESS_DRIVERS[driver], "outcome": PROCESS_OUTCOMES[outcome],
                         "seasonal_cycle_r": float(np.corrcoef(seasonal.iloc[:, 0], seasonal.iloc[:, 1])[0, 1]),
                         **({f"anomaly_{k}": v for k, v in result.items()} if result else {})})
    return climatology.reset_index(), pd.DataFrame(rows)


def _regime_bars(ax, monthly, regimes, columns, labels, colors, rng, ylabel, title, ylim):
    """Dot plot: every month as a point, with the regime mean and its bootstrap 95% interval.

    The interval draws use ``rng`` in the same order as before; point jitter has its own
    generator so that adding the points leaves the published intervals unchanged.
    """
    jitter_rng = np.random.default_rng(1)
    rows = []
    x = np.arange(len(regimes))
    width = 0.8 / len(columns)
    top = 0.0
    for idx, (column, label, color) in enumerate(zip(columns, labels, colors)):
        means, low, high = [], [], []
        offset = (idx - (len(columns) - 1) / 2) * width
        for pos, regime in enumerate(regimes):
            values = monthly.loc[monthly["regime"].eq(regime), column]
            means.append(float(values.mean()))
            ci = bootstrap_ci(values, rng)
            low.append(ci[0])
            high.append(ci[1])
            rows.append({"panel_title": title, "series": label, "regime": regime, "n": int(values.notna().sum()),
                         "mean": means[-1], "ci95_low": ci[0], "ci95_high": ci[1]})
            points = values.dropna().to_numpy(dtype=float)
            ax.scatter(x[pos] + offset + jitter_rng.uniform(-0.3, 0.3, len(points)) * width, points,
                       s=3, color=color, alpha=0.55, linewidths=0, zorder=2)
            top = max(top, float(points.max()))
        means = np.asarray(means)
        ax.errorbar(x + offset, means, yerr=[means - np.asarray(low), np.asarray(high) - means],
                    fmt="o", markersize=3.5, markerfacecolor=color, markeredgecolor="black", markeredgewidth=0.6,
                    ecolor="black", elinewidth=0.8, capsize=2, zorder=3, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", ncol=1)
    ax.set_ylim(0, max(ylim, 1.25 * top))
    return rows


def plot(monthly: pd.DataFrame, tests: pd.DataFrame, information: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Draw the figure; return the regime means and bootstrap intervals plotted in panels c and d."""
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
                         "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    sample = monthly[monthly["dust_plus_polluted_dust_center_altitude_km"].notna()]
    regimes = [r for r in REGIME_ORDER if r in sample["regime"].dropna().unique()]
    x = np.arange(len(regimes))
    fig, axes = plt.subplots(3, 2, figsize=(7.4, 8.6), dpi=300, constrained_layout=True)
    axes = axes.ravel()
    bin_labels = ["0-2 km", "2-5 km", "5-10 km", "10-12 km"]
    bin_colors = ["#4C78A8", "#F58518", "#72B7B2", "#9D755D"]
    for ax, prefix, ylabel, title in [
        (axes[0], "dust_plus_polluted_dust_normalized_fraction_", "Normalised occurrence fraction",
         "CALIOP dust occurrence (AMSL bins)"),
        (axes[1], "merra2_3d_dust_fraction_0_15norm_", "Normalised burden fraction",
         "MERRA-2 dust mass (same bins)"),
    ]:
        bottom = np.zeros(len(regimes))
        for (label, *_), name, color in zip(LAYERS, bin_labels, bin_colors):
            values = sample.groupby("regime")[prefix + label].mean().reindex(regimes).to_numpy(dtype=float)
            ax.bar(x, values, bottom=bottom, color=color, label=name)
            bottom += np.nan_to_num(values)
        ax.set_xticks(x)
        ax.set_xticklabels(regimes, rotation=30, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    rng = np.random.default_rng(20260707)
    intervals = _regime_bars(axes[2], sample, regimes,
                 ["dust_plus_polluted_dust_center_altitude_km", "merra2_3d_dust_center_altitude_amsl_km",
                  "merra2_3d_dust_center_altitude_agl_km"],
                 ["CALIOP occurrence index (AMSL)", "MERRA-2 mass centroid (AMSL)", "MERRA-2 mass centroid (AGL)"],
                 ["#9D755D", "#4C78A8", "#A0CBE8"], rng, "Vertical-centroid altitude (km)", "Vertical-centroid altitude by regime", 4.6)
    intervals += _regime_bars(axes[3], sample, regimes,
                 ["dust_plus_polluted_dust_near_surface_fraction_0_2km", "merra2_3d_dust_fraction_0_15norm_0_2km",
                  "merra2_3d_dust_fraction_agl_0_2km"],
                 ["CALIOP occurrence, 0-2 km AMSL bin", "MERRA-2 mass, 0-2 km AMSL bin", "MERRA-2 mass, 0-2 km AGL (near-surface)"],
                 ["#9D755D", "#4C78A8", "#A0CBE8"], rng, "Fraction", "0-2 km fraction by regime", 1.15)

    outcomes = [("dust_plus_polluted_dust_center_altitude_km", "CALIOP\ncentroid"),
                ("dust_plus_polluted_dust_near_surface_fraction_0_2km", "CALIOP\n0-2 km AMSL"),
                ("merra2_3d_dust_center_altitude_agl_km", "MERRA-2\ncentroid AGL"),
                ("merra2_3d_dust_fraction_agl_0_2km", "MERRA-2\n0-2 km AGL")]
    r2 = tests[tests["met_scope"].eq("dushanbe")].pivot(index="metric", columns="model", values="adj_r2")
    width = 0.26
    for idx, (model, name) in enumerate([("aerosol_aod_only", "AOD"), ("meteorology_only", "Met"), ("meteorology_plus_aod", "Met + AOD")]):
        values = r2.reindex([f"{o}_anom" for o, _ in outcomes])[model].to_numpy(dtype=float)
        axes[4].bar(np.arange(len(outcomes)) + (idx - 1) * width, values, width=width, label=name)
    axes[4].axhline(0, color="black", linewidth=0.6)
    axes[4].set_xticks(np.arange(len(outcomes)))
    axes[4].set_xticklabels([o[1] for o in outcomes])
    axes[4].set_ylabel("Adjusted $R^2$")
    axes[4].set_ylim(-0.06, 0.2)
    axes[4].set_title("Monthly-anomaly predictability")
    axes[4].legend(frameon=False, fontsize=7)

    info = information[information["seasonal_terms"].eq("C(calendar_month)")].set_index("outcome")
    info = info.reindex([o for o, _ in outcomes])
    axes[5].bar(np.arange(len(outcomes)) - 0.18, info["adj_r2_season_only"], width=0.36, color="#BAB0AC", label="Calendar month")
    axes[5].bar(np.arange(len(outcomes)) + 0.18, info["adj_r2_season_plus_regime"], width=0.36, color="#E15759", label="Calendar month + regime")
    for i, p_value in enumerate(info["hac12_wald_p"]):
        axes[5].text(i + 0.18, info["adj_r2_season_plus_regime"].iloc[i] + 0.02, f"P={p_value:.2g}", ha="center", fontsize=6)
    axes[5].set_xticks(np.arange(len(outcomes)))
    axes[5].set_xticklabels([o[1] for o in outcomes])
    axes[5].set_ylabel("Adjusted $R^2$")
    axes[5].set_ylim(0, 1)
    axes[5].set_title("Information added by regime beyond season")
    axes[5].legend(frameon=False, fontsize=7, loc="upper left")
    for idx, ax in enumerate(axes):
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(-0.14, 1.04, chr(97 + idx), transform=ax.transAxes, fontsize=10, fontweight="bold")
    if save:
        fig.savefig(FIGURE_OUT, bbox_inches="tight")
        fig.savefig(FIGURE_PDF_OUT, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(intervals)


def self_check(monthly: pd.DataFrame, summary: pd.DataFrame, tests: pd.DataFrame, information: pd.DataFrame) -> None:
    assert len(monthly) >= 150, "expected CALIOP-overlap monthly diagnostics"
    assert monthly["dust_plus_polluted_dust_center_altitude_km"].notna().sum() >= 100
    assert summary["n"].max() >= 20
    assert tests["adj_r2"].notna().any()
    sample = monthly[monthly["dust_plus_polluted_dust_center_altitude_km"].notna()]
    assert sample["merra2_3d_dust_center_altitude_amsl_km"].notna().all(), "MERRA-2 must cover every CALIOP month"
    assert (sample["merra2_3d_dust_center_altitude_amsl_km"] > sample["merra2_3d_dust_center_altitude_agl_km"]).all()
    assert information["n"].eq(sample["regime"].notna().sum()).all(), "nested models must use identical months"
    for path in (MONTHLY_OUT, SUMMARY_OUT, TESTS_OUT, SEASON_REGIME_OUT, FIGURE_OUT, FIGURE_PDF_OUT):
        assert path.exists() and path.stat().st_size > 0, f"missing {path}"


def main() -> None:
    from reproducibility import write_run_record
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    regimes = pd.read_csv(REGIME_PATH)
    merged = add_merra2_vertical_comparison(add_vertical_metrics(regimes))
    if RADIOSONDE_BL_PATH.exists():
        merged = merged.merge(pd.read_csv(RADIOSONDE_BL_PATH), on="month", how="left")
    monthly = add_process_variables(add_blh_reference_variants(merged))
    monthly.to_csv(MONTHLY_OUT, index=False)
    summary = summarize(monthly)
    summary.to_csv(SUMMARY_OUT, index=False)
    bias_summary(monthly).to_csv(BIAS_SUMMARY_OUT, index=False)
    tests = stability_tests(monthly)
    tests.to_csv(TESTS_OUT, index=False)
    from regime_change_analysis import BASE_MONTHLY_PATH, CALIOP_CLASSIFIER_COLUMNS, classify_variant
    no_caliop = classify_variant(pd.read_csv(BASE_MONTHLY_PATH), masked_columns=CALIOP_CLASSIFIER_COLUMNS)
    monthly = monthly.merge(no_caliop[["month", "regime"]].rename(columns={"regime": "regime_no_caliop"}), on="month", how="left")
    information = season_regime_information(monthly)
    information_no_caliop = season_regime_information(monthly, regime_col="regime_no_caliop")
    pd.concat([information, information_no_caliop], ignore_index=True).to_csv(SEASON_REGIME_OUT, index=False)
    climatology, anomaly_coupling = process_diagnostics(monthly)
    climatology.to_csv(PROCESS_CLIMATOLOGY_OUT, index=False)
    anomaly_coupling.to_csv(PROCESS_ANOMALY_OUT, index=False)
    plot(monthly, tests, information)
    self_check(monthly, summary, tests, information)
    write_run_record(SEASON_REGIME_OUT.with_suffix(".run.json"), [REGIME_PATH, MERRA3D_PATH, Path(__file__)], seed=20260922,
                     specification="Nested OLS, calendar-month (primary) or season fixed effects vs the same plus regime; F test, HAC(12) Wald test, leave-one-year-out RMSE with 2000 year-block bootstrap draws; HAC(12) anomaly regressions on CALIOP months.")
    print(information.to_string(index=False))


def plot_from_saved_tables(save: bool = True) -> pd.DataFrame:
    """Redraw the figure from the tables written by main(), without recomputing any statistic."""
    information = pd.read_csv(SEASON_REGIME_OUT)
    return plot(pd.read_csv(MONTHLY_OUT), pd.read_csv(TESTS_OUT), information[information["classifier"].eq("regime")],
                save=save)


if __name__ == "__main__":
    import sys
    if "--figure-only" in sys.argv:
        plot_from_saved_tables()
    else:
        main()
