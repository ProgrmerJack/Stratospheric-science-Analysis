from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, t as t_dist
import statsmodels.api as sm
import xarray as xr

from reproducibility import write_run_record

BASE_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
for _table_group in ("ingest", "validation", "regimes", "impacts", "trajectories"):
    (TABLE_DIR / _table_group).mkdir(parents=True, exist_ok=True)
REANALYSIS_DIR = BASE_DIR / "Data" / "era5"
MERRA_PATH = BASE_DIR / "Data" / "merra2" / "aerosol" / "merra2_aerosol_monthly_2010_2025.csv"
CALIOP_PATHS = [
    BASE_DIR / "Data" / "caliop" / "caliop_aerosol_typing_monthly_201001_202306_v500.csv",
    BASE_DIR / "Data" / "caliop" / "caliop_aerosol_typing_monthly_2010_2020.csv",
]
AERONET_REGIONAL_PATH = TABLE_DIR / "ingest" / "aeronet_regional_monthly_metrics.csv"
DUSHANBE = {"lat": 38.56, "lon": 68.86}


def month_frame(series: pd.Series, name: str) -> pd.DataFrame:
    index = series.index
    if isinstance(index, pd.MultiIndex):
        index = index.get_level_values("valid_time")
    return pd.DataFrame({"month": pd.to_datetime(index).strftime("%Y-%m"), name: series.values})


def theta_difference(theta: xr.DataArray, upper_hpa: int, lower_hpa: int) -> xr.DataArray:
    return theta.sel(pressure_level=upper_hpa) - theta.sel(pressure_level=lower_hpa)


def era5_monthly_metrics() -> pd.DataFrame:
    pressure = xr.open_dataset(REANALYSIS_DIR / "era5_central_asia_monthly_pressure_2010_2025.nc")
    theta = pressure["t"] * (1000.0 / pressure["pressure_level"]) ** 0.286
    out = pd.DataFrame()
    for upper, lower in [(700, 925), (850, 925), (700, 850)]:
        regional = theta_difference(theta, upper, lower).mean(("latitude", "longitude")).to_series()
        local = theta_difference(theta, upper, lower).sel(
            latitude=DUSHANBE["lat"],
            longitude=DUSHANBE["lon"],
            method="nearest",
        ).to_series()
        metric = f"theta_gradient_{upper}_{lower}_K"
        frame = month_frame(regional, f"era5_{metric}")
        frame = frame.merge(month_frame(local, f"era5_dushanbe_{metric}"), on="month", how="outer")
        out = frame if out.empty else out.merge(frame, on="month", how="outer")
    wind_700 = np.hypot(
        pressure["u"].sel(pressure_level=700).mean(("latitude", "longitude")),
        pressure["v"].sel(pressure_level=700).mean(("latitude", "longitude")),
    ).to_series()
    out = out.merge(month_frame(wind_700, "era5_wind_700_ms"), on="month", how="outer")
    pressure.close()

    single = xr.open_dataset(REANALYSIS_DIR / "era5_central_asia_monthly_single_2010_2025" / "data_stream-moda_stepType-avgua.nc")
    for variable, name in [("blh", "era5_blh_m"), ("sp", "era5_surface_pressure_Pa"), ("u10", "era5_u10_ms"), ("v10", "era5_v10_ms")]:
        out = out.merge(month_frame(single[variable].mean(("latitude", "longitude")).to_series(), name), on="month", how="outer")
        local_name = name.replace("era5_", "era5_dushanbe_")
        local = single[variable].sel(latitude=DUSHANBE["lat"], longitude=DUSHANBE["lon"], method="nearest").to_series()
        out = out.merge(month_frame(local, local_name), on="month", how="outer")
    single.close()

    precip_path = REANALYSIS_DIR / "era5_central_asia_monthly_single_2010_2025" / "data_stream-moda_stepType-avgad.nc"
    precip = xr.open_dataset(precip_path)
    out = out.merge(month_frame(precip["tp"].mean(("latitude", "longitude")).to_series(), "era5_total_precipitation_m"), on="month", how="outer")
    local_tp = precip["tp"].sel(latitude=DUSHANBE["lat"], longitude=DUSHANBE["lon"], method="nearest").to_series()
    out = out.merge(month_frame(local_tp, "era5_dushanbe_total_precipitation_m"), on="month", how="outer")
    precip.close()
    out["era5_wind10_ms"] = np.hypot(out["era5_u10_ms"], out["era5_v10_ms"])
    out["era5_dushanbe_wind10_ms"] = np.hypot(out["era5_dushanbe_u10_ms"], out["era5_dushanbe_v10_ms"])
    return out


def merra_metrics() -> pd.DataFrame:
    merra = pd.read_csv(MERRA_PATH)
    merra["merra_fine_exttau"] = merra[["regional_BCEXTTAU", "regional_OCEXTTAU", "regional_SUEXTTAU"]].sum(axis=1)
    merra["merra_natural_exttau"] = merra[["regional_DUEXTTAU", "regional_SSEXTTAU"]].sum(axis=1)
    merra["merra_dust_fraction"] = merra["regional_DUEXTTAU"] / merra["regional_TOTEXTTAU"]
    merra["merra_fine_fraction"] = merra["merra_fine_exttau"] / merra["regional_TOTEXTTAU"]
    cols = [
        "month",
        "regional_TOTEXTTAU",
        "regional_DUEXTTAU",
        "regional_SSEXTTAU",
        "regional_BCEXTTAU",
        "regional_OCEXTTAU",
        "regional_SUEXTTAU",
        "merra_fine_exttau",
        "merra_natural_exttau",
        "merra_dust_fraction",
        "merra_fine_fraction",
    ]
    return merra[cols]


def caliop_metrics() -> tuple[pd.DataFrame | None, Path | None]:
    for path in CALIOP_PATHS:
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        if path.name.endswith("_v500.csv") and frame["month"].max() < "2023-06":
            continue
        frame["caliop_source_file"] = str(path.relative_to(BASE_DIR))
        return frame, path
    return None, None


def attach_regional_aeronet(merged: pd.DataFrame) -> pd.DataFrame:
    """Merge regional AERONET medians and mask a strict two-site sensitivity."""
    if not AERONET_REGIONAL_PATH.exists():
        return merged
    regional = pd.read_csv(AERONET_REGIONAL_PATH)
    out = merged.merge(regional, on="month", how="left")
    if "aeronet_site_count" not in out:
        return out
    for column in [
        "aeronet_regional_total_aod_500",
        "aeronet_regional_fine_aod_500",
        "aeronet_regional_coarse_aod_500",
        "aeronet_regional_fine_fraction",
    ]:
        if column in out:
            out[f"{column}_multisite"] = out[column].where(out["aeronet_site_count"] >= 2)
    return out


def add_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out["month"])
    out["calendar_month"] = dt.dt.month
    out["season"] = np.select(
        [out["calendar_month"].isin([12, 1, 2]), out["calendar_month"].isin([3, 4, 5]), out["calendar_month"].isin([6, 7, 8])],
        ["DJF", "MAM", "JJA"],
        default="SON",
    )
    return out


def add_anomalies(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = add_time_columns(df)
    for column in columns:
        if column in out:
            out[f"{column}_anom"] = out[column] - out.groupby("calendar_month")[column].transform("mean")
    return out


def ar1(series: pd.Series) -> float:
    """Lag-one correlation; missing months must remain missing, not collapse."""
    clean = pd.Series(series)
    if isinstance(clean.index, pd.PeriodIndex):
        if clean.index.has_duplicates:
            raise ValueError("Duplicate months in autocorrelation input")
        clean = clean.reindex(pd.period_range(clean.index.min(), clean.index.max(), freq="M"))
    pairs = pd.concat([clean, clean.shift(1)], axis=1).dropna()
    if len(pairs) < 4 or (pairs.nunique() < 2).any():
        return np.nan
    return float(pairs.iloc[:, 0].corr(pairs.iloc[:, 1]))


def fisher_ci(r: float, n: float) -> tuple[float, float]:
    if n <= 3 or not np.isfinite(r) or abs(r) >= 1:
        return (np.nan, np.nan)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    se = 1.96 / np.sqrt(n - 3)
    return tuple(np.tanh([z - se, z + se]))


def corr_stats(df: pd.DataFrame, x: str, y: str) -> dict | None:
    sub = df[["month", x, y]].replace([np.inf, -np.inf], np.nan).dropna().sort_values("month").copy()
    if sub["month"].duplicated().any():
        raise ValueError("Correlation requires one observation per month")
    if len(sub) < 4 or sub[x].nunique() < 2 or sub[y].nunique() < 2:
        return None
    r, p = pearsonr(sub[x], sub[y])
    index = pd.PeriodIndex(sub["month"], freq="M")
    prod = ar1(pd.Series(sub[x].to_numpy(), index=index)) * ar1(pd.Series(sub[y].to_numpy(), index=index))
    n_eff = len(sub) * (1 - prod) / (1 + prod) if np.isfinite(prod) and prod > -0.99 else len(sub)
    n_eff = float(np.clip(n_eff, 4, len(sub)))
    t_value = abs(r) * np.sqrt((n_eff - 2) / max(1e-12, 1 - r**2))
    p_ar1 = 2 * t_dist.sf(t_value, df=n_eff - 2)
    ci_low, ci_high = fisher_ci(r, n_eff)
    block_low, block_high = year_block_bootstrap_ci(sub, x, y)
    return {"n": len(sub), "n_eff_ar1": n_eff, "r": r, "p": p, "p_ar1": p_ar1, "ci95_low": ci_low, "ci95_high": ci_high,
            "ci95_low_yearblock": block_low, "ci95_high_yearblock": block_high}


def year_block_bootstrap_ci(sub: pd.DataFrame, x: str, y: str, reps: int = 2000, seed: int = 20260922) -> tuple[float, float]:
    """Percentile interval for r from resampling whole calendar years (keeps within-year dependence)."""
    years = pd.PeriodIndex(sub["month"], freq="M").year.to_numpy()
    levels = np.unique(years)
    if len(levels) < 4:
        return np.nan, np.nan
    groups = [np.flatnonzero(years == year) for year in levels]
    xv, yv = sub[x].to_numpy(float), sub[y].to_numpy(float)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(reps):
        idx = np.concatenate([groups[i] for i in rng.integers(len(levels), size=len(levels))])
        if np.ptp(xv[idx]) > 0 and np.ptp(yv[idx]) > 0:
            draws.append(np.corrcoef(xv[idx], yv[idx])[0, 1])
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def correlation_rows(df: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("Meteorology", "IGRA regional vs ERA5 regional stability", "theta_gradient_med", "era5_theta_gradient_700_925_K"),
        ("Meteorology", "IGRA regional vs ERA5 Dushanbe stability", "theta_gradient_med", "era5_dushanbe_theta_gradient_700_925_K"),
        ("Spatial coherence", "ERA5 regional vs ERA5 Dushanbe stability", "era5_theta_gradient_700_925_K", "era5_dushanbe_theta_gradient_700_925_K"),
        ("Aerosol size", "AERONET total vs MERRA-2 total", "Total_AOD_500nm[tau_a]", "regional_TOTEXTTAU"),
        ("Aerosol type", "AERONET coarse vs MERRA-2 dust", "Coarse_Mode_AOD_500nm[tau_c]", "regional_DUEXTTAU"),
        ("Aerosol size", "AERONET fine vs MERRA-2 fine species", "Fine_Mode_AOD_500nm[tau_f]", "merra_fine_exttau"),
        ("Aerosol size", "AERONET fine fraction vs MERRA-2 fine fraction", "FineModeFraction_500nm[eta]", "merra_fine_fraction"),
        ("Meteorology", "IGRA stability vs ERA5 BLH", "theta_gradient_med", "era5_blh_m"),
        ("Meteorology/aerosol", "IGRA stability vs MERRA-2 fine fraction", "theta_gradient_med", "merra_fine_fraction"),
    ]
    if "regional_dust_aod_fraction" in df.columns:
        pairs.extend(
            [
                ("Aerosol type", "AERONET coarse vs CALIOP dust AOD", "Coarse_Mode_AOD_500nm[tau_c]", "regional_dust_aod"),
                ("Aerosol type", "AERONET fine vs CALIOP smoke AOD", "Fine_Mode_AOD_500nm[tau_f]", "regional_elevated_smoke_aod"),
                ("Aerosol type", "MERRA-2 dust vs CALIOP dust AOD", "regional_DUEXTTAU", "regional_dust_aod"),
            ]
        )
    if "aeronet_regional_fine_fraction_multisite" in df.columns:
        pairs.extend(
            [
                (
                    "Aerosol size",
                    "IGRA stability vs regional AERONET fine fraction (>=2 sites)",
                    "theta_gradient_med",
                    "aeronet_regional_fine_fraction_multisite",
                ),
                (
                    "Aerosol size",
                    "Dushanbe vs regional AERONET fine fraction (>=2 sites)",
                    "FineModeFraction_500nm[eta]",
                    "aeronet_regional_fine_fraction_multisite",
                ),
                (
                    "Aerosol type",
                    "Regional AERONET coarse vs MERRA-2 dust (>=2 sites)",
                    "aeronet_regional_coarse_aod_500_multisite",
                    "regional_DUEXTTAU",
                ),
            ]
        )
    rows = []
    for category, label, left, right in pairs:
        stats = corr_stats(df, left, right)
        if stats:
            rows.append({"category": category, "comparison": label, "x": left, "y": right, **stats})
    return pd.DataFrame(rows)


def deseasonalized_correlations(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "theta_gradient_med",
        "era5_dushanbe_theta_gradient_700_925_K",
        "Fine_Mode_AOD_500nm[tau_f]",
        "Coarse_Mode_AOD_500nm[tau_c]",
        "FineModeFraction_500nm[eta]",
        "era5_blh_m",
        "era5_wind10_ms",
        "era5_total_precipitation_m",
        "aeronet_regional_fine_fraction_multisite",
        "aeronet_regional_fine_aod_500_multisite",
        "aeronet_regional_coarse_aod_500_multisite",
    ]
    anom = add_anomalies(df, columns)
    pairs = [
        ("Regional stability anomaly vs fine AOD anomaly", "theta_gradient_med_anom", "Fine_Mode_AOD_500nm[tau_f]_anom"),
        ("Regional stability anomaly vs coarse AOD anomaly", "theta_gradient_med_anom", "Coarse_Mode_AOD_500nm[tau_c]_anom"),
        ("Regional stability anomaly vs fine-fraction anomaly", "theta_gradient_med_anom", "FineModeFraction_500nm[eta]_anom"),
        ("Dushanbe ERA5 stability anomaly vs fine-fraction anomaly", "era5_dushanbe_theta_gradient_700_925_K_anom", "FineModeFraction_500nm[eta]_anom"),
        (
            "Regional stability anomaly vs multi-site AERONET fine-fraction anomaly",
            "theta_gradient_med_anom",
            "aeronet_regional_fine_fraction_multisite_anom",
        ),
        (
            "Regional stability anomaly vs multi-site AERONET coarse-AOD anomaly",
            "theta_gradient_med_anom",
            "aeronet_regional_coarse_aod_500_multisite_anom",
        ),
    ]
    rows = []
    for label, x, y in pairs:
        stats = corr_stats(anom, x, y)
        if stats:
            rows.append({"comparison": label, "x": x, "y": y, **stats})
    return pd.DataFrame(rows)


def within_season_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Keep raw seasonal associations distinct from calendar-month anomalies."""
    rows = []
    pairs = [
        ("fine_aod", "theta_gradient_med", "Fine_Mode_AOD_500nm[tau_f]"),
        ("coarse_aod", "theta_gradient_med", "Coarse_Mode_AOD_500nm[tau_c]"),
        ("fine_fraction", "theta_gradient_med", "FineModeFraction_500nm[eta]"),
    ]
    timed = add_anomalies(df, list(dict.fromkeys(c for _, x, y in pairs for c in (x, y))))
    for season, group in timed.groupby("season"):
        for metric, x, y in pairs:
            for mode, suffix in [("raw", ""), ("calendar_month_anomaly", "_anom")]:
                stats = corr_stats(group, x + suffix, y + suffix)
                if stats:
                    rows.append({"season": season, "mode": mode, "metric": metric,
                                 "x": x + suffix, "y": y + suffix, **stats})
    return pd.DataFrame(rows).sort_values(["metric", "season", "mode"])


def residualize(values: pd.Series, controls: pd.DataFrame) -> pd.Series:
    model = sm.OLS(values.astype(float), sm.add_constant(controls.astype(float), has_constant="add")).fit()
    return model.resid


def partial_regressions(df: pd.DataFrame) -> pd.DataFrame:
    timed = add_time_columns(df)
    rows = []
    control_sets = {
        "month_precip_wind": ["era5_total_precipitation_m", "era5_wind10_ms"],
        "month_precip_wind_blh": ["era5_total_precipitation_m", "era5_wind10_ms", "era5_blh_m"],
    }
    predictors = ["theta_gradient_med", "era5_dushanbe_theta_gradient_700_925_K"]
    outcome = "FineModeFraction_500nm[eta]"
    for control_name, numeric_controls in control_sets.items():
        for predictor in predictors:
            cols = ["month", "calendar_month", outcome, predictor, *numeric_controls]
            sub = timed[cols].dropna().copy()
            if len(sub) < 20:
                continue
            month_dummies = pd.get_dummies(sub["calendar_month"], prefix="month", drop_first=True, dtype=float)
            controls = pd.concat([sub[numeric_controls].astype(float), month_dummies], axis=1)
            x_resid = residualize(sub[predictor], controls)
            y_resid = residualize(sub[outcome], controls)
            stats = corr_stats(pd.DataFrame({"month": sub["month"], "x": x_resid, "y": y_resid}), "x", "y")
            design = sm.add_constant(pd.concat([sub[[predictor]].astype(float), controls], axis=1), has_constant="add")
            fit = sm.OLS(sub[outcome].astype(float), design).fit(cov_type="HAC", cov_kwds={"maxlags": 1})
            rows.append(
                {
                    "outcome": outcome,
                    "predictor": predictor,
                    "control_set": control_name,
                    "n": len(sub),
                    "beta": fit.params[predictor],
                    "se_hac_lag1": fit.bse[predictor],
                    "p_hac_lag1": fit.pvalues[predictor],
                    "partial_r": stats["r"],
                    "partial_p_ar1": stats["p_ar1"],
                    "partial_ci95_low": stats["ci95_low"],
                    "partial_ci95_high": stats["ci95_high"],
                }
            )
    return pd.DataFrame(rows)


def lag_tests(df: pd.DataFrame) -> pd.DataFrame:
    columns = ["theta_gradient_med", "era5_dushanbe_theta_gradient_700_925_K", "Fine_Mode_AOD_500nm[tau_f]", "FineModeFraction_500nm[eta]"]
    anom = add_anomalies(df.sort_values("month"), columns)
    rows = []
    for predictor in ["theta_gradient_med_anom", "era5_dushanbe_theta_gradient_700_925_K_anom"]:
        for outcome in ["Fine_Mode_AOD_500nm[tau_f]_anom", "FineModeFraction_500nm[eta]_anom"]:
            for lag in range(-3, 4):
                shifted = anom[["month", predictor]].copy()
                lookup = pd.Series(anom[outcome].to_numpy(), index=pd.PeriodIndex(anom["month"], freq="M"))
                shifted[outcome] = lookup.reindex(pd.PeriodIndex(anom["month"], freq="M") + lag).to_numpy()
                stats = corr_stats(shifted, predictor, outcome)
                if stats:
                    rows.append({"predictor": predictor, "outcome": outcome, "stability_leads_months": lag, **stats})
    return pd.DataFrame(rows)


def sensitivity_correlations(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "theta_gradient_med",
        "era5_theta_gradient_700_925_K",
        "era5_theta_gradient_850_925_K",
        "era5_theta_gradient_700_850_K",
        "era5_dushanbe_theta_gradient_700_925_K",
        "era5_dushanbe_theta_gradient_850_925_K",
        "era5_dushanbe_theta_gradient_700_850_K",
        "FineModeFraction_500nm[eta]",
    ]
    anom = add_anomalies(df, columns)
    predictors = [c for c in columns if c != "FineModeFraction_500nm[eta]"]
    rows = []
    for predictor in predictors:
        for mode, frame, suffix in [("raw", df, ""), ("deseasonalized", anom, "_anom")]:
            x = f"{predictor}{suffix}"
            y = f"FineModeFraction_500nm[eta]{suffix}"
            if x in frame and y in frame:
                stats = corr_stats(frame, x, y)
                if stats:
                    rows.append({"mode": mode, "predictor": x, "outcome": y, **stats})
    return pd.DataFrame(rows)


def spatial_coherence(merged: pd.DataFrame) -> pd.DataFrame:
    columns = ["theta_gradient_med", "era5_theta_gradient_700_925_K", "era5_dushanbe_theta_gradient_700_925_K"]
    frame = add_anomalies(merged, columns)
    rows = []
    for x, y in [(columns[0], columns[1]), (columns[0], columns[2]), (columns[1], columns[2])]:
        for mode, suffix in [("raw", ""), ("calendar_month_anomaly", "_anom")]:
            result = corr_stats(frame, x + suffix, y + suffix)
            if result:
                rows.append({"mode": mode, "x": x + suffix, "y": y + suffix, **result})
    return pd.DataFrame(rows)


def network_sensitivity(merged: pd.DataFrame) -> pd.DataFrame:
    """Published six-station index versus every in-domain IGRA station with valid 700/925 hPa pairs."""
    extended = pd.read_csv(TABLE_DIR / "ingest" / "igra_extended_monthly_metrics.csv")[["month", "theta_gradient_med", "stations"]]
    frame = merged.merge(extended.rename(columns={"theta_gradient_med": "theta_gradient_extended", "stations": "stations_extended"}),
                         on="month", how="left")
    columns = ["theta_gradient_med", "theta_gradient_extended", "FineModeFraction_500nm[eta]", "era5_dushanbe_theta_gradient_700_925_K"]
    frame = add_anomalies(frame, columns)
    rows = []
    for x, y in [("theta_gradient_med", "theta_gradient_extended"), ("theta_gradient_extended", "FineModeFraction_500nm[eta]"),
                 ("theta_gradient_med", "FineModeFraction_500nm[eta]"), ("theta_gradient_extended", "era5_dushanbe_theta_gradient_700_925_K")]:
        for mode, suffix in [("raw", ""), ("calendar_month_anomaly", "_anom")]:
            result = corr_stats(frame, x + suffix, y + suffix)
            if result:
                rows.append({"scope": "all months", "mode": mode, "x": x + suffix, "y": y + suffix, **result})
            son = frame[frame["month"].str[5:7].isin(["09", "10", "11"])]
            result = corr_stats(son, x + suffix, y + suffix)
            if result and "Fine" in y:
                rows.append({"scope": "SON", "mode": mode, "x": x + suffix, "y": y + suffix, **result})
    out = pd.DataFrame(rows)
    out["median_stations_extended"] = float(frame.loc[frame["month"].between("2010-07", "2025-10"), "stations_extended"].median())
    return out


def write_outputs(merged: pd.DataFrame) -> None:
    output_dir = TABLE_DIR / "validation"
    correlations = correlation_rows(merged).sort_values(["category", "comparison"])
    correlations.to_csv(output_dir / "reanalysis_validation_correlations.csv", index=False)
    deseasonalized_correlations(merged).to_csv(output_dir / "deseasonalized_correlations.csv", index=False)
    within_season_correlations(merged).to_csv(output_dir / "within_season_correlations.csv", index=False)
    partial_regressions(merged).to_csv(output_dir / "partial_regression_results.csv", index=False)
    lag_tests(merged).to_csv(output_dir / "lag_correlation_tests.csv", index=False)
    sensitivity_correlations(merged).to_csv(output_dir / "stability_layer_sensitivity.csv", index=False)
    spatial_coherence(merged).to_csv(output_dir / "stability_spatial_coherence.csv", index=False)
    network_sensitivity(merged).to_csv(output_dir / "stability_network_sensitivity.csv", index=False)


def self_check() -> None:
    required = [
        "reanalysis_validation_monthly.csv",
        "reanalysis_validation_correlations.csv",
        "deseasonalized_correlations.csv",
        "within_season_correlations.csv",
        "partial_regression_results.csv",
        "lag_correlation_tests.csv",
        "stability_layer_sensitivity.csv",
    ]
    for name in required:
        path = TABLE_DIR / "validation" / name
        assert path.exists() and path.stat().st_size > 0, f"missing or empty {name}"
    spatial = pd.read_csv(TABLE_DIR / "validation" / "reanalysis_validation_correlations.csv")
    assert (spatial["comparison"] == "ERA5 regional vs ERA5 Dushanbe stability").any()


def main() -> None:
    combo = pd.read_csv(TABLE_DIR / "ingest" / "near_space_monthly_combo.csv")
    merged = combo.merge(era5_monthly_metrics(), on="month", how="left")
    merged = attach_regional_aeronet(merged)
    merged = merged.merge(merra_metrics(), on="month", how="left")
    caliop, _caliop_path = caliop_metrics()
    if caliop is not None:
        merged = merged.merge(caliop, on="month", how="left", suffixes=("", "_caliop"))
    merged.to_csv(TABLE_DIR / "validation" / "reanalysis_validation_monthly.csv", index=False)
    write_outputs(merged)
    self_check()
    write_run_record(TABLE_DIR / "validation" / "validation_analysis.run.json",
                     [TABLE_DIR / "ingest" / "near_space_monthly_combo.csv", Path(__file__)], seed=None,
                     specification="Raw and calendar-month-anomaly correlations; AR(1) effective sample size from adjacent calendar months only.")
    print(pd.read_csv(TABLE_DIR / "validation" / "reanalysis_validation_correlations.csv").to_string(index=False))


if __name__ == "__main__":
    main()
