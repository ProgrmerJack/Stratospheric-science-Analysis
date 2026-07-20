from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from aerosol_regime_analysis import classify_regimes

BASE_DIR = Path(__file__).resolve().parents[2]
TABLE_DIR = BASE_DIR / "outputs" / "tables"
INGEST_DIR = TABLE_DIR / "ingest"
VALIDATION_DIR = TABLE_DIR / "validation"
REGIME_PATH = TABLE_DIR / "regimes" / "aerosol_regime_monthly.csv"
BASE_MONTHLY_PATH = VALIDATION_DIR / "reanalysis_validation_monthly.csv"
STATION_MONTHLY_PATH = INGEST_DIR / "igra_station_monthly_metrics.csv"
CHART_DIR = BASE_DIR / "outputs" / "charts"

TREND_OUT = VALIDATION_DIR / "regime_change_trends.csv"
CHANGEPOINT_OUT = VALIDATION_DIR / "regime_change_changepoints.csv"
ANNUAL_OUT = VALIDATION_DIR / "regime_change_annual_summary.csv"
TREND_ROBUSTNESS_OUT = VALIDATION_DIR / "regime_change_trend_robustness.csv"
PRODUCT_PERIOD_OUT = VALIDATION_DIR / "regime_change_product_period_sensitivity.csv"
CLASSIFIER_SENSITIVITY_OUT = VALIDATION_DIR / "regime_classifier_sensitivity_summary.csv"
CLASSIFIER_CONFUSION_OUT = VALIDATION_DIR / "regime_classifier_sensitivity_confusion.csv"
CLASSIFIER_TRENDS_OUT = VALIDATION_DIR / "regime_classifier_sensitivity_trends.csv"
FIGURE_OUT = CHART_DIR / "regime_change_analysis.png"
FIGURE_PDF_OUT = CHART_DIR / "regime_change_analysis.pdf"

REGIMES = [
    "Fine-mode stagnation",
    "Coarse dust transport",
    "Mixed stagnation-dust",
    "Transition",
    "Weak/background",
]
COLORS = {
    "Fine-mode stagnation": "#3f6fa6",
    "Coarse dust transport": "#b67a32",
    "Mixed stagnation-dust": "#7b4f9e",
    "Transition": "#5b8f5a",
    "Weak/background": "#b9c2c9",
}


def add_time(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out["month"])
    out["date"] = dt
    out["year"] = dt.dt.year
    out["calendar_month"] = dt.dt.month
    out["decimal_year"] = dt.dt.year + (dt.dt.month - 0.5) / 12
    out["t_decade"] = (out["decimal_year"] - out["decimal_year"].min()) / 10
    return out.sort_values("date").reset_index(drop=True)


def month_anomaly(df: pd.DataFrame, column: str) -> pd.Series:
    return df[column] - df.groupby("calendar_month")[column].transform("mean")


def design(df: pd.DataFrame) -> pd.DataFrame:
    months = pd.get_dummies(df["calendar_month"], prefix="month", drop_first=True, dtype=float)
    return sm.add_constant(pd.concat([df[["t_decade"]].astype(float), months], axis=1), has_constant="add")


def add_fdr(df: pd.DataFrame, p_col: str, q_col: str) -> pd.DataFrame:
    out = df.copy()
    out[q_col] = np.nan
    mask = out[p_col].notna() & np.isfinite(out[p_col])
    if mask.any():
        out.loc[mask, q_col] = multipletests(out.loc[mask, p_col], method="fdr_bh")[1]
    return out


def ar1_adjusted_p(fit: sm.regression.linear_model.RegressionResultsWrapper, sub: pd.DataFrame) -> dict:
    residual_values = getattr(fit, "resid", None)
    if residual_values is None:
        residual_values = getattr(fit, "resid_response", None)
    if residual_values is None:
        residual_values = getattr(fit, "resid_pearson", [])
    resid = pd.Series(residual_values).dropna()
    rho = resid.autocorr(lag=1) if len(resid) > 3 else np.nan
    n = len(sub)
    n_eff = n * (1 - rho) / (1 + rho) if np.isfinite(rho) and rho < 0.99 else np.nan
    if not np.isfinite(n_eff):
        return {"ar1_residual_rho": rho, "n_eff_ar1": np.nan, "p_ar1": np.nan}
    n_eff = float(np.clip(n_eff, 4, n))
    scale = np.sqrt(n / n_eff)
    se = float(fit.bse["t_decade"] * scale)
    t_value = abs(float(fit.params["t_decade"])) / se if se > 0 else np.nan
    p_ar1 = float(2 * stats.t.sf(t_value, df=max(n_eff - len(fit.params), 1))) if np.isfinite(t_value) else np.nan
    return {"ar1_residual_rho": float(rho), "n_eff_ar1": n_eff, "p_ar1": p_ar1}


def linear_trend(df: pd.DataFrame, column: str, label: str) -> dict:
    sub = df.dropna(subset=[column]).copy()
    fit = sm.OLS(sub[column].astype(float), design(sub)).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
    row = {
        "metric_type": "continuous",
        "metric": label,
        "n": len(sub),
        "slope_per_decade": fit.params["t_decade"],
        "se_hac12": fit.bse["t_decade"],
        "p_hac12": fit.pvalues["t_decade"],
        "ci95_low": fit.conf_int().loc["t_decade", 0],
        "ci95_high": fit.conf_int().loc["t_decade", 1],
        "start_pred": np.nan,
        "end_pred": np.nan,
        "change_abs": np.nan,
        "odds_ratio_per_decade": np.nan,
    }
    row.update(ar1_adjusted_p(fit, sub))
    return row


def binary_trend(df: pd.DataFrame, column: str, label: str) -> dict:
    sub = df.dropna(subset=[column]).copy()
    if sub[column].nunique() < 2:
        return {
            "metric_type": "binary",
            "metric": label,
            "n": len(sub),
            "slope_per_decade": np.nan,
            "se_hac12": np.nan,
            "p_hac12": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "start_pred": float(sub[column].mean()) if len(sub) else np.nan,
            "end_pred": float(sub[column].mean()) if len(sub) else np.nan,
            "change_abs": 0.0 if len(sub) else np.nan,
            "odds_ratio_per_decade": np.nan,
            "ar1_residual_rho": np.nan,
            "n_eff_ar1": np.nan,
            "p_ar1": np.nan,
        }
    x = design(sub)
    fit = sm.GLM(sub[column].astype(float), x, family=sm.families.Binomial()).fit(
        cov_type="HAC", cov_kwds={"maxlags": 12}
    )
    start_x = x.copy()
    end_x = x.copy()
    start_x["t_decade"] = 0.0
    end_x["t_decade"] = float(sub["t_decade"].max())
    start_pred = float(fit.predict(start_x).mean())
    end_pred = float(fit.predict(end_x).mean())
    conf = fit.conf_int().loc["t_decade"]
    row = {
        "metric_type": "binary",
        "metric": label,
        "n": len(sub),
        "slope_per_decade": fit.params["t_decade"],
        "se_hac12": fit.bse["t_decade"],
        "p_hac12": fit.pvalues["t_decade"],
        "ci95_low": conf[0],
        "ci95_high": conf[1],
        "start_pred": start_pred,
        "end_pred": end_pred,
        "change_abs": end_pred - start_pred,
        "odds_ratio_per_decade": float(np.exp(fit.params["t_decade"])),
    }
    row.update(ar1_adjusted_p(fit, sub))
    return row


def sen_kendall(df: pd.DataFrame, column: str) -> dict:
    sub = df.dropna(subset=[column, "t_decade", "calendar_month"]).copy()
    if len(sub) < 12:
        return {
            "theil_sen_slope_per_decade": np.nan,
            "theil_sen_ci95_low": np.nan,
            "theil_sen_ci95_high": np.nan,
            "kendall_tau": np.nan,
            "kendall_p": np.nan,
        }
    y = sub[column].astype(float) - sub.groupby("calendar_month")[column].transform("mean").astype(float)
    x = sub["t_decade"].astype(float)
    slope, intercept, low, high = stats.theilslopes(y.to_numpy(), x.to_numpy(), alpha=0.95)
    tau = stats.kendalltau(x.to_numpy(), y.to_numpy(), nan_policy="omit")
    return {
        "theil_sen_slope_per_decade": float(slope),
        "theil_sen_ci95_low": float(low),
        "theil_sen_ci95_high": float(high),
        "kendall_tau": float(tau.statistic),
        "kendall_p": float(tau.pvalue),
    }


def trend_by_kind(df: pd.DataFrame, column: str, label: str, kind: str) -> dict:
    if kind == "binary":
        return binary_trend(df, column, label)
    return linear_trend(df, column, label)


def endpoint_slope(df: pd.DataFrame, column: str, label: str, kind: str, query: str) -> tuple[float, float, int]:
    sub = df.query(query).copy()
    fit = trend_by_kind(sub, column, label, kind)
    return fit["slope_per_decade"], fit["p_hac12"], fit["n"]


def endpoint_month_slope(
    df: pd.DataFrame,
    column: str,
    label: str,
    kind: str,
    drop_first: int = 0,
    drop_last: int = 0,
) -> tuple[float, float, int]:
    sub = df.sort_values("date").copy()
    if drop_first:
        sub = sub.iloc[drop_first:]
    if drop_last:
        sub = sub.iloc[:-drop_last]
    fit = trend_by_kind(sub, column, label, kind)
    return fit["slope_per_decade"], fit["p_hac12"], fit["n"]


def moving_block_bootstrap_slope(
    df: pd.DataFrame,
    column: str,
    label: str,
    kind: str,
    reps: int = 500,
    block: int = 12,
) -> tuple[float, float]:
    sub = df.dropna(subset=[column]).sort_values("date").reset_index(drop=True)
    if len(sub) < max(36, block * 3):
        return np.nan, np.nan
    if kind == "binary":
        return np.nan, np.nan
    base_fit = sm.OLS(sub[column].astype(float), design(sub)).fit()
    fitted = np.asarray(base_fit.fittedvalues, dtype=float)
    resid = np.asarray(base_fit.resid, dtype=float)
    rng = np.random.default_rng(20260707)
    slopes = []
    starts = np.arange(0, len(sub) - block + 1)
    for _ in range(reps):
        pieces: list[np.ndarray] = []
        while sum(len(piece) for piece in pieces) < len(sub):
            start = int(rng.choice(starts))
            pieces.append(resid[start : start + block])
        boot = np.concatenate(pieces)[: len(sub)]
        sample = sub.copy()
        sample[column] = fitted + boot
        try:
            fit = sm.OLS(sample[column].astype(float), design(sample)).fit()
            slopes.append(float(fit.params["t_decade"]))
        except Exception:
            continue
    if len(slopes) < 30:
        return np.nan, np.nan
    return tuple(np.quantile(slopes, [0.025, 0.975]).astype(float))


def trend_robustness(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    specs = [
        ("continuous", "theta_gradient_med", "IGRA 700-925 hPa stability"),
        ("continuous", "era5_blh_m", "ERA5 boundary-layer height"),
        ("continuous", "regional_DUEXTTAU", "MERRA-2 dust extinction"),
    ]
    specs.extend(("binary", f"regime_{regime}", f"Regime: {regime}") for regime in REGIMES)
    for kind, column, label in specs:
        base = trend_by_kind(df, column, label, kind)
        no_2010_slope, no_2010_p, no_2010_n = endpoint_slope(df, column, label, kind, "year != 2010")
        no_2025_slope, no_2025_p, no_2025_n = endpoint_slope(df, column, label, kind, "year != 2025")
        core_slope, core_p, core_n = endpoint_slope(df, column, label, kind, "year != 2010 and year != 2025")
        no_first12_slope, no_first12_p, no_first12_n = endpoint_month_slope(df, column, label, kind, drop_first=12)
        no_last12_slope, no_last12_p, no_last12_n = endpoint_month_slope(df, column, label, kind, drop_last=12)
        no_first_last12_slope, no_first_last12_p, no_first_last12_n = endpoint_month_slope(
            df, column, label, kind, drop_first=12, drop_last=12
        )
        boot_low, boot_high = moving_block_bootstrap_slope(df, column, label, kind)
        row = {
            "metric_type": kind,
            "metric": label,
            "n": base["n"],
            "hac_slope_per_decade": base["slope_per_decade"],
            "hac_p": base["p_hac12"],
            "ar1_residual_rho": base.get("ar1_residual_rho"),
            "n_eff_ar1": base.get("n_eff_ar1"),
            "ar1_p": base.get("p_ar1"),
            "hac_ci95_low": base["ci95_low"],
            "hac_ci95_high": base["ci95_high"],
            "block_bootstrap_ci95_low": boot_low,
            "block_bootstrap_ci95_high": boot_high,
            "no_2010_n": no_2010_n,
            "no_2010_slope_per_decade": no_2010_slope,
            "no_2010_p": no_2010_p,
            "no_2025_n": no_2025_n,
            "no_2025_slope_per_decade": no_2025_slope,
            "no_2025_p": no_2025_p,
            "no_2010_2025_n": core_n,
            "no_2010_2025_slope_per_decade": core_slope,
            "no_2010_2025_p": core_p,
            "no_first12_n": no_first12_n,
            "no_first12_slope_per_decade": no_first12_slope,
            "no_first12_p": no_first12_p,
            "no_last12_n": no_last12_n,
            "no_last12_slope_per_decade": no_last12_slope,
            "no_last12_p": no_last12_p,
            "no_first_last12_n": no_first_last12_n,
            "no_first_last12_slope_per_decade": no_first_last12_slope,
            "no_first_last12_p": no_first_last12_p,
        }
        row.update(sen_kendall(df, column))
        rows.append(row)
    return add_fdr(pd.DataFrame(rows), "hac_p", "hac_q_fdr")


def product_period_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    windows = [
        ("joined_full_2010_2025", "date >= '2010-01-01' and date <= '2025-12-31'"),
        ("caliop_overlap_2010_2023", "date >= '2010-01-01' and date <= '2023-06-30'"),
        ("aeronet_dushanbe_overlap_2010_2022", "date >= '2010-01-01' and date <= '2022-12-31'"),
        ("post_2015_2015_2025", "date >= '2015-01-01' and date <= '2025-12-31'"),
    ]
    specs = [
        ("continuous", "theta_gradient_med", "IGRA 700-925 hPa stability"),
        ("continuous", "era5_blh_m", "ERA5 boundary-layer height"),
        ("continuous", "regional_DUEXTTAU", "MERRA-2 dust extinction"),
        ("binary", "stagnation_extreme", "Compound stable/shallow-mixing extreme"),
    ]
    for period, query in windows:
        sub = df.query(query).copy()
        for kind, column, label in specs:
            if column not in sub:
                continue
            fit = trend_by_kind(sub, column, label, kind)
            rows.append(
                {
                    "period": period,
                    "metric_type": kind,
                    "metric": label,
                    "n": fit["n"],
                    "slope_per_decade": fit["slope_per_decade"],
                    "hac_p": fit["p_hac12"],
                    "ar1_p": fit.get("p_ar1"),
                    "ci95_low": fit["ci95_low"],
                    "ci95_high": fit["ci95_high"],
                    "change_abs": fit["change_abs"],
                    "odds_ratio_per_decade": fit["odds_ratio_per_decade"],
                }
            )

    modis_path = BASE_DIR / "Data" / "modis" / "modis_snow_albedo_monthly_2000_2025.csv"
    if modis_path.exists():
        modis = add_time(pd.read_csv(modis_path))
        for domain in ["central_asia", "pamir", "tien_shan"]:
            domain_df = modis[modis["domain"].eq(domain)].copy()
            for column, label in [
                ("mcd43_wsa_shortwave_albedo", "MODIS white-sky shortwave albedo"),
                ("modis_snow_cover_fraction", "MODIS snow-cover fraction"),
                ("modis_snow_albedo_fraction", "MODIS snow-pixel albedo"),
            ]:
                fit = linear_trend(domain_df, column, f"{label}: {domain}")
                rows.append(
                    {
                        "period": "modis_full_2000_2025",
                        "metric_type": "continuous",
                        "metric": f"{label}: {domain}",
                        "n": fit["n"],
                        "slope_per_decade": fit["slope_per_decade"],
                        "hac_p": fit["p_hac12"],
                        "ar1_p": fit.get("p_ar1"),
                        "ci95_low": fit["ci95_low"],
                        "ci95_high": fit["ci95_high"],
                        "change_abs": np.nan,
                        "odds_ratio_per_decade": np.nan,
                    }
                )
    return add_fdr(pd.DataFrame(rows), "hac_p", "hac_q_fdr")


def station_trend_robustness(df: pd.DataFrame) -> pd.DataFrame:
    if not STATION_MONTHLY_PATH.exists():
        return pd.DataFrame()
    start, end = df["date"].min(), df["date"].max()
    station = add_time(pd.read_csv(STATION_MONTHLY_PATH))
    station = station[(station["date"] >= start) & (station["date"] <= end)].copy()
    rows = []
    for station_id, group in station.groupby("station_id"):
        if len(group.dropna(subset=["theta_gradient_med"])) < 36:
            continue
        label = f"Station trend: {station_id}"
        fit = linear_trend(group, "theta_gradient_med", label)
        row = {
            "metric_type": "station_continuous",
            "metric": label,
            "station_id": station_id,
            "n": fit["n"],
            "hac_slope_per_decade": fit["slope_per_decade"],
            "hac_p": fit["p_hac12"],
            "hac_ci95_low": fit["ci95_low"],
            "hac_ci95_high": fit["ci95_high"],
            "robustness_type": "station_level",
        }
        row.update(sen_kendall(group, "theta_gradient_med"))
        rows.append(row)
    for station_id in sorted(station["station_id"].dropna().unique()):
        reduced = station[station["station_id"].ne(station_id)]
        agg = (
            reduced.groupby("month", as_index=False)
            .agg(theta_gradient_med=("theta_gradient_med", "median"), stations=("station_id", "nunique"))
            .query("stations > 0")
        )
        if len(agg) < 36:
            continue
        agg = add_time(agg)
        label = f"IGRA leave-one-station-out: {station_id}"
        fit = linear_trend(agg, "theta_gradient_med", label)
        row = {
            "metric_type": "station_continuous",
            "metric": label,
            "station_id": station_id,
            "n": fit["n"],
            "hac_slope_per_decade": fit["slope_per_decade"],
            "hac_p": fit["p_hac12"],
            "hac_ci95_low": fit["ci95_low"],
            "hac_ci95_high": fit["ci95_high"],
            "robustness_type": "leave_one_station_out",
        }
        row.update(sen_kendall(agg, "theta_gradient_med"))
        rows.append(row)
    return add_fdr(pd.DataFrame(rows), "hac_p", "hac_q_fdr")


def max_split_stat(values: np.ndarray, min_segment: int = 36) -> tuple[int, float]:
    best_idx, best_stat = min_segment, -np.inf
    for idx in range(min_segment, len(values) - min_segment + 1):
        left, right = values[:idx], values[idx:]
        pooled = np.sqrt(left.var(ddof=1) / len(left) + right.var(ddof=1) / len(right))
        stat = abs(right.mean() - left.mean()) / pooled if pooled > 0 else 0.0
        if stat > best_stat:
            best_idx, best_stat = idx, stat
    return best_idx, float(best_stat)


def block_shuffle(values: np.ndarray, rng: np.random.Generator, block: int = 12) -> np.ndarray:
    blocks = [values[i : i + block] for i in range(0, len(values), block)]
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])


def changepoint(df: pd.DataFrame, values: pd.Series, label: str, kind: str, permutations: int = 2000) -> dict:
    sub = df.loc[values.notna(), ["month"]].copy()
    arr = values.dropna().astype(float).to_numpy()
    idx, stat = max_split_stat(arr)
    rng = np.random.default_rng(20260706)
    null = np.array([max_split_stat(block_shuffle(arr, rng))[1] for _ in range(permutations)])
    p_value = (1 + np.sum(null >= stat)) / (permutations + 1)
    return {
        "metric_type": kind,
        "metric": label,
        "n": len(arr),
        "break_after_month": sub.iloc[idx - 1]["month"],
        "break_before_month": sub.iloc[idx]["month"],
        "before_mean": arr[:idx].mean(),
        "after_mean": arr[idx:].mean(),
        "difference_after_minus_before": arr[idx:].mean() - arr[:idx].mean(),
        "pre_post_cohen_d": (arr[idx:].mean() - arr[:idx].mean())
        / np.sqrt(((arr[:idx].var(ddof=1) + arr[idx:].var(ddof=1)) / 2)),
        "max_split_stat": stat,
        "block_permutation_p": p_value,
    }


def annual_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, group in df.groupby("year"):
        row = {
            "year": year,
            "months": len(group),
            "theta_gradient_anom_mean_K": group["theta_gradient_anom"].mean(),
            "era5_blh_anom_mean_m": group["era5_blh_anom"].mean(),
            "stagnation_extreme_fraction": group["stagnation_extreme"].mean(),
        }
        for regime in REGIMES:
            row[f"{regime}_fraction"] = group["regime"].eq(regime).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def cohen_kappa(a: pd.Series, b: pd.Series, labels: list[str]) -> float:
    a = a.astype(str).to_numpy()
    b = b.astype(str).to_numpy()
    n = len(a)
    if n == 0:
        return np.nan
    observed = float(np.mean(a == b))
    expected = 0.0
    for label in labels:
        expected += float(np.mean(a == label) * np.mean(b == label))
    return (observed - expected) / (1 - expected) if expected < 1 else np.nan


AERONET_CLASSIFIER_COLUMNS = [
    "FineModeFraction_500nm[eta]",
    "Fine_Mode_AOD_500nm[tau_f]",
    "Coarse_Mode_AOD_500nm[tau_c]",
    "Total_AOD_500nm[tau_a]",
]
MERRA_CLASSIFIER_COLUMNS = [
    "merra_fine_fraction",
    "merra_fine_exttau",
    "regional_DUEXTTAU",
    "regional_TOTEXTTAU",
]
CALIOP_CLASSIFIER_COLUMNS = ["regional_dust_aod", "regional_polluted_dust_aod"]


def classify_variant(
    monthly: pd.DataFrame,
    high_quantile: float = 0.75,
    low_quantile: float = 0.25,
    masked_columns: list[str] | None = None,
    filter_mask: pd.Series | None = None,
) -> pd.DataFrame:
    work = monthly.copy()
    if filter_mask is not None:
        work = work.loc[filter_mask].copy()
    for column in masked_columns or []:
        if column in work:
            work[column] = np.nan
    return classify_regimes(work, high_quantile=high_quantile, low_quantile=low_quantile, write_thresholds=False)


def classifier_sensitivity(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    monthly = pd.read_csv(BASE_MONTHLY_PATH)
    variants = {
        "threshold_70_30": classify_variant(monthly, high_quantile=0.70, low_quantile=0.30),
        "no_aeronet": classify_variant(monthly, masked_columns=AERONET_CLASSIFIER_COLUMNS),
        "no_merra2": classify_variant(monthly, masked_columns=MERRA_CLASSIFIER_COLUMNS),
        "no_caliop": classify_variant(monthly, masked_columns=CALIOP_CLASSIFIER_COLUMNS),
        "caliop_period_only": classify_variant(monthly, filter_mask=monthly["regional_dust_aod"].notna()),
        "aeronet_period_only": classify_variant(monthly, filter_mask=monthly["FineModeFraction_500nm[eta]"].notna()),
        "merra2_dust_only": classify_variant(
            monthly,
            masked_columns=["Coarse_Mode_AOD_500nm[tau_c]", "regional_dust_aod", "regional_polluted_dust_aod"],
        ),
    }
    base = df[["month", "regime"]].rename(columns={"regime": "default_regime"})
    summary_rows = []
    confusion_rows = []
    trend_rows = []
    for name, variant in variants.items():
        joined = base.merge(variant[["month", "regime"]], on="month", how="inner")
        joined = joined.rename(columns={"regime": "variant_regime"})
        n = len(joined)
        agreement = float(joined["default_regime"].eq(joined["variant_regime"]).mean()) if n else np.nan
        row = {
            "variant": name,
            "n": n,
            "agreement_with_default": agreement,
            "cohen_kappa": cohen_kappa(joined["default_regime"], joined["variant_regime"], REGIMES),
            "high_quantile": 0.70 if name == "threshold_70_30" else 0.75,
            "low_quantile": 0.30 if name == "threshold_70_30" else 0.25,
        }
        for regime in REGIMES:
            row[f"default_{regime}_months"] = int(joined["default_regime"].eq(regime).sum())
            row[f"variant_{regime}_months"] = int(joined["variant_regime"].eq(regime).sum())
        summary_rows.append(row)
        confusion = pd.crosstab(joined["default_regime"], joined["variant_regime"]).reindex(index=REGIMES, columns=REGIMES, fill_value=0)
        for default_regime in REGIMES:
            for variant_regime in REGIMES:
                confusion_rows.append(
                    {
                        "variant": name,
                        "default_regime": default_regime,
                        "variant_regime": variant_regime,
                        "months": int(confusion.loc[default_regime, variant_regime]),
                    }
                )
        variant_time = add_time(variant)
        for regime in REGIMES:
            column = f"regime_{regime}"
            variant_time[column] = variant_time["regime"].eq(regime).astype(int)
            fit = binary_trend(variant_time, column, f"Regime: {regime}")
            trend_rows.append(
                {
                    "variant": name,
                    "regime": regime,
                    "n": fit["n"],
                    "slope_per_decade": fit["slope_per_decade"],
                    "p_hac12": fit["p_hac12"],
                    "change_abs": fit["change_abs"],
                    "odds_ratio_per_decade": fit["odds_ratio_per_decade"],
                }
            )
    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(confusion_rows),
        add_fdr(pd.DataFrame(trend_rows), "p_hac12", "q_fdr"),
    )


def plot(df: pd.DataFrame, trends: pd.DataFrame, annual: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=300, constrained_layout=True)

    axes[0].plot(annual["year"], annual["theta_gradient_anom_mean_K"], marker="o", color="#2f5d8c", label="IGRA stability")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_ylabel("Annual mean anomaly")
    axes[0].set_xlabel("Year")
    axes[0].set_title("Deseasonalized stability")
    row = trends[trends["metric"].eq("IGRA 700-925 hPa stability")].iloc[0]
    p_text = "p<0.001" if row.p_hac12 < 0.001 else f"p={row.p_hac12:.3f}"
    axes[0].text(
        0.02,
        0.95,
        f"{row.slope_per_decade:+.2f} K decade$^{{-1}}$\nHAC {p_text}",
        transform=axes[0].transAxes,
        va="top",
        ha="left",
    )

    x = annual["year"].to_numpy()
    bottom = np.zeros(len(annual))
    for regime in REGIMES:
        col = f"{regime}_fraction"
        values = annual[col].to_numpy()
        axes[1].bar(x, values, bottom=bottom, width=0.82, color=COLORS[regime], label=regime)
        bottom += values
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Annual regime fraction")
    axes[1].set_xlabel("Year")
    axes[1].set_title("Regime occurrence")
    axes[1].legend(frameon=False, fontsize=6, ncol=1, bbox_to_anchor=(1.02, 1.0), loc="upper left")

    for idx, ax in enumerate(axes):
        ax.grid(alpha=0.22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(-0.12, 1.04, chr(97 + idx), transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.savefig(FIGURE_OUT, bbox_inches="tight")
    fig.savefig(FIGURE_PDF_OUT, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    df = add_time(pd.read_csv(REGIME_PATH))
    df["theta_gradient_anom"] = month_anomaly(df, "theta_gradient_med")
    df["era5_blh_anom"] = month_anomaly(df, "era5_blh_m")
    df["merra_dust_anom"] = month_anomaly(df, "regional_DUEXTTAU")
    df["stagnation_extreme"] = (
        (df["theta_gradient_med"] >= df["theta_gradient_med"].quantile(0.90))
        & (df["era5_dushanbe_blh_m"] <= df["era5_dushanbe_blh_m"].quantile(0.10))
    ).astype(int)
    for regime in REGIMES:
        df[f"regime_{regime}"] = df["regime"].eq(regime).astype(int)

    trends = [
        linear_trend(df, "theta_gradient_med", "IGRA 700-925 hPa stability"),
        linear_trend(df, "era5_blh_m", "ERA5 boundary-layer height"),
        linear_trend(df, "regional_DUEXTTAU", "MERRA-2 dust extinction"),
        binary_trend(df, "stagnation_extreme", "Compound stable/shallow-mixing extreme"),
    ]
    trends.extend(binary_trend(df, f"regime_{regime}", f"Regime: {regime}") for regime in REGIMES)
    trend_df = add_fdr(pd.DataFrame(trends), "p_hac12", "q_fdr")
    trend_df.to_csv(TREND_OUT, index=False)

    robustness = trend_robustness(df)
    station_robustness = station_trend_robustness(df)
    if not station_robustness.empty:
        robustness = pd.concat([robustness.assign(robustness_type="core_metric"), station_robustness], ignore_index=True, sort=False)
    robustness = add_fdr(robustness, "kendall_p", "kendall_q_fdr")
    robustness.to_csv(TREND_ROBUSTNESS_OUT, index=False)
    product_period_sensitivity(df).to_csv(PRODUCT_PERIOD_OUT, index=False)

    sensitivity, confusion, sensitivity_trends = classifier_sensitivity(df)
    sensitivity.to_csv(CLASSIFIER_SENSITIVITY_OUT, index=False)
    confusion.to_csv(CLASSIFIER_CONFUSION_OUT, index=False)
    sensitivity_trends.to_csv(CLASSIFIER_TRENDS_OUT, index=False)

    cp_rows = [
        changepoint(df, df["theta_gradient_anom"], "IGRA stability anomaly", "continuous"),
        changepoint(df, df["era5_blh_anom"], "ERA5 BLH anomaly", "continuous"),
        changepoint(df, df["merra_dust_anom"], "MERRA-2 dust anomaly", "continuous"),
        changepoint(df, df["stagnation_extreme"], "Compound stable/shallow-mixing extreme", "binary"),
    ]
    cp_rows.extend(changepoint(df, df[f"regime_{regime}"], f"Regime: {regime}", "binary") for regime in REGIMES)
    pd.DataFrame(cp_rows).to_csv(CHANGEPOINT_OUT, index=False)

    annual = annual_summary(df)
    annual.to_csv(ANNUAL_OUT, index=False)
    plot(df, trend_df, annual)

    assert TREND_OUT.exists() and TREND_OUT.stat().st_size > 0
    assert CHANGEPOINT_OUT.exists() and CHANGEPOINT_OUT.stat().st_size > 0
    assert ANNUAL_OUT.exists() and ANNUAL_OUT.stat().st_size > 0
    assert TREND_ROBUSTNESS_OUT.exists() and TREND_ROBUSTNESS_OUT.stat().st_size > 0
    assert PRODUCT_PERIOD_OUT.exists() and PRODUCT_PERIOD_OUT.stat().st_size > 0
    assert CLASSIFIER_SENSITIVITY_OUT.exists() and CLASSIFIER_SENSITIVITY_OUT.stat().st_size > 0
    assert CLASSIFIER_CONFUSION_OUT.exists() and CLASSIFIER_CONFUSION_OUT.stat().st_size > 0
    assert CLASSIFIER_TRENDS_OUT.exists() and CLASSIFIER_TRENDS_OUT.stat().st_size > 0
    assert FIGURE_OUT.exists() and FIGURE_OUT.stat().st_size > 0
    print(trend_df[["metric", "n", "slope_per_decade", "p_hac12", "change_abs", "odds_ratio_per_decade"]].to_string(index=False))


if __name__ == "__main__":
    main()
