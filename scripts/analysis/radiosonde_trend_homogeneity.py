"""Station-composition robustness for the 700-925 hPa stability trend.

The headline regional-median trend can be biased if station composition changes
over the study window. In this record the count jumps from 4 stations (<=2010) to
6 (2011+), so we test the trend against that concern directly, per the reviewer:
  (1) a station fixed-effects panel model (controls for which stations are present);
  (2) a common-station panel restricted to stations with near-complete coverage;
  (3) per-station trends (sign consistency across locations).
Panel HAC(12) sums score contributions by calendar month before applying the
Bartlett kernel (Driscoll--Kraay); station clustering is a separate sensitivity.
These are composition/dependence checks, not instrument homogenization.
"""
from __future__ import annotations

from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

BASE = Path(__file__).resolve().parents[2]
STATION = BASE / "outputs" / "tables" / "ingest" / "igra_station_monthly_metrics.csv"
OUT = BASE / "outputs" / "tables" / "validation" / "radiosonde_trend_homogeneity.csv"
DISCONTINUITY_OUT = BASE / "outputs" / "tables" / "validation" / "radiosonde_era5_discontinuity.csv"
ERA5_PRESSURE = BASE / "Data" / "era5" / "era5_central_asia_monthly_pressure_2010_2025.nc"
KAPPA = 0.2854  # same R/cp as the IGRA stability metric (process_near_space.py)
# NOAA station list of 2026-09-22: corrects ALMATY AS (KZM00036872) from 46.3636 N (earlier list
# and sounding headers) to 43.3636 N, the Almaty airport location.
STATION_LIST = BASE / "Data" / "igra" / "metadata" / "igra2-station-list_2026-09-22.txt"


def station_coordinates() -> pd.DataFrame:
    """Fixed-width IGRA2 station list; stations without coordinates are skipped."""
    rows = [(line[0:11], float(line[12:20]), float(line[21:30])) for line in STATION_LIST.read_text().splitlines()
            if line[12:20].strip() and line[21:30].strip()]
    return pd.DataFrame(rows, columns=["station", "station_lat", "station_lon"])


Y0, Y1 = "2010-07-01", "2025-10-31"


def wild_cluster_bootstrap_p(df, formula, term, B=2000, seed=0, max_exact_clusters=14):
    """Rademacher wild-cluster (by station) bootstrap p-value for H0: coef(term)=0.

    Appropriate when the number of clusters (stations) is small. Up to max_exact_clusters
    stations every sign vector is enumerated (2^14 = 16,384 refits); beyond that B random
    draws are used. Returns (p, number of sign vectors evaluated).
    """
    rng = np.random.default_rng(seed)
    full = smf.ols(formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["station"].values})
    t_obs = abs(full.params[term] / full.bse[term])
    # restricted model imposes H0 (drop the term), keep its fitted values + residuals
    restr_formula = formula.replace(term + " + ", "").replace(" + " + term, "")
    r = smf.ols(restr_formula, data=df).fit()
    yhat0 = r.fittedvalues.values
    resid0 = r.resid.values
    stations = df["station"].values
    uniq = np.unique(stations)
    count = 0
    # With six stations there are only 64 distinct sign vectors. Enumerate them
    # instead of reporting Monte Carlo precision finer than the resampling support.
    exact = len(uniq) <= max_exact_clusters
    vectors = list(product((-1., 1.), repeat=len(uniq))) if exact else rng.choice([-1., 1.], size=(B, len(uniq)))
    for vector in vectors:
        signs = dict(zip(uniq, vector))
        w_signs = np.array([signs[s] for s in stations])
        y_star = yhat0 + resid0 * w_signs
        d2 = df.copy(); d2["_y"] = y_star
        f2 = formula.replace("theta_gradient_med", "_y")
        fit = smf.ols(f2, data=d2).fit(cov_type="cluster", cov_kwds={"groups": stations})
        t_star = abs(fit.params[term] / fit.bse[term])
        if t_star >= t_obs - 1e-10:
            count += 1
    return float(count / len(vectors) if exact else (count + 1) / (B + 1)), len(vectors)


def calendar_panel_fit(formula, data):
    """HAC on calendar-month score sums, not arbitrary adjacent panel rows.

    https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_nw_groupsum.html
    """
    months = pd.PeriodIndex(data["month"], freq="M").asi8
    return smf.ols(formula, data=data).fit(
        cov_type="hac-groupsum", cov_kwds={"time": months - months.min(), "maxlags": 12,
                                          "use_correction": "hac", "df_correction": False})


def era5_station_series(stations: pd.DataFrame) -> pd.DataFrame:
    """ERA5 monthly-mean theta700 - theta925 at the grid point nearest each radiosonde station."""
    import xarray as xr
    with xr.open_dataset(ERA5_PRESSURE) as ds:
        theta = ds["t"] * (1000.0 / ds["pressure_level"]) ** KAPPA
        gradient = (theta.sel(pressure_level=700) - theta.sel(pressure_level=925)).load()
    frames = []
    for row in stations.itertuples():
        series = gradient.sel(latitude=row.station_lat, longitude=row.station_lon, method="nearest").to_series()
        frames.append(pd.DataFrame({"station": row.station, "month": pd.to_datetime(series.index).strftime("%Y-%m"),
                                    "era5_theta_gradient": series.to_numpy()}))
    return pd.concat(frames, ignore_index=True)


def max_split(values: np.ndarray, min_segment: int = 36) -> tuple[int, float]:
    """Single break maximising the standardized mean shift (as in regime_change_analysis.py)."""
    best_idx, best_stat = min_segment, -np.inf
    for idx in range(min_segment, len(values) - min_segment + 1):
        left, right = values[:idx], values[idx:]
        pooled = np.sqrt(left.var(ddof=1) / len(left) + right.var(ddof=1) / len(right))
        stat = abs(right.mean() - left.mean()) / pooled if pooled > 0 else 0.0
        if stat > best_stat:
            best_idx, best_stat = idx, stat
    return best_idx, float(best_stat)


def difference_breakpoint(values: np.ndarray, permutations: int = 2000, seed: int = 20260922) -> tuple[int, float, float]:
    """Break in a deseasonalized IGRA-minus-ERA5 series; p from 12-value block permutations."""
    idx, stat = max_split(values)
    rng = np.random.default_rng(seed)
    blocks = [values[i:i + 12] for i in range(0, len(values), 12)]
    null = np.empty(permutations)
    for k in range(permutations):
        null[k] = max_split(np.concatenate([blocks[i] for i in rng.permutation(len(blocks))]))[1]
    return idx, stat, float((1 + np.sum(null >= stat)) / (permutations + 1))


def era5_discontinuity(w: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare each station with collocated ERA5 and test the difference series for a break.

    ERA5 assimilates these soundings after its own radiosonde bias adjustment, so it is a
    reference for station-specific discontinuities, not an independent climate record.
    """
    stations = w.groupby("station")[["station_name"]].first().reset_index().merge(station_coordinates(), on="station")
    if len(stations) != w.station.nunique():
        raise ValueError("Station missing from the IGRA station list")
    joined = w.merge(era5_station_series(stations), on=["station", "month"], how="left")
    if joined["era5_theta_gradient"].isna().any():
        raise ValueError("ERA5 missing for some station-months")
    joined["difference"] = joined["theta_gradient_med"] - joined["era5_theta_gradient"]
    rows = []
    adjusted = joined.copy()
    n_tested = int((joined.groupby("station").size() >= 84).sum())  # Bonferroni over stations with a break test
    for station, g in joined.sort_values("month").groupby("station"):
        g = g.copy()
        g["difference_anom"] = g["difference"] - g.groupby("cmonth")["difference"].transform("mean")
        fits = {}
        for column in ["theta_gradient_med", "era5_theta_gradient", "difference"]:
            X = sm.add_constant(pd.concat([g[["t_decade"]].astype(float),
                                           pd.get_dummies(g["cmonth"], drop_first=True).astype(float)], axis=1))
            fits[column] = sm.OLS(g[column].astype(float), X).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
        values = g["difference_anom"].to_numpy(float)
        idx, stat, p_break = difference_breakpoint(values) if len(values) >= 84 else (None, np.nan, np.nan)
        shift = float(values[idx:].mean() - values[:idx].mean()) if idx else np.nan
        significant = bool(p_break < 0.05 / n_tested) if idx else False
        if significant:
            before = adjusted["station"].eq(station) & adjusted["month"].lt(g["month"].iloc[idx])
            adjusted.loc[before, "theta_gradient_med"] += shift
        ci = fits["difference"].conf_int().loc["t_decade"]
        rows.append({"station": station, "station_name": g["station_name"].iloc[0].strip(), "n": len(g),
                     "igra_slope_K_per_decade": float(fits["theta_gradient_med"].params["t_decade"]),
                     "era5_slope_K_per_decade": float(fits["era5_theta_gradient"].params["t_decade"]),
                     "difference_slope_K_per_decade": float(fits["difference"].params["t_decade"]),
                     "difference_slope_ci95_low": float(ci[0]), "difference_slope_ci95_high": float(ci[1]),
                     "difference_slope_p_hac12": float(fits["difference"].pvalues["t_decade"]),
                     "corr_igra_era5_anomaly": float(np.corrcoef(
                         g["theta_gradient_med"] - g.groupby("cmonth")["theta_gradient_med"].transform("mean"),
                         g["era5_theta_gradient"] - g.groupby("cmonth")["era5_theta_gradient"].transform("mean"))[0, 1]),
                     "break_after_month": g["month"].iloc[idx - 1] if idx else None,
                     "break_shift_K": shift, "break_stat": stat, "break_p_block_permutation": p_break,
                     "break_significant_bonferroni": significant})
    return pd.DataFrame(rows), adjusted


def main() -> None:
    d = pd.read_csv(STATION).dropna(subset=["theta_gradient_med"]).copy()
    d["date"] = pd.to_datetime(d["month"] + "-01")
    w = d[(d.date >= pd.Timestamp(Y0)) & (d.date <= pd.Timestamp(Y1))].copy()
    w["t_decade"] = (w["date"].dt.year + (w["date"].dt.month - 1) / 12.0 - 2010.5) / 10.0
    w["cmonth"] = w["date"].dt.month.astype(str)
    w["station"] = w["station_id"].astype(str)

    rows = []

    # (1) station fixed-effects panel (controls for composition) + calendar-month FE.
    # Report three dependence-robust inferences because a 6-station panel has both
    # serial (within-station, over time) and cross-sectional dependence:
    #   HAC(12); cluster-robust by station; and a wild-cluster bootstrap by station
    #   (the last is the safest with only ~6 clusters).
    design = "theta_gradient_med ~ t_decade + C(station) + C(cmonth)"
    m = calendar_panel_fit(design, w)
    mcl = smf.ols(design, data=w).fit(cov_type="cluster",
                                      cov_kwds={"groups": w["station"].values})
    ci = m.conf_int().loc["t_decade"]; cicl = mcl.conf_int().loc["t_decade"]
    b_hat = float(m.params["t_decade"])
    p_wild, n_vectors = wild_cluster_bootstrap_p(w, design, "t_decade")
    rows.append({"model": "station_fixed_effects_panel", "n": int(m.nobs),
                 "n_stations": w.station.nunique(), "slope_K_per_decade": round(b_hat, 3),
                 "ci95_low": round(float(ci[0]), 3), "ci95_high": round(float(ci[1]), 3),
                 "p_hac12": float(m.pvalues["t_decade"]),
                 "ci95_low_stationcluster": round(float(cicl[0]), 3),
                 "ci95_high_stationcluster": round(float(cicl[1]), 3),
                 "p_wildcluster_station": p_wild,
                 "primary_covariance": "calendar-month score-sum HAC(12)",
                 "wild_sign_vectors": n_vectors,
                 "homogenized": False})

    # (2) common-station panel: stations covering >=95% of the 184 study months
    nmax = w.month.nunique()
    cov = w.groupby("station").month.nunique()
    common = cov[cov >= 0.95 * nmax].index.tolist()
    wc = w[w.station.isin(common)]
    mc = calendar_panel_fit("theta_gradient_med ~ t_decade + C(station) + C(cmonth)", wc)
    cic = mc.conf_int().loc["t_decade"]
    rows.append({"model": "common_station_panel", "n": int(mc.nobs), "n_stations": len(common),
                 "slope_K_per_decade": round(float(mc.params["t_decade"]), 3),
                 "ci95_low": round(float(cic[0]), 3), "ci95_high": round(float(cic[1]), 3),
                 "p_hac12": float(mc.pvalues["t_decade"])})

    # ERA5 reference: identical station-months, and IGRA with ERA5-detected breaks removed.
    station_table, adjusted = era5_discontinuity(w)
    station_table.to_csv(DISCONTINUITY_OUT, index=False)
    era5_panel = w.merge(adjusted[["station", "month", "era5_theta_gradient"]], on=["station", "month"])
    era5_panel["theta_gradient_med"] = era5_panel["era5_theta_gradient"]
    for label, frame in [("era5_collocated_station_panel", era5_panel), ("igra_era5_break_adjusted_panel", adjusted)]:
        fit = calendar_panel_fit(design, frame)
        cif = fit.conf_int().loc["t_decade"]
        rows.append({"model": label, "n": int(fit.nobs), "n_stations": frame.station.nunique(),
                     "slope_K_per_decade": round(float(fit.params["t_decade"]), 3),
                     "ci95_low": round(float(cif[0]), 3), "ci95_high": round(float(cif[1]), 3),
                     "p_hac12": float(fit.pvalues["t_decade"]),
                     "p_wildcluster_station": wild_cluster_bootstrap_p(frame, design, "t_decade")[0],
                     "primary_covariance": "calendar-month score-sum HAC(12)",
                     "homogenized": label.startswith("igra_era5")})

    # Every in-domain IGRA station with valid 700/925 hPa pairs (extended network), and ERA5 there.
    e = pd.read_csv(BASE / "outputs" / "tables" / "ingest" / "igra_extended_station_monthly_metrics.csv").dropna(subset=["theta_gradient_med"])
    e["date"] = pd.to_datetime(e["month"] + "-01")
    e = e[(e.date >= pd.Timestamp(Y0)) & (e.date <= pd.Timestamp(Y1))].copy()
    e["t_decade"] = (e["date"].dt.year + (e["date"].dt.month - 1) / 12.0 - 2010.5) / 10.0
    e["cmonth"] = e["date"].dt.month.astype(str)
    e["station"] = e["station_id"].astype(str)
    extended_table, extended_adjusted = era5_discontinuity(e)
    extended_table.to_csv(DISCONTINUITY_OUT.with_name("radiosonde_era5_discontinuity_extended_network.csv"), index=False)
    extended_era5 = e.merge(extended_adjusted[["station", "month", "era5_theta_gradient"]], on=["station", "month"])
    extended_era5["theta_gradient_med"] = extended_era5["era5_theta_gradient"]
    for label, frame in [("extended_network_station_panel", e), ("extended_network_era5_collocated_panel", extended_era5),
                         ("extended_network_era5_break_adjusted_panel", extended_adjusted)]:
        fit = calendar_panel_fit(design, frame)
        cif = fit.conf_int().loc["t_decade"]
        rows.append({"model": label, "n": int(fit.nobs), "n_stations": frame.station.nunique(),
                     "slope_K_per_decade": round(float(fit.params["t_decade"]), 3),
                     "ci95_low": round(float(cif[0]), 3), "ci95_high": round(float(cif[1]), 3),
                     "p_hac12": float(fit.pvalues["t_decade"]),
                     "primary_covariance": "calendar-month score-sum HAC(12)", "homogenized": "break_adjusted" in label})

    # Domain-mean ERA5 700-925 hPa stability (the published regional ERA5 counterpart), same window.
    joined = pd.read_csv(BASE / "outputs" / "tables" / "validation" / "reanalysis_validation_monthly.csv")
    joined = joined[(joined.month >= Y0[:7]) & (joined.month <= Y1[:7])].dropna(subset=["era5_theta_gradient_700_925_K"])
    joined["t_decade"] = (pd.to_datetime(joined.month).dt.year + (pd.to_datetime(joined.month).dt.month - 1) / 12 - 2010.5) / 10
    joined["cmonth"] = pd.to_datetime(joined.month).dt.month.astype(str)
    fit = smf.ols("era5_theta_gradient_700_925_K ~ t_decade + C(cmonth)", data=joined).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
    cif = fit.conf_int().loc["t_decade"]
    rows.append({"model": "era5_domain_mean_series", "n": int(fit.nobs), "n_stations": 0,
                 "slope_K_per_decade": round(float(fit.params["t_decade"]), 3), "ci95_low": round(float(cif[0]), 3),
                 "ci95_high": round(float(cif[1]), 3), "p_hac12": float(fit.pvalues["t_decade"])})

    # (3) per-station trends (sign consistency)
    for st, g in w.groupby("station"):
        if g.month.nunique() < 60:
            continue
        gg = g.copy()
        X = sm.add_constant(pd.concat([gg[["t_decade"]].astype(float),
                                       pd.get_dummies(gg["cmonth"], drop_first=True).astype(float)], axis=1))
        fit = sm.OLS(gg["theta_gradient_med"].astype(float), X).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
        ci = fit.conf_int().loc["t_decade"]
        rows.append({"model": f"station_{g['station_name'].iloc[0].strip()}", "n": int(fit.nobs), "n_stations": 1,
                     "slope_K_per_decade": round(float(fit.params["t_decade"]), 3),
                     "ci95_low": round(float(ci[0]), 3), "ci95_high": round(float(ci[1]), 3),
                     "p_hac12": float(fit.pvalues["t_decade"])})

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    pd.set_option("display.width", 160)
    print(out.to_string(index=False))
    print(f"\nwrote {OUT}")

    # sign consistency of individual stations
    perst = out[out.model.str.startswith("station_") & (out.n_stations == 1)]
    neg = (perst.slope_K_per_decade < 0).sum()
    print(f"\nper-station: {neg}/{len(perst)} stations show a negative (decreasing) stability trend")

    # Validate finite estimates; a scientifically different sign is not a failure.
    fe = out.loc[out.model == "station_fixed_effects_panel", "slope_K_per_decade"].iloc[0]
    cp = out.loc[out.model == "common_station_panel", "slope_K_per_decade"].iloc[0]
    assert np.isfinite(fe) and np.isfinite(cp), "panel estimates must be finite"
    print("self-checks passed")


if __name__ == "__main__":
    from reproducibility import write_run_record
    main()
    write_run_record(OUT.with_suffix(".run.json"), [STATION, STATION_LIST, ERA5_PRESSURE, Path(__file__)], seed=0,
                     specification="2010-07..2025-10; station and calendar-month fixed effects; calendar-month score-sum HAC(12); station-cluster sensitivity; exact null-imposed Rademacher wild bootstrap (64 sign vectors) with identically studentized statistics. Composition sensitivity, not homogenization.")
