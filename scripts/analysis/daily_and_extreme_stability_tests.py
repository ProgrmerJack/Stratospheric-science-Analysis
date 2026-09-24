"""Two further tests of the central null: synoptic (daily) coupling and extreme-stability months.

Pre-specified plan (fixed and committed before either test was run on the data):

Part A - daily scale. Question: is there a positive association between lower-tropospheric stability
and the Dushanbe fine-mode fraction at daily (synoptic) time scales that monthly means could hide?
Inputs: Dushanbe AERONET V3 SDA Level 2.0 daily averages, 1 July 2010 to 31 December 2022
(Data/aeronet/SDA/daily/); daily regional stability = median across the six index stations of each
station's daily median theta700 - theta925 (00 and 12 UTC soundings, exact standard levels, parser of
process_near_space.py). Sensitivity: days with at least four stations. Anomalies: D2 removes a
three-harmonic day-of-year climatology fitted to each series; D3 removes each calendar month-year mean
(synoptic variability only). Lags: stability on the same day (lag 0) and on the previous day (lag 1).
Statistic: Pearson r on matched days; 95% interval from 5000 resamples of whole calendar years
(seed 20260924). Criterion: the conclusion extends to daily scale if no D2 or D3 correlation (lag 0
or 1) is positive with an interval excluding zero; it is qualified if any is.

Part B - extreme months. Question: is the fine-mode fraction higher in the months with the most stable
anomalies, a non-linear effect a correlation could miss? Inputs: calendar-month anomalies of the
regional index (theta_gradient_med) and the Dushanbe fine-mode fraction (reanalysis_validation_monthly.csv),
months with both (n = 121). E1: mean fine-fraction anomaly in the top tercile of stability anomalies
minus the other months; E2: top decile minus the rest; P values from 10,000 permutations of the stability
anomalies within calendar months (seed 20260924), two-sided. E3: Spearman rank correlation of the
anomalies with a year-block interval (5000 resamples). Criterion: the conclusion is qualified if E1 or
E2 is positive with P < 0.05 or E3 is positive with an interval excluding zero.

All results are reported whatever the outcome.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import process_near_space as pns  # noqa: E402
from reproducibility import write_run_record  # noqa: E402

BASE = Path(__file__).resolve().parents[2]
DAILY_AERONET = BASE / "Data" / "aeronet" / "SDA" / "daily" / "Dushanbe_sda20_daily_20100701_20221231.csv"
JOINED = BASE / "outputs" / "tables" / "validation" / "reanalysis_validation_monthly.csv"
DAILY_OUT = BASE / "outputs" / "tables" / "validation" / "daily_stability_fine_fraction.csv"
SUMMARY_OUT = BASE / "outputs" / "tables" / "validation" / "daily_and_extreme_stability_tests.csv"
SEED = 20260924
FMF = "FineModeFraction_500nm[eta]"


def daily_stability() -> pd.DataFrame:
    stations = pns._fill_missing_elevations(pns.read_igra_station_list(pns.CURRENT_STATION_LIST_FILE),
                                            pns.read_igra_station_list(pns.STATION_LIST_FILE))
    inventory = pns._station_inventory(stations)
    use = inventory[inventory["file_available"] & inventory["in_central_asia"] & inventory["station_id"].isin(pns.IGRA_STATION_IDS)]
    frames = [pns.parse_igra_soundings(BASE / m["data_file"], m) for m in use.to_dict("records")]
    snd = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    snd = snd[pd.to_datetime(snd["datetime"]).dt.hour.isin([0, 12])]  # 00 and 12 UTC soundings, as planned
    snd["date"] = pd.to_datetime(snd["datetime"]).dt.normalize()
    station_day = snd.groupby(["station_id", "date"])["theta_gradient_700_925_K"].median().reset_index()
    regional = station_day.groupby("date").agg(stability=("theta_gradient_700_925_K", "median"),
                                                stations=("station_id", "nunique")).reset_index()
    return regional[(regional.date >= "2010-07-01") & (regional.date <= "2022-12-31")]


def harmonic_anomaly(dates: pd.Series, values: pd.Series, k: int = 3) -> np.ndarray:
    doy = dates.dt.dayofyear.to_numpy(float)
    cols = [np.ones_like(doy)]
    for h in range(1, k + 1):
        cols += [np.sin(2 * np.pi * h * doy / 365.25), np.cos(2 * np.pi * h * doy / 365.25)]
    X = np.column_stack(cols)
    y = values.to_numpy(float)
    ok = np.isfinite(y)
    beta, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    return y - X @ beta


def yearblock_corr(x: np.ndarray, y: np.ndarray, years: np.ndarray, rank: bool = False,
                   draws: int = 5000, seed: int = SEED) -> dict:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, years = x[ok], y[ok], years[ok]
    f = (lambda a, b: spearmanr(a, b)[0]) if rank else (lambda a, b: np.corrcoef(a, b)[0, 1])
    r = float(f(x, y))
    levels = np.unique(years)
    groups = [np.flatnonzero(years == v) for v in levels]
    rng = np.random.default_rng(seed)
    boot = np.empty(draws)
    for i in range(draws):
        idx = np.concatenate([groups[j] for j in rng.integers(len(levels), size=len(levels))])
        boot[i] = f(x[idx], y[idx])
    return {"n": int(ok.sum()), "years": len(levels), "r": r,
            "ci95_low": float(np.nanpercentile(boot, 2.5)), "ci95_high": float(np.nanpercentile(boot, 97.5))}


def within_month_permutation(stab: np.ndarray, fmf: np.ndarray, cal: np.ndarray, quantile: float,
                             perms: int = 10_000, seed: int = SEED) -> dict:
    def contrast(s):
        top = s >= np.quantile(s, quantile)
        return fmf[top].mean() - fmf[~top].mean(), int(top.sum())
    obs, n_top = contrast(stab)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(cal == c) for c in np.unique(cal)]
    null = np.empty(perms)
    for i in range(perms):
        s = stab.copy()
        for g in groups:
            s[g] = s[rng.permutation(g)]
        null[i] = contrast(s)[0]
    return {"n": len(stab), "n_top": n_top, "difference": float(obs),
            "p_two_sided": float((np.abs(null) >= abs(obs) - 1e-12).mean())}


def main() -> None:
    rows = []
    # ---- Part A: daily ----
    aer = pd.read_csv(DAILY_AERONET, parse_dates=["date"])[["date", FMF]]
    aer = aer[aer[FMF] > -900]
    stab = daily_stability()
    days = pd.DataFrame({"date": pd.date_range("2010-07-01", "2022-12-31", freq="D")})
    daily = days.merge(stab, on="date", how="left").merge(aer, on="date", how="left")
    daily["stability_lag1"] = daily["stability"].shift(1)
    daily["stations_lag1"] = daily["stations"].shift(1)
    for col in ("stability", "stability_lag1", FMF):
        daily[col + "_d2"] = harmonic_anomaly(daily["date"], daily[col])
        ym = daily["date"].dt.to_period("M")
        daily[col + "_d3"] = daily[col] - daily.groupby(ym)[col].transform("mean")
    daily.to_csv(DAILY_OUT, index=False)
    years = daily["date"].dt.year.to_numpy()
    for subset, mask in [("all_days", np.ones(len(daily), bool)),
                         ("ge4_stations", (daily["stations"] >= 4).to_numpy())]:
        for lag, sc in [(0, "stability"), (1, "stability_lag1")]:
            m = mask if lag == 0 else (daily["stations_lag1"] >= 4).to_numpy() if subset == "ge4_stations" else mask
            for kind, suffix in [("raw", ""), ("D2_seasonal_anomaly", "_d2"), ("D3_within_month_anomaly", "_d3")]:
                res = yearblock_corr(daily[sc + suffix].to_numpy()[m], daily[FMF + suffix].to_numpy()[m], years[m])
                rows.append({"part": "A_daily", "subset": subset, "lag_days": lag, "test": kind, **res})
    # ---- Part B: extreme months ----
    mon = pd.read_csv(JOINED)[["month", "theta_gradient_med", FMF]].dropna()
    cal = mon["month"].str.slice(5, 7)
    for c in ("theta_gradient_med", FMF):
        mon[c + "_anom"] = mon[c] - mon.groupby(cal)[c].transform("mean")
    s_anom, f_anom, cal_arr = mon["theta_gradient_med_anom"].to_numpy(), mon[FMF + "_anom"].to_numpy(), cal.to_numpy()
    rows.append({"part": "B_extremes", "test": "E1_top_tercile_minus_rest",
                 **within_month_permutation(s_anom, f_anom, cal_arr, 2 / 3)})
    rows.append({"part": "B_extremes", "test": "E2_top_decile_minus_rest",
                 **within_month_permutation(s_anom, f_anom, cal_arr, 0.9)})
    rows.append({"part": "B_extremes", "test": "E3_spearman_anomalies",
                 **yearblock_corr(s_anom, f_anom, mon["month"].str.slice(0, 4).to_numpy(), rank=True)})
    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_OUT, index=False)
    write_run_record(SUMMARY_OUT.with_suffix(".run.json"), [Path(__file__), DAILY_AERONET, JOINED], seed=SEED,
                     specification="Daily (synoptic) and extreme-month tests of the stability-fine-fraction null; "
                                   "plan fixed in the module docstring.")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
