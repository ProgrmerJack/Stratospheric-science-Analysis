"""Station-composition robustness for the 700-925 hPa stability trend.

The headline regional-median trend can be biased if station composition changes
over the study window. In this record the count jumps from 4 stations (<=2010) to
6 (2011+), so we test the trend against that concern directly, per the reviewer:
  (1) a station fixed-effects panel model (controls for which stations are present);
  (2) a common-station panel restricted to stations with near-complete coverage;
  (3) per-station trends (sign consistency across locations).
All use HAC(12) inference on t (decades). Outputs a comparison table.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

BASE = Path(__file__).resolve().parents[2]
STATION = BASE / "outputs" / "tables" / "ingest" / "igra_station_monthly_metrics.csv"
OUT = BASE / "outputs" / "tables" / "validation" / "radiosonde_trend_homogeneity.csv"
Y0, Y1 = "2010-07-01", "2025-10-31"


def wild_cluster_bootstrap_p(df, formula, term, B=2000, seed=0):
    """Rademacher wild-cluster (by station) bootstrap p-value for H0: coef(term)=0.
    Appropriate when the number of clusters (stations) is small."""
    rng = np.random.default_rng(seed)
    full = smf.ols(formula, data=df).fit()
    t_obs = abs(full.params[term] / full.bse[term])
    # restricted model imposes H0 (drop the term), keep its fitted values + residuals
    restr_formula = formula.replace(term + " + ", "").replace(" + " + term, "")
    r = smf.ols(restr_formula, data=df).fit()
    yhat0 = r.fittedvalues.values
    resid0 = r.resid.values
    stations = df["station"].values
    uniq = np.unique(stations)
    count = 0
    for _ in range(B):
        signs = {s: (1.0 if rng.random() < 0.5 else -1.0) for s in uniq}
        w_signs = np.array([signs[s] for s in stations])
        y_star = yhat0 + resid0 * w_signs
        d2 = df.copy(); d2["_y"] = y_star
        f2 = formula.replace("theta_gradient_med", "_y")
        fit = smf.ols(f2, data=d2).fit(cov_type="cluster", cov_kwds={"groups": stations})
        t_star = abs(fit.params[term] / fit.bse[term])
        if t_star >= t_obs:
            count += 1
    return round((count + 1) / (B + 1), 4)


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
    m = smf.ols(design, data=w).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
    mcl = smf.ols(design, data=w).fit(cov_type="cluster",
                                      cov_kwds={"groups": w["station"].values})
    ci = m.conf_int().loc["t_decade"]; cicl = mcl.conf_int().loc["t_decade"]
    b_hat = float(m.params["t_decade"])
    p_wild = wild_cluster_bootstrap_p(w, design, "t_decade")
    rows.append({"model": "station_fixed_effects_panel", "n": int(m.nobs),
                 "n_stations": w.station.nunique(), "slope_K_per_decade": round(b_hat, 3),
                 "ci95_low": round(float(ci[0]), 3), "ci95_high": round(float(ci[1]), 3),
                 "p_hac12": float(m.pvalues["t_decade"]),
                 "ci95_low_stationcluster": round(float(cicl[0]), 3),
                 "ci95_high_stationcluster": round(float(cicl[1]), 3),
                 "p_wildcluster_station": p_wild})

    # (2) common-station panel: stations covering >=95% of the 184 study months
    nmax = w.month.nunique()
    cov = w.groupby("station").month.nunique()
    common = cov[cov >= 0.95 * nmax].index.tolist()
    wc = w[w.station.isin(common)]
    mc = smf.ols("theta_gradient_med ~ t_decade + C(station) + C(cmonth)", data=wc).fit(
        cov_type="HAC", cov_kwds={"maxlags": 12})
    cic = mc.conf_int().loc["t_decade"]
    rows.append({"model": "common_station_panel", "n": int(mc.nobs), "n_stations": len(common),
                 "slope_K_per_decade": round(float(mc.params["t_decade"]), 3),
                 "ci95_low": round(float(cic[0]), 3), "ci95_high": round(float(cic[1]), 3),
                 "p_hac12": float(mc.pvalues["t_decade"])})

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

    # self-checks: the two panel models should agree in sign with the regional trend
    fe = out.loc[out.model == "station_fixed_effects_panel", "slope_K_per_decade"].iloc[0]
    cp = out.loc[out.model == "common_station_panel", "slope_K_per_decade"].iloc[0]
    assert fe < 0 and cp < 0, "panel trends should be negative like the regional median"
    print("self-checks passed")


if __name__ == "__main__":
    main()
