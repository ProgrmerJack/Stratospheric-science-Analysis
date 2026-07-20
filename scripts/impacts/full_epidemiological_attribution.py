from __future__ import annotations

from pathlib import Path
import os

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data" / "health"
OUT_DIR = BASE_DIR / "outputs" / "tables" / "impacts"
EXPOSURE = OUT_DIR / "openaq_pm25_exposure_city_monthly.csv"
GBD_BASELINE = DATA_DIR / "gbd" / "cause_specific_mortality_age.csv"
GBD_PARAMS = DATA_DIR / "gbd" / "gemm_parameters.csv"
BASELINE = Path(os.environ.get("EPIDEMIOLOGY_BASELINE", str(GBD_BASELINE if GBD_BASELINE.exists() else DATA_DIR / "cause_specific_mortality_age.csv")))
PARAMS = Path(os.environ.get("EPIDEMIOLOGY_PARAMS", str(GBD_PARAMS if GBD_PARAMS.exists() else DATA_DIR / "gemm_parameters.csv")))

ATTRIBUTION_OUT = OUT_DIR / "full_epidemiological_attribution_city_cause_age.csv"
SUMMARY_OUT = OUT_DIR / "full_epidemiological_attribution_summary.csv"
STATUS_OUT = OUT_DIR / "full_epidemiological_attribution_status.csv"
BASELINE_TEMPLATE = DATA_DIR / "cause_specific_mortality_age_template.csv"
PARAM_TEMPLATE = DATA_DIR / "gemm_parameters_template.csv"

REQUIRED_BASELINE = ["country", "year", "age_group", "cause", "deaths", "population"]
REQUIRED_PARAMS = ["cause", "scenario", "theta", "alpha", "mu", "pi", "counterfactual_pm25_ugm3"]


def write_templates() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not BASELINE_TEMPLATE.exists():
        pd.DataFrame(columns=REQUIRED_BASELINE).to_csv(BASELINE_TEMPLATE, index=False)
    if not PARAM_TEMPLATE.exists():
        pd.DataFrame(columns=REQUIRED_PARAMS).to_csv(PARAM_TEMPLATE, index=False)


def blocked(message: str) -> None:
    write_templates()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"status": "blocked", "message": message}]).to_csv(STATUS_OUT, index=False)
    print(message)


def read_required(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Template written next to it.")
    df = pd.read_csv(path)
    missing = set(columns).difference(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"{path} is empty")
    return df


def gemm_rr(pm25: pd.Series, params: pd.DataFrame) -> pd.Series:
    z = (pm25 - params["counterfactual_pm25_ugm3"]).clip(lower=0)
    denominator = 1.0 + np.exp(-(z - params["mu"]) / params["pi"])
    log_rr = params["theta"] * np.log1p(z / params["alpha"]) / denominator
    return np.exp(log_rr)


def annual_exposure() -> pd.DataFrame:
    exposure = pd.read_csv(EXPOSURE)
    required = {"city", "country", "month", "pm25_ugm3", "days_in_month"}
    missing = required.difference(exposure.columns)
    if missing:
        raise ValueError(f"{EXPOSURE} missing columns: {sorted(missing)}")
    exposure["year"] = pd.to_datetime(exposure["month"] + "-01").dt.year
    exposure["weighted_pm25"] = exposure["pm25_ugm3"] * exposure["days_in_month"]
    annual = (
        exposure.groupby(["city", "country", "year"], as_index=False)
        .agg(weighted_pm25=("weighted_pm25", "sum"), days=("days_in_month", "sum"))
        .query("days >= 180")
    )
    annual["annual_pm25_ugm3"] = annual["weighted_pm25"] / annual["days"]
    return annual[["city", "country", "year", "annual_pm25_ugm3", "days"]]


def main() -> None:
    try:
        exposure = annual_exposure()
        baseline = read_required(BASELINE, REQUIRED_BASELINE)
        params = read_required(PARAMS, REQUIRED_PARAMS)
    except Exception as exc:
        blocked(str(exc))
        return
    df = exposure.merge(baseline, on=["country", "year"], how="inner")
    df = df.merge(params, on="cause", how="inner")
    if df.empty:
        blocked("No overlapping exposure, baseline mortality and GEMM parameter rows.")
        return
    df["relative_risk"] = gemm_rr(df["annual_pm25_ugm3"], df)
    df["attributable_fraction"] = (df["relative_risk"] - 1.0) / df["relative_risk"]
    df["attributed_deaths"] = df["deaths"] * df["attributable_fraction"]
    df["attributed_deaths_per_100k"] = df["attributed_deaths"] / df["population"] * 100_000.0
    summary = (
        df.groupby(["country", "city", "year", "scenario"], as_index=False)
        .agg(
            annual_pm25_ugm3=("annual_pm25_ugm3", "mean"),
            population=("population", "sum"),
            baseline_deaths=("deaths", "sum"),
            attributed_deaths=("attributed_deaths", "sum"),
        )
        .assign(attributed_deaths_per_100k=lambda d: d["attributed_deaths"] / d["population"] * 100_000.0)
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(ATTRIBUTION_OUT, index=False)
    summary.to_csv(SUMMARY_OUT, index=False)
    is_gbd = "gbd" in {part.lower() for part in BASELINE.parts}
    status = "ok_gbd_ihme" if is_gbd else "ok_bounded_proxy"
    message = (
        "Official GBD/IHME age-cause mortality baseline was used."
        if is_gbd
        else "WHO registered adult mortality/GEMM proxy was used; keep manuscript language bounded unless replaced by official GBD/IHME inputs."
    )
    pd.DataFrame(
        [
            {
                "status": status,
                "message": message,
                "rows": len(df),
                "baseline_input": str(BASELINE.resolve()),
                "parameter_input": str(PARAMS.resolve()),
            }
        ]
    ).to_csv(STATUS_OUT, index=False)
    assert df["attributed_deaths"].ge(0).all()
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
