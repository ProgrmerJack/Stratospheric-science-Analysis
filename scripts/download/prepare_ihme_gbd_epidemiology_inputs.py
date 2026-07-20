from __future__ import annotations

from datetime import datetime, UTC
import os
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data" / "health"
GBD_DIR = DATA_DIR / "gbd"
EXPORT_DIR = GBD_DIR / "exports"
BASELINE_OUT = GBD_DIR / "cause_specific_mortality_age.csv"
PARAMS_OUT = GBD_DIR / "gemm_parameters.csv"
STATUS_OUT = GBD_DIR / "gbd_epidemiology_inputs_status.csv"

REQUIRED_BASELINE = ["country", "year", "age_group", "cause", "deaths", "population"]
GBD_VALUE_COLUMNS = ["val", "value", "mean"]

COUNTRY_NAMES = {
    "Kazakhstan": "KZ",
    "Kyrgyzstan": "KG",
    "Tajikistan": "TJ",
    "Uzbekistan": "UZ",
}
GBD_NCD_LRI_CAUSES = {
    "Ischemic heart disease": "IHD",
    "Stroke": "stroke",
    "Chronic obstructive pulmonary disease": "COPD",
    "Lower respiratory infections": "LRI",
    "Tracheal, bronchus, and lung cancer": "lung_cancer",
}
BASELINE_CAUSE = "GBD_NCD_LRI_adult"

# Canonical mutually-exclusive adult 5-year age bins (GEMM 25+). GBD exports often
# also include overlapping aggregates (e.g. "50-69 years", "60+ years", "75-84 years");
# because the downstream attribution sums deaths/population across age_group, those
# aggregates must be dropped or they double-count. Keep only these.
ADULT_5YR_AGES = {
    "25-29 years", "30-34 years", "35-39 years", "40-44 years", "45-49 years",
    "50-54 years", "55-59 years", "60-64 years", "65-69 years", "70-74 years",
    "75-79 years", "80-84 years", "85-89 years", "90-94 years", "95+ years",
}


def status(status_value: str, message: str, rows: int = 0) -> None:
    GBD_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "status": status_value,
                "message": message,
                "rows": rows,
                "baseline_output": str(BASELINE_OUT.resolve()),
                "params_output": str(PARAMS_OUT.resolve()),
                "completed_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        ]
    ).to_csv(STATUS_OUT, index=False)
    print(message)


def export_paths() -> list[Path]:
    value = os.environ.get("IHME_GBD_EXPORTS") or os.environ.get("IHME_GBD_EXPORT")
    if value:
        return [Path(part) for part in value.split(os.pathsep) if part.strip()]
    return sorted(EXPORT_DIR.glob("*.csv"))


def read_exports(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        frame["source_file"] = str(path.resolve())
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(
            f"No IHME GBD Results Tool CSV exports found in {EXPORT_DIR}. "
            "Export deaths and population by country, year, age, sex=both, cause and metric=number."
        )
    return pd.concat(frames, ignore_index=True)


def normalize_gbd_export(raw: pd.DataFrame) -> pd.DataFrame:
    # Accept both the classic GBD Results Tool schema (location/measure/cause/...)
    # and the GBD 2023 schema, which suffixes label columns with _name
    # (location_name/measure_name/...). Map the _name variants onto the short keys.
    cols: dict[str, str] = {}
    for col in raw.columns:
        low = col.lower()
        cols.setdefault(low, col)
        if low.endswith("_name"):
            cols.setdefault(low[:-len("_name")], col)
    needed = ["location", "year", "age", "cause", "measure", "metric"]
    missing = [name for name in needed if name not in cols]
    if missing:
        raise ValueError(
            f"GBD export missing columns: {missing}. Found columns: {list(raw.columns)}"
        )
    value_col = next((cols[name] for name in GBD_VALUE_COLUMNS if name in cols), None)
    if value_col is None:
        raise ValueError(f"GBD export missing value column; expected one of {GBD_VALUE_COLUMNS}")

    df = raw.rename(
        columns={
            cols["location"]: "location",
            cols["year"]: "year",
            cols["age"]: "age_group",
            cols["cause"]: "cause",
            cols["measure"]: "measure",
            cols["metric"]: "metric",
            value_col: "value",
        }
    ).copy()
    found_locations = sorted(df["location"].astype(str).unique())
    df = df[df["location"].isin(COUNTRY_NAMES)]
    if df.empty:
        raise ValueError(
            "GBD export has no rows for the target countries "
            f"{sorted(COUNTRY_NAMES)}; the export covers locations {found_locations[:12]}. "
            "Re-export with Location set to Kazakhstan, Kyrgyzstan, Tajikistan and Uzbekistan."
        )
    df = df[df["metric"].astype(str).str.lower().eq("number")]
    df["country"] = df["location"].map(COUNTRY_NAMES)
    df["cause"] = df["cause"].replace(GBD_NCD_LRI_CAUSES)
    present_ages = set(df["age_group"].astype(str).unique())
    df = df[df["age_group"].isin(ADULT_5YR_AGES)]
    if df.empty:
        raise ValueError(
            f"GBD export has no canonical 5-year adult age bins; ages found: {sorted(present_ages)}. "
            f"Re-export age-stratified in 5-year groups {sorted(ADULT_5YR_AGES)}."
        )
    dropped = present_ages - ADULT_5YR_AGES
    missing = ADULT_5YR_AGES - present_ages
    if dropped:
        print(f"NOTE: dropped {len(dropped)} overlapping/aggregate age bins to avoid double-counting: {sorted(dropped)}")
    if missing:
        print(f"WARNING: export is missing canonical 5-year bins {sorted(missing)}; those ages are excluded from the baseline.")
    df["measure_lower"] = df["measure"].astype(str).str.lower()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])
    deaths = df[df["measure_lower"].eq("deaths") & df["cause"].isin(set(GBD_NCD_LRI_CAUSES.values()))].copy()
    population = df[df["measure_lower"].eq("population")]
    found_measures = sorted(df["measure"].astype(str).unique())
    found_causes = sorted(df["cause"].astype(str).unique())
    if deaths.empty:
        raise ValueError(
            "GBD export has no Deaths (metric=Number) rows for the five PM-attributable causes "
            f"{sorted(GBD_NCD_LRI_CAUSES)}. Export measures found: {found_measures}; causes found: {found_causes[:12]}."
        )
    if population.empty:
        raise ValueError(
            "GBD export has no Population (metric=Number) rows. In the GBD Results Tool the "
            f"Population measure must be added explicitly. Measures found: {found_measures}."
        )
    keys = ["country", "year", "age_group"]
    pop = population.groupby(keys, as_index=False)["value"].sum().rename(columns={"value": "population"})
    deaths = deaths.groupby(keys, as_index=False)["value"].sum().rename(columns={"value": "deaths"})
    deaths["cause"] = BASELINE_CAUSE
    baseline = deaths.merge(pop, on=keys, how="inner")
    baseline = baseline[REQUIRED_BASELINE]
    baseline = baseline[(baseline["deaths"] > 0) & (baseline["population"] > 0)]
    if baseline.empty:
        raise ValueError("GBD death and population rows do not overlap by country/year/age")
    return baseline.sort_values(["country", "year", "age_group", "cause"]).reset_index(drop=True)


def write_gemm_params() -> None:
    rows = [(BASELINE_CAUSE, "GEMM_NCD_LRI_adults25plus_Burnett2018", 0.1430, 1.6, 15.5, 36.8, 2.4)]
    pd.DataFrame(
        rows,
        columns=["cause", "scenario", "theta", "alpha", "mu", "pi", "counterfactual_pm25_ugm3"],
    ).to_csv(PARAMS_OUT, index=False)


def main() -> None:
    GBD_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        paths = export_paths()
        raw = read_exports(paths)
        baseline = normalize_gbd_export(raw)
    except Exception as exc:
        status(
            "blocked_external_ihme_export",
            f"{exc}. Place official IHME GBD Results Tool exports in {EXPORT_DIR} or set IHME_GBD_EXPORTS.",
        )
        return
    baseline.to_csv(BASELINE_OUT, index=False)
    write_gemm_params()
    status(
        "ok_gbd_ihme_baseline",
        "Prepared official IHME GBD age/cause/country/year mortality baseline. GEMM parameter rows remain a configurable exposure-response assumption.",
        len(baseline),
    )


if __name__ == "__main__":
    main()
