from __future__ import annotations

from datetime import datetime, UTC
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data" / "health"
WHO_DIR = DATA_DIR / "who_mortality"
RAW_DIR = WHO_DIR / "raw"
EXTRACTED_DIR = WHO_DIR / "extracted"
EXPOSURE = BASE_DIR / "outputs" / "tables" / "impacts" / "openaq_pm25_exposure_city_monthly.csv"
BASELINE_OUT = DATA_DIR / "cause_specific_mortality_age.csv"
PARAMS_OUT = DATA_DIR / "gemm_parameters.csv"
STATUS_OUT = DATA_DIR / "who_mortality_epidemiology_inputs_status.csv"

FILES = {
    "mort_documentation.zip": "https://cdn.who.int/media/docs/default-source/world-health-data-platform/mortality-raw-data/mort_documentation71f9e29d-7e3f-41e6-aafc-c4c1775c7aa3.zip?sfvrsn=40cce9be_42",
    "mort_country_codes.zip": "https://cdn.who.int/media/docs/default-source/world-health-data-platform/mortality-raw-data/mort_country_codes.zip?sfvrsn=800faac2_5&ua=1",
    "mort_pop.zip": "https://cdn.who.int/media/docs/default-source/world-health-data-platform/mortality-raw-data/mort_pop.zip?sfvrsn=937039fc_26&ua=1",
    "morticd10_part2.zip": "https://cdn.who.int/media/docs/default-source/world-health-data-platform/mortality-raw-data/morticd10_part2.zip?sfvrsn=6e55000b_6&ua=1",
    "morticd10_part3.zip": "https://cdn.who.int/media/docs/default-source/world-health-data-platform/mortality-raw-data/morticd10_part3.zip?sfvrsn=9f1111a2_14&ua=1",
    "morticd10_part4.zip": "https://cdn.who.int/media/docs/default-source/world-health-data-platform/mortality-raw-data/morticd10_part4.zip?sfvrsn=259c5c23_30&ua=1",
    "morticd10_part5.zip": "https://cdn.who.int/media/docs/default-source/world-health-data-platform/mortality-raw-data/morticd10_part5.zip?sfvrsn=ad970d0b_34&ua=1",
    "morticd10_part6.zip": "https://cdn.who.int/media/docs/default-source/world-health-data-platform/mortality-raw-data/morticd10_part6.zip?sfvrsn=ec801a61_4",
}
COUNTRIES = {4182: "KZ", 4184: "KG", 4301: "TJ", 4335: "UZ"}
TOTAL_CAUSES = {"1000", "AAA", "CH00"}
ADULT_AGE_COLUMNS = {
    "Deaths11": "25-29",
    "Deaths12": "30-34",
    "Deaths13": "35-39",
    "Deaths14": "40-44",
    "Deaths15": "45-49",
    "Deaths16": "50-54",
    "Deaths17": "55-59",
    "Deaths18": "60-64",
    "Deaths19": "65-69",
    "Deaths20": "70-74",
    "Deaths21": "75-79",
    "Deaths22": "80-84",
    "Deaths23": "85-89_or_85plus",
    "Deaths24": "90-94",
    "Deaths25": "95plus",
}
POP_COLUMNS = {death_col.replace("Deaths", "Pop"): label for death_col, label in ADULT_AGE_COLUMNS.items()}
BASELINE_CAUSE = "NCD_LRI_adult_registered_proxy"


def download_and_extract() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        raw = RAW_DIR / name
        if not raw.exists() or raw.stat().st_size == 0:
            print(f"downloading {name}", flush=True)
            urlretrieve(url, raw)
        dest = EXTRACTED_DIR / raw.stem
        if not dest.exists():
            dest.mkdir(parents=True)
            with ZipFile(raw) as archive:
                archive.extractall(dest)


def adult_total_rows(path: Path) -> pd.DataFrame:
    usecols = ["Country", "Year", "Cause", *ADULT_AGE_COLUMNS]
    rows = []
    for chunk in pd.read_csv(path, usecols=usecols, dtype={"Cause": str}, chunksize=300_000):
        chunk = chunk[chunk["Country"].isin(COUNTRIES) & chunk["Cause"].isin(TOTAL_CAUSES)].copy()
        if chunk.empty:
            continue
        chunk = chunk.drop(columns=["Cause"]).groupby(["Country", "Year"], as_index=False).sum(numeric_only=True)
        long = chunk.melt(["Country", "Year"], var_name="death_col", value_name="deaths")
        long["age_group"] = long["death_col"].map(ADULT_AGE_COLUMNS)
        rows.append(long.drop(columns="death_col"))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def population_rows() -> pd.DataFrame:
    pop_path = next((EXTRACTED_DIR / "mort_pop").glob("*"))
    usecols = ["Country", "Year", *POP_COLUMNS]
    pop = pd.read_csv(pop_path, usecols=usecols)
    pop = pop[pop["Country"].isin(COUNTRIES)].copy()
    long = pop.melt(["Country", "Year"], var_name="pop_col", value_name="population")
    long["age_group"] = long["pop_col"].map(POP_COLUMNS)
    return long.drop(columns="pop_col")


def write_inputs() -> None:
    exposure = pd.read_csv(EXPOSURE)
    exposure["year"] = pd.to_datetime(exposure["month"] + "-01").dt.year
    needed = exposure[["country", "year"]].drop_duplicates()

    mortality_files = sorted(EXTRACTED_DIR.glob("morticd10_part*/Morticd10_part*"))
    deaths = pd.concat([adult_total_rows(path) for path in mortality_files], ignore_index=True)
    pop = population_rows()
    baseline = deaths.merge(pop, on=["Country", "Year", "age_group"], how="inner")
    baseline["country"] = baseline["Country"].map(COUNTRIES)
    baseline["cause"] = BASELINE_CAUSE
    baseline = baseline.merge(needed, left_on=["country", "Year"], right_on=["country", "year"], how="inner")
    baseline = baseline.rename(columns={"Year": "source_year"}).drop(columns=["Country", "year"])
    baseline = baseline.rename(columns={"source_year": "year"})
    baseline = baseline[["country", "year", "age_group", "cause", "deaths", "population"]]
    baseline = baseline[(baseline["deaths"].fillna(0) > 0) & (baseline["population"].fillna(0) > 0)]
    baseline = baseline.drop_duplicates(["country", "year", "age_group", "cause"]).sort_values(["country", "year", "age_group"])
    baseline.to_csv(BASELINE_OUT, index=False)

    pd.DataFrame(
        [
            {
                "cause": BASELINE_CAUSE,
                "scenario": "GEMM_NCD_LRI_adults25plus_Burnett2018",
                "theta": 0.1430,
                "alpha": 1.6,
                "mu": 15.5,
                "pi": 36.8,
                "counterfactual_pm25_ugm3": 2.4,
            }
        ]
    ).to_csv(PARAMS_OUT, index=False)

    coverage = baseline.groupby("country").agg(year_min=("year", "min"), year_max=("year", "max"), rows=("year", "size")).reset_index()
    pd.DataFrame(
        [
            {
                "status": "ok" if not baseline.empty else "blocked",
                "message": "WHO registered adult all-cause deaths are used as a conservative NCD+LRI proxy; replace with GBD NCD+LRI age-cause mortality for manuscript-grade epidemiology.",
                "baseline_rows": len(baseline),
                "coverage": "; ".join(f"{r.country}:{int(r.year_min)}-{int(r.year_max)} ({int(r.rows)} rows)" for r in coverage.itertuples()),
                "completed_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        ]
    ).to_csv(STATUS_OUT, index=False)
    assert not baseline.empty


def main() -> None:
    download_and_extract()
    write_inputs()
    print(pd.read_csv(STATUS_OUT).to_string(index=False))


if __name__ == "__main__":
    main()
