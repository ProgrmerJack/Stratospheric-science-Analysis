from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, t as t_dist

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data" / "modis"
OUTPUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
for _table_group in ("ingest", "validation", "regimes", "impacts", "trajectories"):
    (TABLE_DIR / _table_group).mkdir(parents=True, exist_ok=True)
CHART_DIR = OUTPUT_DIR / "charts"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

RAW_MONTHLY_PATH = DATA_DIR / "modis_snow_albedo_monthly_2000_2025.csv"
REGIME_MONTHLY_PATH = TABLE_DIR / "impacts" / "modis_snow_albedo_regime_monthly.csv"
REGIME_SUMMARY_PATH = TABLE_DIR / "impacts" / "modis_snow_albedo_regime_summary.csv"
LAG_PATH = TABLE_DIR / "impacts" / "modis_snow_albedo_lag_correlations.csv"

START_MONTH = "2000-03"
END_MONTH = "2025-10"
REGIME_START_MONTH = "2010-01"
REGIME_END_MONTH = "2025-10"
SCALE_METERS = 5000
EE_PROJECT = os.environ.get("EE_PROJECT", "project-6304b1d4-77dd-4f92-823")
EE_WORKERS = int(os.environ.get("EE_WORKERS", "4"))

DOMAINS = {
    "central_asia": {"lat_min": 35.0, "lat_max": 50.0, "lon_min": 55.0, "lon_max": 90.0},
    "pamir": {"lat_min": 36.5, "lat_max": 39.7, "lon_min": 68.0, "lon_max": 75.5},
    "tien_shan": {"lat_min": 40.0, "lat_max": 44.8, "lon_min": 68.0, "lon_max": 85.5},
}

METRICS = [
    "mcd43_wsa_shortwave_albedo",
    "mcd43_bsa_shortwave_albedo",
    "modis_snow_cover_fraction",
    "modis_snow_albedo_fraction",
]

REGIME_ORDER = ["Fine-mode stagnation", "Coarse dust transport", "Mixed stagnation-dust", "Weak/background", "Transition"]
PLOT_REGIME_ORDER = ["Fine-mode stagnation", "Coarse dust transport", "Mixed stagnation-dust", "Transition"]
REGIME_COLORS = {
    "Fine-mode stagnation": "#3f6fa6",
    "Coarse dust transport": "#b67a32",
    "Mixed stagnation-dust": "#7b4f9e",
    "Weak/background": "#b9c2c9",
    "Transition": "#5b8f5a",
}


def initialize_ee() -> None:
    ee.Initialize(project=EE_PROJECT)


def domain_features() -> ee.FeatureCollection:
    features = []
    for name, domain in DOMAINS.items():
        geom = ee.Geometry.Rectangle(
            [domain["lon_min"], domain["lat_min"], domain["lon_max"], domain["lat_max"]],
            geodesic=False,
        )
        features.append(ee.Feature(geom, {"domain": name}))
    return ee.FeatureCollection(features)


def prep_mcd43(image: ee.Image) -> ee.Image:
    quality = image.select("BRDF_Albedo_Band_Mandatory_Quality_shortwave").lte(1)
    return (
        image.select(["Albedo_WSA_shortwave", "Albedo_BSA_shortwave"])
        .updateMask(quality)
        .multiply(0.001)
        .rename(["mcd43_wsa_shortwave_albedo", "mcd43_bsa_shortwave_albedo"])
        .copyProperties(image, ["system:time_start"])
    )


def prep_snow(image: ee.Image) -> ee.Image:
    quality = image.select("NDSI_Snow_Cover_Basic_QA").lte(2)
    cover = image.select("NDSI_Snow_Cover").updateMask(quality).multiply(0.01).rename("modis_snow_cover_fraction")
    albedo = (
        image.select("Snow_Albedo_Daily_Tile")
        .updateMask(quality)
        .multiply(0.01)
        .rename("modis_snow_albedo_fraction")
    )
    return cover.addBands(albedo).copyProperties(image, ["system:time_start"])


def month_image(month: str) -> ee.Image:
    start = ee.Date(f"{month}-01")
    end = start.advance(1, "month")
    albedo = ee.ImageCollection("MODIS/061/MCD43A3").filterDate(start, end).map(prep_mcd43).mean()
    terra_snow = ee.ImageCollection("MODIS/061/MOD10A1").filterDate(start, end).map(prep_snow)
    aqua_snow = ee.ImageCollection("MODIS/061/MYD10A1").filterDate(start, end).map(prep_snow)
    snow = terra_snow.merge(aqua_snow).mean()
    return albedo.addBands(snow)


def fetch_month_once(month: str) -> list[dict[str, float | str]]:
    reduced = month_image(month).reduceRegions(
        collection=domain_features(),
        reducer=ee.Reducer.mean(),
        scale=SCALE_METERS,
        tileScale=4,
    )
    features = reduced.map(lambda feature: feature.setGeometry(None)).getInfo()["features"]
    rows = []
    for feature in features:
        props = feature["properties"]
        row = {"month": month, "domain": props["domain"]}
        for metric in METRICS:
            row[metric] = props.get(metric, np.nan)
        rows.append(row)
    return rows


def fetch_month(month: str) -> list[dict[str, float | str]]:
    last_error = None
    for attempt in range(1, 5):
        try:
            return fetch_month_once(month)
        except Exception as exc:  # Earth Engine occasionally returns transient 5xx/429 errors.
            last_error = exc
            time.sleep(2 * attempt)
    raise RuntimeError(f"MODIS fetch failed for {month}: {last_error}")


def expected_months() -> list[str]:
    return [str(period) for period in pd.period_range(START_MONTH, END_MONTH, freq="M")]


def load_existing() -> pd.DataFrame:
    if RAW_MONTHLY_PATH.exists():
        return pd.read_csv(RAW_MONTHLY_PATH)
    return pd.DataFrame(columns=["month", "domain", *METRICS])


def save_monthly(frame: pd.DataFrame) -> None:
    frame = frame.drop_duplicates(["month", "domain"], keep="last").sort_values(["month", "domain"])
    frame.to_csv(RAW_MONTHLY_PATH, index=False)


def download_monthly() -> pd.DataFrame:
    initialize_ee()
    existing = load_existing()
    complete_months = set(existing.groupby("month")["domain"].nunique().loc[lambda s: s >= len(DOMAINS)].index)
    missing = [month for month in expected_months() if month not in complete_months]
    if not missing:
        return existing.sort_values(["month", "domain"]).reset_index(drop=True)

    print(f"Fetching {len(missing)} MODIS months with {EE_WORKERS} workers from Earth Engine")
    frames = [existing] if not existing.empty else []
    with ThreadPoolExecutor(max_workers=EE_WORKERS) as executor:
        future_map = {executor.submit(fetch_month, month): month for month in missing}
        completed = 0
        for future in as_completed(future_map):
            month = future_map[future]
            rows = future.result()
            frames.append(pd.DataFrame(rows))
            combined = pd.concat(frames, ignore_index=True)
            save_monthly(combined)
            completed += 1
            print(f"{completed:03d}/{len(missing):03d} {month}")

    return pd.read_csv(RAW_MONTHLY_PATH).sort_values(["month", "domain"]).reset_index(drop=True)


def add_anomalies(frame: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    out = frame.copy()
    out["calendar_month"] = pd.to_datetime(out["month"]).dt.month
    for metric in metrics:
        out[f"{metric}_anom"] = out[metric] - out.groupby(["domain", "calendar_month"])[metric].transform("mean")
    return out


def long_deposition() -> pd.DataFrame:
    dep = pd.read_csv(TABLE_DIR / "impacts" / "merra2_deposition_regime_monthly.csv")
    rows = []
    for domain in DOMAINS:
        rows.append(
            dep[["month", f"{domain}_dust_dep_mg_m2_month"]]
            .rename(columns={f"{domain}_dust_dep_mg_m2_month": "dust_dep_mg_m2_month"})
            .assign(domain=domain)
        )
    out = pd.concat(rows, ignore_index=True)
    out["calendar_month"] = pd.to_datetime(out["month"]).dt.month
    out["dust_dep_mg_m2_month_anom"] = out["dust_dep_mg_m2_month"] - out.groupby(["domain", "calendar_month"])[
        "dust_dep_mg_m2_month"
    ].transform("mean")
    return out


def join_regimes(monthly: pd.DataFrame) -> pd.DataFrame:
    regimes = pd.read_csv(TABLE_DIR / "regimes" / "aerosol_regime_monthly.csv")[["month", "regime", "season"]]
    sub = monthly[(monthly["month"] >= REGIME_START_MONTH) & (monthly["month"] <= REGIME_END_MONTH)].copy()
    joined = add_anomalies(sub, METRICS).merge(regimes, on="month", how="inner")
    joined = joined.merge(long_deposition(), on=["month", "domain", "calendar_month"], how="left")
    return joined


def summarize_regimes(joined: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (domain, regime), group in joined.groupby(["domain", "regime"]):
        row = {"domain": domain, "regime": regime, "months": group["month"].nunique()}
        for metric in METRICS:
            row[f"mean_{metric}"] = group[metric].mean()
            row[f"mean_{metric}_anom"] = group[f"{metric}_anom"].mean()
        row["mean_dust_dep_mg_m2_month"] = group["dust_dep_mg_m2_month"].mean()
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["domain", "regime"])


def ar1(series: pd.Series) -> float:
    clean = pd.Series(series).dropna()
    if len(clean) < 4:
        return np.nan
    return clean.autocorr(lag=1)


def fisher_ci(r: float, n: float) -> tuple[float, float]:
    if n <= 3 or not np.isfinite(r) or abs(r) >= 1:
        return (np.nan, np.nan)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    se = 1.96 / np.sqrt(n - 3)
    return tuple(np.tanh([z - se, z + se]))


def corr_stats(frame: pd.DataFrame, x: str, y: str) -> dict[str, float] | None:
    sub = frame[[x, y]].dropna()
    if len(sub) < 8 or sub[x].nunique() < 2 or sub[y].nunique() < 2:
        return None
    r, p = pearsonr(sub[x], sub[y])
    prod = ar1(sub[x]) * ar1(sub[y])
    n_eff = len(sub) * (1 - prod) / (1 + prod) if np.isfinite(prod) and prod > -0.99 else len(sub)
    n_eff = float(np.clip(n_eff, 4, len(sub)))
    t_value = abs(r) * np.sqrt((n_eff - 2) / max(1e-12, 1 - r**2))
    p_ar1 = 2 * t_dist.sf(t_value, df=n_eff - 2)
    ci_low, ci_high = fisher_ci(r, n_eff)
    return {"n": len(sub), "n_eff_ar1": n_eff, "r": r, "p": p, "p_ar1": p_ar1, "ci95_low": ci_low, "ci95_high": ci_high}


def lag_correlations(joined: pd.DataFrame) -> pd.DataFrame:
    rows = []
    target_metrics = ["mcd43_wsa_shortwave_albedo_anom", "modis_snow_albedo_fraction_anom", "modis_snow_cover_fraction_anom"]
    for domain, group in joined[joined["domain"].isin(["pamir", "tien_shan"])].groupby("domain"):
        series = group.sort_values("month").copy()
        for lag in [0, 1, 2, 3]:
            for metric in target_metrics:
                temp = series[["dust_dep_mg_m2_month_anom", metric]].copy()
                temp[f"{metric}_lag{lag}"] = temp[metric].shift(-lag)
                stats = corr_stats(temp, "dust_dep_mg_m2_month_anom", f"{metric}_lag{lag}")
                if stats:
                    rows.append(
                        {
                            "domain": domain,
                            "dust_lead_months": lag,
                            "target": metric.replace("_anom", ""),
                            **stats,
                        }
                    )
    return pd.DataFrame(rows).sort_values(["domain", "target", "dust_lead_months"])


def save_figure(summary: pd.DataFrame) -> None:
    plot = summary[summary["domain"].isin(["pamir", "tien_shan"])].copy()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=220, sharey=False)
    for ax, metric, title in [
        (axes[0], "mean_mcd43_wsa_shortwave_albedo_anom", "MCD43 surface albedo anomaly"),
        (axes[1], "mean_modis_snow_albedo_fraction_anom", "MODIS snow-pixel albedo anomaly"),
    ]:
        sub = plot.pivot(index="regime", columns="domain", values=metric).reindex(PLOT_REGIME_ORDER).dropna(how="all") * 100
        x = np.arange(len(sub))
        width = 0.35
        for i, domain in enumerate(["pamir", "tien_shan"]):
            ax.bar(x + (i - 0.5) * width, sub[domain], width=width, label=domain.replace("_", " ").title())
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(sub.index, rotation=60, ha="right", fontsize=7)
        ax.set_title(title)
        ax.set_ylabel("Percentage points")
        ax.grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "modis_snow_albedo_regime_anomalies.png", bbox_inches="tight")
    plt.close(fig)


def self_check(monthly: pd.DataFrame, joined: pd.DataFrame, summary: pd.DataFrame, lagged: pd.DataFrame) -> None:
    expected_rows = len(expected_months()) * len(DOMAINS)
    assert len(monthly.drop_duplicates(["month", "domain"])) == expected_rows, "missing MODIS monthly domain rows"
    assert joined["regime"].notna().all(), "MODIS-regime join left missing regimes"
    regime_months = pd.read_csv(TABLE_DIR / "regimes" / "aerosol_regime_monthly.csv")["month"].nunique()
    assert len(joined) == regime_months * len(DOMAINS), "MODIS-regime join does not match regime-table coverage"
    assert not summary.empty and not lagged.empty
    figure = CHART_DIR / "modis_snow_albedo_regime_anomalies.png"
    assert figure.exists() and figure.stat().st_size > 0


def main() -> None:
    monthly = download_monthly()
    joined = join_regimes(monthly)
    joined.to_csv(REGIME_MONTHLY_PATH, index=False)
    summary = summarize_regimes(joined)
    summary.to_csv(REGIME_SUMMARY_PATH, index=False)
    lagged = lag_correlations(joined)
    lagged.to_csv(LAG_PATH, index=False)
    save_figure(summary)
    self_check(monthly, joined, summary, lagged)
    print(summary.to_string(index=False))
    print(lagged.to_string(index=False))


if __name__ == "__main__":
    main()

