from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR / "scripts" / "impacts"))

from modis_snow_albedo_analysis import (  # noqa: E402
    DOMAINS,
    SCALE_METERS,
    initialize_ee,
    month_image,
    prep_mcd43,
    prep_snow,
)

DATA_DIR = BASE_DIR / "Data" / "modis"
TABLE_DIR = BASE_DIR / "outputs" / "tables"
OUT_DIR = TABLE_DIR / "impacts"
TRAJ_DIR = TABLE_DIR / "trajectories"
CHART_DIR = BASE_DIR / "outputs" / "charts"

TARGET_MONTHS = TRAJ_DIR / "source_attribution_target_months.csv"
DEPOSITION_MONTHLY = OUT_DIR / "merra2_deposition_regime_monthly.csv"
DOMAIN_MONTHLY = OUT_DIR / "modis_snow_albedo_regime_monthly.csv"
RAW_PIXEL_OUT = DATA_DIR / "modis_pixel_snow_darkening_top_dust_months.csv"
TABLE_OUT = OUT_DIR / "pixel_snow_darkening_top_dust_months.csv"
SUMMARY_OUT = OUT_DIR / "pixel_snow_darkening_summary.csv"
FIGURE_OUT = CHART_DIR / "pixel_snow_darkening_screening.png"
FIGURE_PDF_OUT = CHART_DIR / "pixel_snow_darkening_screening.pdf"

START_DATE = "2000-03-01"
END_DATE = "2025-11-01"
TOP_DUST_MONTHS = 24
WORKERS = 3
PIXEL_DOMAINS = ("pamir", "tien_shan")
METRICS = ("mcd43_wsa_shortwave_albedo", "modis_snow_albedo_fraction")

DOMAIN_LABELS = {"pamir": "Pamir", "tien_shan": "Tien Shan"}
DOMAIN_COLORS = {"pamir": "#0072B2", "tien_shan": "#D55E00"}


def selected_dust_targets() -> pd.DataFrame:
    targets = pd.read_csv(TARGET_MONTHS)
    coarse = targets[targets["target_category"].eq("coarse_dust_transport")].copy()
    if coarse.empty:
        raise ValueError("No coarse-dust target months found")
    coarse = coarse.sort_values(["rank_within_category", "month"]).head(TOP_DUST_MONTHS)
    return coarse[["month", "season", "regime", "rank_within_category", "priority_score"]].reset_index(drop=True)


def domain_feature_collection() -> ee.FeatureCollection:
    features = []
    for name in PIXEL_DOMAINS:
        domain = DOMAINS[name]
        geom = ee.Geometry.Rectangle(
            [domain["lon_min"], domain["lat_min"], domain["lon_max"], domain["lat_max"]],
            geodesic=False,
        )
        features.append(ee.Feature(geom, {"domain": name}))
    return ee.FeatureCollection(features)


def climatology_image(calendar_month: int) -> ee.Image:
    albedo = (
        ee.ImageCollection("MODIS/061/MCD43A3")
        .filterDate(START_DATE, END_DATE)
        .filter(ee.Filter.calendarRange(calendar_month, calendar_month, "month"))
        .map(prep_mcd43)
        .mean()
    )
    terra_snow = (
        ee.ImageCollection("MODIS/061/MOD10A1")
        .filterDate(START_DATE, END_DATE)
        .filter(ee.Filter.calendarRange(calendar_month, calendar_month, "month"))
        .map(prep_snow)
    )
    aqua_snow = (
        ee.ImageCollection("MODIS/061/MYD10A1")
        .filterDate(START_DATE, END_DATE)
        .filter(ee.Filter.calendarRange(calendar_month, calendar_month, "month"))
        .map(prep_snow)
    )
    return albedo.addBands(terra_snow.merge(aqua_snow).mean())


def anomaly_image(month: str) -> ee.Image:
    calendar_month = int(month[-2:])
    target = month_image(month).select(list(METRICS))
    clim = climatology_image(calendar_month).select(list(METRICS))
    anom = target.subtract(clim).rename([f"{metric}_pixel_anom" for metric in METRICS])
    snow_dark = (
        anom.select("modis_snow_albedo_fraction_pixel_anom")
        .lt(-0.05)
        .rename("snow_albedo_anom_lt_minus_0p05")
    )
    surface_dark = (
        anom.select("mcd43_wsa_shortwave_albedo_pixel_anom")
        .lt(-0.01)
        .rename("surface_albedo_anom_lt_minus_0p01")
    )
    return target.addBands(anom).addBands([snow_dark, surface_dark])


def reducer() -> ee.Reducer:
    return (
        ee.Reducer.count()
        .combine(ee.Reducer.mean(), sharedInputs=True)
        .combine(ee.Reducer.percentile([10, 50, 90]), sharedInputs=True)
    )


def fetch_month_once(month: str) -> list[dict[str, float | str]]:
    reduced = anomaly_image(month).reduceRegions(
        collection=domain_feature_collection(),
        reducer=reducer(),
        scale=SCALE_METERS,
        tileScale=4,
    )
    features = reduced.map(lambda feature: feature.setGeometry(None)).getInfo()["features"]
    rows = []
    for feature in features:
        props = feature["properties"]
        row: dict[str, float | str] = {"month": month, "domain": props["domain"]}
        for key, value in props.items():
            if key == "domain":
                continue
            row[key] = value
        rows.append(row)
    return rows


def fetch_month(month: str) -> list[dict[str, float | str]]:
    last_error = None
    for attempt in range(1, 5):
        try:
            return fetch_month_once(month)
        except Exception as exc:
            last_error = exc
            time.sleep(3 * attempt)
    raise RuntimeError(f"Pixel MODIS fetch failed for {month}: {last_error}")


def load_existing() -> pd.DataFrame:
    if RAW_PIXEL_OUT.exists():
        return pd.read_csv(RAW_PIXEL_OUT)
    return pd.DataFrame(columns=["month", "domain"])


def save_raw(frame: pd.DataFrame) -> None:
    frame = frame.drop_duplicates(["month", "domain"], keep="last").sort_values(["month", "domain"])
    frame.to_csv(RAW_PIXEL_OUT, index=False)


def download_pixel_stats(targets: pd.DataFrame) -> pd.DataFrame:
    initialize_ee()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    existing = load_existing()
    complete = set(existing.groupby("month")["domain"].nunique().loc[lambda s: s >= len(PIXEL_DOMAINS)].index)
    missing = [month for month in targets["month"] if month not in complete]
    if missing:
        print(f"Fetching {len(missing)} pixel MODIS dust months with {WORKERS} workers")
        frames = [existing] if not existing.empty else []
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            future_map = {executor.submit(fetch_month, month): month for month in missing}
            completed = 0
            for future in as_completed(future_map):
                month = future_map[future]
                rows = future.result()
                frames.append(pd.DataFrame(rows))
                save_raw(pd.concat(frames, ignore_index=True))
                completed += 1
                print(f"{completed:02d}/{len(missing):02d} {month}")
    return pd.read_csv(RAW_PIXEL_OUT).sort_values(["month", "domain"]).reset_index(drop=True)


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    rename = {}
    for column in out.columns:
        renamed = column.replace("_p10", "_p10").replace("_p50", "_p50").replace("_p90", "_p90")
        renamed = renamed.replace("_percentile_10", "_p10")
        renamed = renamed.replace("_percentile_50", "_p50")
        renamed = renamed.replace("_percentile_90", "_p90")
        rename[column] = renamed
    return out.rename(columns=rename)


def join_context(pixel: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    out = normalize_columns(pixel).merge(targets, on="month", how="inner")
    domain = pd.read_csv(DOMAIN_MONTHLY)[
        [
            "month",
            "domain",
            "mcd43_wsa_shortwave_albedo_anom",
            "modis_snow_albedo_fraction_anom",
            "dust_dep_mg_m2_month_anom",
        ]
    ]
    out = out.merge(domain, on=["month", "domain"], how="left")
    dep = pd.read_csv(DEPOSITION_MONTHLY)
    keep = ["month"]
    for domain_name in PIXEL_DOMAINS:
        keep.append(f"{domain_name}_dust_dep_mg_m2_month")
    dep_long = dep[keep].melt("month", var_name="domain_metric", value_name="dust_dep_mg_m2_month")
    dep_long["domain"] = dep_long["domain_metric"].str.replace("_dust_dep_mg_m2_month", "", regex=False)
    out = out.merge(dep_long[["month", "domain", "dust_dep_mg_m2_month"]], on=["month", "domain"], how="left")
    return out.sort_values(["rank_within_category", "domain"]).reset_index(drop=True)


def summarize(joined: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for domain, group in joined.groupby("domain"):
        rows.append(
            {
                "domain": domain,
                "target_months": group["month"].nunique(),
                "mean_dust_dep_mg_m2_month": group["dust_dep_mg_m2_month"].mean(),
                "mean_dust_dep_mg_m2_month_anom": group["dust_dep_mg_m2_month_anom"].mean(),
                "mean_domain_snow_albedo_anom": group["modis_snow_albedo_fraction_anom"].mean(),
                "mean_pixel_snow_albedo_anom_p50": group[
                    "modis_snow_albedo_fraction_pixel_anom_p50"
                ].mean(),
                "mean_pixel_snow_albedo_anom_p10": group[
                    "modis_snow_albedo_fraction_pixel_anom_p10"
                ].mean(),
                "mean_snow_pixel_fraction_lt_minus_0p05": group[
                    "snow_albedo_anom_lt_minus_0p05_mean"
                ].mean(),
                "mean_surface_pixel_fraction_lt_minus_0p01": group[
                    "surface_albedo_anom_lt_minus_0p01_mean"
                ].mean(),
                "mean_valid_snow_pixel_count": group["modis_snow_albedo_fraction_count"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("domain")


def plot_screen(joined: pd.DataFrame, summary: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=300, constrained_layout=True)
    for domain, group in joined.groupby("domain"):
        group = group.sort_values("rank_within_category")
        axes[0].plot(
            group["rank_within_category"],
            group["modis_snow_albedo_fraction_pixel_anom_p50"] * 100,
            marker="o",
            markersize=2.5,
            linewidth=1.0,
            color=DOMAIN_COLORS[domain],
            label=DOMAIN_LABELS[domain],
        )
    axes[0].axhline(0, color="black", linewidth=0.7)
    axes[0].set_xlabel("Coarse-dust target rank")
    axes[0].set_ylabel("Snow-albedo anomaly p50 (percentage points)")
    axes[0].set_title("Pixel-median snow anomaly")
    axes[0].legend(frameon=False, fontsize=7)

    x = np.arange(len(summary))
    colors = [DOMAIN_COLORS[d] for d in summary["domain"]]
    axes[1].bar(x, summary["mean_snow_pixel_fraction_lt_minus_0p05"], color=colors)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([DOMAIN_LABELS[d] for d in summary["domain"]])
    axes[1].set_ylim(0, max(0.2, float(summary["mean_snow_pixel_fraction_lt_minus_0p05"].max()) * 1.25))
    axes[1].set_ylabel("Fraction of valid snow pixels")
    axes[1].set_title("Anomaly below -5 percentage points")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.4)
    axes[0].text(-0.18, 1.04, "a", transform=axes[0].transAxes, fontsize=10, fontweight="bold")
    axes[1].text(-0.18, 1.04, "b", transform=axes[1].transAxes, fontsize=10, fontweight="bold")
    fig.savefig(FIGURE_OUT)
    fig.savefig(FIGURE_PDF_OUT)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    targets = selected_dust_targets()
    pixel = download_pixel_stats(targets)
    joined = join_context(pixel, targets)
    summary = summarize(joined)
    joined.to_csv(TABLE_OUT, index=False)
    summary.to_csv(SUMMARY_OUT, index=False)
    plot_screen(joined, summary)

    assert joined["month"].nunique() == len(targets)
    assert set(PIXEL_DOMAINS).issubset(set(joined["domain"]))
    assert joined["modis_snow_albedo_fraction_pixel_anom_p50"].notna().any()
    assert summary["mean_valid_snow_pixel_count"].gt(0).all()
    assert FIGURE_OUT.exists() and FIGURE_OUT.stat().st_size > 0
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
