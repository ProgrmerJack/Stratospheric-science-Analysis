from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data" / "ceres"
OUTPUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
for _table_group in ("ingest", "validation", "regimes", "impacts", "trajectories"):
    (TABLE_DIR / _table_group).mkdir(parents=True, exist_ok=True)
CHART_DIR = OUTPUT_DIR / "charts"
CERES_PATH = DATA_DIR / "CERES_EBAF_Edition4.2.1_200003-202512.nc"
CHART_DIR.mkdir(parents=True, exist_ok=True)

DOMAINS = {
    "central_asia": {"lat_min": 35.0, "lat_max": 50.0, "lon_min": 55.0, "lon_max": 90.0},
    "pamir": {"lat_min": 36.5, "lat_max": 39.7, "lon_min": 68.0, "lon_max": 75.5},
    "tien_shan": {"lat_min": 40.0, "lat_max": 44.8, "lon_min": 68.0, "lon_max": 85.5},
}

VARIABLES = [
    "toa_sw_clr_t_mon",
    "toa_net_clr_t_mon",
    "sfc_net_sw_clr_t_mon",
    "sfc_net_tot_clr_t_mon",
]

REGIME_ORDER = ["Fine-mode stagnation", "Coarse dust transport", "Mixed stagnation-dust", "Weak/background", "Transition"]
REGIME_COLORS = {
    "Fine-mode stagnation": "#3f6fa6",
    "Coarse dust transport": "#b67a32",
    "Mixed stagnation-dust": "#7b4f9e",
    "Weak/background": "#b9c2c9",
    "Transition": "#5b8f5a",
}


def weighted_domain_series(ds: xr.Dataset, variable: str, domain: dict[str, float]) -> pd.Series:
    sub = ds[variable].sel(lat=slice(domain["lat_min"], domain["lat_max"]), lon=slice(domain["lon_min"], domain["lon_max"]))
    weights = np.cos(np.deg2rad(sub["lat"]))
    series = sub.weighted(weights).mean(("lat", "lon")).to_series()
    return series


def extract_fluxes() -> pd.DataFrame:
    with xr.open_dataset(CERES_PATH) as ds:
        frames = []
        for domain_name, domain in DOMAINS.items():
            frame = pd.DataFrame({"month": pd.to_datetime(ds["time"].values).strftime("%Y-%m")})
            for variable in VARIABLES:
                frame[f"{domain_name}_{variable}"] = weighted_domain_series(ds, variable, domain).values
            frames.append(frame)
    out = frames[0]
    for frame in frames[1:]:
        out = out.merge(frame, on="month", how="outer")
    out = out[(out["month"] >= "2010-01") & (out["month"] <= "2025-10")].copy()
    return out


def add_anomalies(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["calendar_month"] = pd.to_datetime(out["month"]).dt.month
    for column in [c for c in out.columns if c.endswith("_mon")]:
        out[f"{column}_anom"] = out[column] - out.groupby("calendar_month")[column].transform("mean")
    return out


def summarize(joined: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for domain in DOMAINS:
        for regime, group in joined.groupby("regime"):
            rows.append(
                {
                    "domain": domain,
                    "regime": regime,
                    "months": group["month"].nunique(),
                    "toa_sw_clear_anom_Wm2": group[f"{domain}_toa_sw_clr_t_mon_anom"].mean(),
                    "toa_net_clear_anom_Wm2": group[f"{domain}_toa_net_clr_t_mon_anom"].mean(),
                    "surface_net_sw_clear_anom_Wm2": group[f"{domain}_sfc_net_sw_clr_t_mon_anom"].mean(),
                    "surface_net_total_clear_anom_Wm2": group[f"{domain}_sfc_net_tot_clr_t_mon_anom"].mean(),
                }
            )
    return pd.DataFrame(rows).sort_values(["domain", "regime"])


def save_figure(summary: pd.DataFrame) -> None:
    plot = summary[summary["domain"].isin(["pamir", "tien_shan"])].copy()
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), dpi=220, sharey=False)
    for ax, metric, title in [
        (axes[0], "toa_sw_clear_anom_Wm2", "TOA outgoing SW clear-sky anomaly"),
        (axes[1], "surface_net_sw_clear_anom_Wm2", "Surface net SW clear-sky anomaly"),
    ]:
        sub = plot.pivot(index="regime", columns="domain", values=metric).reindex(REGIME_ORDER).dropna(how="all")
        x = np.arange(len(sub))
        width = 0.35
        for i, domain in enumerate(["pamir", "tien_shan"]):
            ax.bar(x + (i - 0.5) * width, sub[domain], width=width, label=domain.replace("_", " ").title())
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(sub.index, rotation=60, ha="right", fontsize=7)
        ax.set_title(title)
        ax.set_ylabel("W m-2")
        ax.grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "ceres_flux_anomalies_by_regime.png", bbox_inches="tight")
    plt.close(fig)


def self_check(monthly: pd.DataFrame, summary: pd.DataFrame) -> None:
    assert len(monthly) == 190, "expected 190 monthly CERES records for 2010-01 to 2025-10"
    assert not summary.empty
    figure = CHART_DIR / "ceres_flux_anomalies_by_regime.png"
    assert figure.exists() and figure.stat().st_size > 0


def main() -> None:
    monthly = extract_fluxes()
    monthly.to_csv(DATA_DIR / "ceres_flux_monthly_2010_2025.csv", index=False)
    regimes = pd.read_csv(TABLE_DIR / "regimes" / "aerosol_regime_monthly.csv")[["month", "regime", "season"]]
    joined = add_anomalies(monthly).merge(regimes, on="month", how="left")
    joined.to_csv(TABLE_DIR / "impacts" / "ceres_flux_regime_monthly.csv", index=False)
    summary = summarize(joined)
    summary.to_csv(TABLE_DIR / "impacts" / "ceres_flux_regime_summary.csv", index=False)
    save_figure(summary)
    self_check(monthly, summary)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

