from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
for _table_group in ("ingest", "validation", "regimes", "impacts", "trajectories"):
    (TABLE_DIR / _table_group).mkdir(parents=True, exist_ok=True)
CHART_DIR = OUTPUT_DIR / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)


def save_stability_timeseries(monthly: pd.DataFrame) -> None:
    x = pd.to_datetime(monthly["month"])
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
    ax.plot(x, monthly["theta_gradient_med"], color="#2f5d8c", linewidth=1.8, label="IGRA regional")
    ax.plot(x, monthly["era5_theta_gradient_700_925_K"], color="#d08c2f", linewidth=1.4, alpha=0.9, label="ERA5 regional")
    ax.set_ylabel(r"$\theta_{700}-\theta_{925}$ (K)")
    ax.set_title("Regional lower-tropospheric stability over Central Asia")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "stability_line.png")
    plt.close(fig)


def save_stability_validation(monthly: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 4.6), dpi=200)
    ax.scatter(monthly["era5_theta_gradient_700_925_K"], monthly["theta_gradient_med"], s=18, alpha=0.75)
    ax.set_xlabel(r"ERA5 regional $\theta_{700}-\theta_{925}$ (K)")
    ax.set_ylabel(r"IGRA regional $\theta_{700}-\theta_{925}$ (K)")
    ax.set_title("ERA5 gridded counterpart to radiosonde stability")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "era5_igra_stability_validation.png")
    plt.close(fig)


def save_aerosol_validation(monthly: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0), dpi=200)
    axes[0].scatter(monthly["Coarse_Mode_AOD_500nm[tau_c]"], monthly["regional_DUEXTTAU"], s=18, alpha=0.75, color="#8c6d31")
    axes[0].set_xlabel("AERONET coarse AOD")
    axes[0].set_ylabel("MERRA-2 dust extinction AOD")
    axes[0].set_title("Dust validation")
    axes[0].grid(alpha=0.25)
    axes[1].scatter(monthly["FineModeFraction_500nm[eta]"], monthly["merra_fine_fraction"], s=18, alpha=0.75, color="#3b7ea1")
    axes[1].set_xlabel("AERONET fine-mode fraction")
    axes[1].set_ylabel("MERRA-2 fine-species fraction")
    axes[1].set_title("Aerosol partition validation")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "merra2_aeronet_aerosol_validation.png")
    plt.close(fig)


def save_aeronet_size_modes(monthly: pd.DataFrame) -> None:
    sub = monthly.dropna(subset=["Fine_Mode_AOD_500nm[tau_f]", "Coarse_Mode_AOD_500nm[tau_c]"])
    if sub.empty:
        return
    x = pd.to_datetime(sub["month"])
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=200)
    ax.fill_between(
        x,
        0,
        sub["Fine_Mode_AOD_500nm[tau_f]"],
        label="Fine mode",
        color="#4c78a8",
        alpha=0.78,
        linewidth=0,
    )
    ax.fill_between(
        x,
        sub["Fine_Mode_AOD_500nm[tau_f]"],
        sub["Fine_Mode_AOD_500nm[tau_f]"] + sub["Coarse_Mode_AOD_500nm[tau_c]"],
        label="Coarse mode",
        color="#b2793c",
        alpha=0.78,
        linewidth=0,
    )
    ax.set_ylabel("AERONET 500 nm AOD")
    ax.set_title("Dushanbe aerosol size partitioning")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "aeronet_size_modes_timeseries.png")
    plt.close(fig)


def save_correlation_panel(correlations: pd.DataFrame) -> None:
    priority = {
        "IGRA regional vs ERA5 regional stability": "IGRA vs ERA5 stability",
        "ERA5 regional vs ERA5 Dushanbe stability": "Regional vs Dushanbe ERA5",
        "IGRA stability vs ERA5 BLH": "Stability vs ERA5 BLH",
        "AERONET fine fraction vs MERRA-2 fine fraction": "AERONET vs MERRA-2 fine fraction",
        "IGRA stability vs regional AERONET fine fraction (>=2 sites)": "Stability vs two-site fine fraction",
        "Regional AERONET coarse vs MERRA-2 dust (>=2 sites)": "Two-site coarse AOD vs MERRA-2 dust",
        "AERONET coarse vs CALIOP dust AOD": "AERONET coarse AOD vs CALIOP dust",
        "MERRA-2 dust vs CALIOP dust AOD": "MERRA-2 dust vs CALIOP dust",
    }
    plot = correlations[correlations["comparison"].isin(priority)].copy()
    plot["display_label"] = plot["comparison"].map(priority)
    plot = plot.sort_values(["category", "r"])
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    palette = {
        "Meteorology": "#4c78a8",
        "Spatial coherence": "#72b7b2",
        "Meteorology/aerosol": "#54a24b",
        "Aerosol size": "#f58518",
        "Aerosol type": "#b279a2",
    }
    colors = [palette.get(category, "#777777") for category in plot["category"]]
    labels = [f"{row.display_label}" for row in plot.itertuples()]
    ax.barh(labels, plot["r"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Pearson r")
    ax.set_title("Cross-dataset checks by evidence type")
    handles = [
        plt.Line2D([0], [0], color=color, lw=6, label=category)
        for category, color in palette.items()
        if category in set(plot["category"])
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "validation_correlation_panel.png")
    plt.close(fig)


def save_caliop_panel(monthly: pd.DataFrame) -> None:
    if "regional_dust_aod" not in monthly.columns:
        return
    sub = monthly.dropna(subset=["regional_dust_aod", "regional_elevated_smoke_aod", "regional_polluted_dust_aod"])
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    x = pd.to_datetime(sub["month"])
    ax.plot(x, sub["regional_dust_aod"], label="Dust", color="#8c6d31")
    ax.plot(x, sub["regional_elevated_smoke_aod"], label="Elevated smoke", color="#b2182b")
    ax.plot(x, sub["regional_polluted_dust_aod"], label="Polluted dust", color="#4d9221")
    ax.set_ylabel("CALIOP regional AOD")
    ax.set_title("CALIOP lidar aerosol typing over Central Asia")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "caliop_lidar_typing_timeseries.png")
    plt.close(fig)


def main() -> None:
    monthly = pd.read_csv(TABLE_DIR / "validation" / "reanalysis_validation_monthly.csv")
    correlations = pd.read_csv(TABLE_DIR / "validation" / "reanalysis_validation_correlations.csv")
    save_stability_timeseries(monthly)
    save_stability_validation(monthly)
    save_aeronet_size_modes(monthly)
    save_aerosol_validation(monthly)
    save_correlation_panel(correlations)
    save_caliop_panel(monthly)


if __name__ == "__main__":
    main()

