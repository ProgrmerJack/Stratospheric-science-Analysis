from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
for _table_group in ("ingest", "validation", "regimes", "impacts", "trajectories"):
    (TABLE_DIR / _table_group).mkdir(parents=True, exist_ok=True)
CHART_DIR = OUTPUT_DIR / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)


REGIME_ORDER = [
    "Fine-mode stagnation",
    "Coarse dust transport",
    "Mixed stagnation-dust",
    "Weak/background",
    "Transition",
]

REGIME_COLORS = {
    "Fine-mode stagnation": "#3f6fa6",
    "Coarse dust transport": "#b67a32",
    "Mixed stagnation-dust": "#7b4f9e",
    "Weak/background": "#b9c2c9",
    "Transition": "#5b8f5a",
}


def q(frame: pd.DataFrame, column: str, prob: float) -> float:
    return float(frame[column].quantile(prob)) if column in frame else np.nan


def high(row: pd.Series, column: str, threshold: float) -> bool:
    return bool(pd.notna(row.get(column)) and pd.notna(threshold) and row[column] >= threshold)


def low(row: pd.Series, column: str, threshold: float) -> bool:
    return bool(pd.notna(row.get(column)) and pd.notna(threshold) and row[column] <= threshold)


def classify_month(row: pd.Series, thresholds: dict[str, float]) -> str:
    stability_high = high(row, "theta_gradient_med", thresholds["theta_q75"]) or high(
        row, "era5_dushanbe_theta_gradient_700_925_K", thresholds["local_theta_q75"]
    )
    shallow_blh = low(row, "era5_dushanbe_blh_m", thresholds["local_blh_q25"]) or low(
        row, "era5_blh_m", thresholds["blh_q25"]
    )
    weak_wind = low(row, "era5_wind10_ms", thresholds["wind_q50"]) or low(
        row, "era5_dushanbe_wind10_ms", thresholds["local_wind_q50"]
    )
    fine_signal = (
        high(row, "FineModeFraction_500nm[eta]", thresholds["aeronet_fine_fraction_q75"])
        or high(row, "merra_fine_fraction", thresholds["merra_fine_fraction_q75"])
    ) and (
        high(row, "Fine_Mode_AOD_500nm[tau_f]", thresholds["aeronet_fine_aod_q50"])
        or high(row, "merra_fine_exttau", thresholds["merra_fine_exttau_q50"])
    )
    stagnation = stability_high and (shallow_blh or weak_wind)

    dust_signal = (
        high(row, "Coarse_Mode_AOD_500nm[tau_c]", thresholds["aeronet_coarse_aod_q75"])
        or high(row, "regional_DUEXTTAU", thresholds["merra_dust_q75"])
        or high(row, "regional_dust_aod", thresholds["caliop_dust_q75"])
        or high(row, "regional_polluted_dust_aod", thresholds["caliop_polluted_dust_q75"])
    )
    weak_signal = (
        low(row, "Total_AOD_500nm[tau_a]", thresholds["aeronet_total_q25"])
        and low(row, "regional_TOTEXTTAU", thresholds["merra_total_q25"])
        and not dust_signal
        and not fine_signal
    )

    if dust_signal and (fine_signal or stagnation):
        return "Mixed stagnation-dust"
    if fine_signal and stagnation:
        return "Fine-mode stagnation"
    if dust_signal:
        return "Coarse dust transport"
    if weak_signal:
        return "Weak/background"
    return "Transition"


def classify_regimes(
    monthly: pd.DataFrame,
    high_quantile: float = 0.75,
    low_quantile: float = 0.25,
    write_thresholds: bool = True,
) -> pd.DataFrame:
    out = monthly.copy()
    date = pd.to_datetime(out["month"])
    out["year"] = date.dt.year
    out["calendar_month"] = date.dt.month
    out["season"] = np.select(
        [out["calendar_month"].isin([12, 1, 2]), out["calendar_month"].isin([3, 4, 5]), out["calendar_month"].isin([6, 7, 8])],
        ["DJF", "MAM", "JJA"],
        default="SON",
    )
    thresholds = {
        "theta_q75": q(out, "theta_gradient_med", high_quantile),
        "local_theta_q75": q(out, "era5_dushanbe_theta_gradient_700_925_K", high_quantile),
        "blh_q25": q(out, "era5_blh_m", low_quantile),
        "local_blh_q25": q(out, "era5_dushanbe_blh_m", low_quantile),
        "wind_q50": q(out, "era5_wind10_ms", 0.50),
        "local_wind_q50": q(out, "era5_dushanbe_wind10_ms", 0.50),
        "aeronet_fine_fraction_q75": q(out, "FineModeFraction_500nm[eta]", high_quantile),
        "merra_fine_fraction_q75": q(out, "merra_fine_fraction", high_quantile),
        "aeronet_fine_aod_q50": q(out, "Fine_Mode_AOD_500nm[tau_f]", 0.50),
        "merra_fine_exttau_q50": q(out, "merra_fine_exttau", 0.50),
        "aeronet_coarse_aod_q75": q(out, "Coarse_Mode_AOD_500nm[tau_c]", high_quantile),
        "merra_dust_q75": q(out, "regional_DUEXTTAU", high_quantile),
        "caliop_dust_q75": q(out, "regional_dust_aod", high_quantile),
        "caliop_polluted_dust_q75": q(out, "regional_polluted_dust_aod", high_quantile),
        "aeronet_total_q25": q(out, "Total_AOD_500nm[tau_a]", low_quantile),
        "merra_total_q25": q(out, "regional_TOTEXTTAU", low_quantile),
    }
    out["regime"] = out.apply(classify_month, axis=1, thresholds=thresholds)
    if write_thresholds:
        pd.DataFrame([thresholds]).to_csv(TABLE_DIR / "regimes" / "aerosol_regime_thresholds.csv", index=False)
    return out


def regime_summary(regimes: pd.DataFrame) -> pd.DataFrame:
    return (
        regimes.groupby(["season", "regime"], dropna=False)
        .size()
        .rename("months")
        .reset_index()
        .sort_values(["season", "months"], ascending=[True, False])
    )


SEASONAL_METRICS = {
    "Stability": "theta_gradient_med",
    "BLH": "era5_dushanbe_blh_m",
    "Fine fraction": "FineModeFraction_500nm[eta]",
    "Dust AOD": "regional_DUEXTTAU",
    "CALIOP dust": "regional_dust_aod",
}


def seasonal_structure(regimes: pd.DataFrame) -> pd.DataFrame:
    """Calendar-month medians of each side-panel metric and their 0-1 rescaling (Fig. 3b)."""
    months = list(range(1, 13))
    out = pd.DataFrame({"calendar_month": months})
    for label, column in SEASONAL_METRICS.items():
        if column not in regimes:
            continue
        values = regimes.groupby("calendar_month")[column].median().reindex(months).astype(float)
        scaled = (values - values.min()) / (values.max() - values.min()) if values.max() != values.min() else values * 0
        out[f"{label} (median)"] = values.to_numpy()
        out[f"{label} (normalized)"] = scaled.to_numpy()
        out[f"{label} (n months)"] = regimes.groupby("calendar_month")[column].count().reindex(months).to_numpy()
    return out


def save_regime_matrix(regimes: pd.DataFrame) -> None:
    years = list(range(int(regimes["year"].min()), int(regimes["year"].max()) + 1))
    months = list(range(1, 13))
    code = {name: idx for idx, name in enumerate(REGIME_ORDER)}
    matrix = np.full((12, len(years)), np.nan)
    for row in regimes.itertuples():
        matrix[int(row.calendar_month) - 1, years.index(int(row.year))] = code[row.regime]

    fig = plt.figure(figsize=(9.2, 5.4), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[2.8, 1.2], wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    cmap = mcolors.ListedColormap([REGIME_COLORS[name] for name in REGIME_ORDER])
    norm = mcolors.BoundaryNorm(np.arange(-0.5, len(REGIME_ORDER) + 0.5), cmap.N)
    ax.imshow(matrix, aspect="auto", cmap=cmap, norm=norm)
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels(years, rotation=90, fontsize=7)
    ax.set_yticks(range(12))
    ax.set_yticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_title("Monthly aerosol regimes, 2010-2025")
    ax.set_xlabel("Year")
    ax.set_ylabel("Month")

    handles = [plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=REGIME_COLORS[name], markersize=8, label=name) for name in REGIME_ORDER]
    ax.legend(handles=handles, frameon=False, fontsize=7, bbox_to_anchor=(0.0, -0.18), loc="upper left", ncol=2)

    side = fig.add_subplot(gs[0, 1])
    structure = seasonal_structure(regimes)
    for label in SEASONAL_METRICS:
        if f"{label} (normalized)" not in structure:
            continue
        side.plot(structure[f"{label} (normalized)"], structure["calendar_month"], marker="o", linewidth=1.4,
                  markersize=3, label=label)
    side.invert_yaxis()
    side.set_yticks(months)
    side.set_yticklabels([])
    side.set_xlabel("Normalized median")
    side.set_title("Seasonal metric structure")
    side.grid(alpha=0.25)
    side.legend(frameon=False, fontsize=7)
    for panel_ax, letter, x_pos in ((ax, "a", -0.1), (side, "b", -0.2)):
        panel_ax.text(x_pos, 1.02, letter, transform=panel_ax.transAxes, fontsize=11, fontweight="bold",
                      ha="left", va="bottom")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "aerosol_regime_matrix.png", bbox_inches="tight")
    fig.savefig(CHART_DIR / "aerosol_regime_matrix.pdf", bbox_inches="tight")
    plt.close(fig)


def save_regime_summary(regimes: pd.DataFrame) -> None:
    counts = regimes.groupby(["season", "regime"]).size().unstack(fill_value=0).reindex(columns=REGIME_ORDER, fill_value=0)
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=220)
    bottom = np.zeros(len(counts))
    x = np.arange(len(counts.index))
    for regime in REGIME_ORDER:
        values = counts[regime].values
        ax.bar(x, values, bottom=bottom, color=REGIME_COLORS[regime], label=regime)
        bottom += values
    ax.set_xticks(x)
    ax.set_xticklabels(counts.index)
    ax.set_ylabel("Months")
    ax.set_title("Regime frequency by season")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "aerosol_regime_frequency.png")
    plt.close(fig)


def self_check(regimes: pd.DataFrame) -> None:
    assert len(regimes) >= 180, "expected a near-complete 2010-2025 monthly table"
    assert regimes["regime"].nunique() >= 4, "classifier should retain at least four regimes"
    for name in ["aerosol_regime_monthly.csv", "aerosol_regime_summary.csv", "aerosol_regime_thresholds.csv"]:
        path = TABLE_DIR / "regimes" / name
        assert path.exists() and path.stat().st_size > 0, f"missing {name}"
    for name in ["aerosol_regime_matrix.png", "aerosol_regime_frequency.png"]:
        path = CHART_DIR / name
        assert path.exists() and path.stat().st_size > 0, f"missing {name}"


def main() -> None:
    monthly = pd.read_csv(TABLE_DIR / "validation" / "reanalysis_validation_monthly.csv")
    regimes = classify_regimes(monthly)
    regimes.to_csv(TABLE_DIR / "regimes" / "aerosol_regime_monthly.csv", index=False)
    regime_summary(regimes).to_csv(TABLE_DIR / "regimes" / "aerosol_regime_summary.csv", index=False)
    save_regime_matrix(regimes)
    save_regime_summary(regimes)
    self_check(regimes)
    print(regimes["regime"].value_counts().to_string())


if __name__ == "__main__":
    main()

