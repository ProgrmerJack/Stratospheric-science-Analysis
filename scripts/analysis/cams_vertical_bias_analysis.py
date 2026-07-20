from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
TABLE_DIR = BASE_DIR / "outputs" / "tables"
VALIDATION_DIR = TABLE_DIR / "validation"
CHART_DIR = BASE_DIR / "outputs" / "charts"
CAMS_MONTHLY = BASE_DIR / "Data" / "cams" / "eac4" / "cams_eac4_dust_profiles_monthly.csv"
CALIOP_MONTHLY = VALIDATION_DIR / "caliop_vertical_regime_monthly.csv"

MONTHLY_OUT = VALIDATION_DIR / "caliop_cams_vertical_bias_monthly.csv"
SUMMARY_OUT = VALIDATION_DIR / "caliop_cams_vertical_bias_summary.csv"
STATUS_OUT = VALIDATION_DIR / "caliop_cams_vertical_bias_status.csv"
FIGURE_OUT = CHART_DIR / "caliop_cams_vertical_bias.png"
FIGURE_PDF_OUT = CHART_DIR / "caliop_cams_vertical_bias.pdf"

REGIME_ORDER = [
    "Fine-mode stagnation",
    "Coarse dust transport",
    "Mixed stagnation-dust",
    "Transition",
    "Weak/background",
]
BINS = ["0_2km", "2_5km", "5_10km", "10_15km"]


def blocked(message: str) -> None:
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"status": "blocked", "message": message}]).to_csv(STATUS_OUT, index=False)
    print(message)


def overlap(row: pd.Series) -> float:
    total = 0.0
    for label in BINS:
        c = row.get(f"caliop_dust_polluted_fraction_{label}")
        m = row.get(f"cams_dust_fraction_{label}")
        if np.isfinite(c) and np.isfinite(m):
            total += min(float(c), float(m))
    return total


def main() -> None:
    if not CAMS_MONTHLY.exists():
        blocked(f"Missing CAMS profile table: {CAMS_MONTHLY}")
        return
    if not CALIOP_MONTHLY.exists():
        blocked(f"Missing CALIOP vertical table: {CALIOP_MONTHLY}")
        return
    cams = pd.read_csv(CAMS_MONTHLY)
    cams = cams[cams["scope"].eq("regional")].copy()
    rename = {
        "dust_center_altitude_km": "cams_dust_center_altitude_km",
        **{f"dust_fraction_{label}": f"cams_dust_fraction_{label}" for label in BINS},
    }
    cams = cams.rename(columns=rename)[["month"] + list(rename.values())]
    cal = pd.read_csv(CALIOP_MONTHLY)
    rename_cal = {
        "dust_plus_polluted_dust_center_altitude_km": "caliop_dust_polluted_center_altitude_km",
        "dust_plus_polluted_dust_normalized_fraction_0_2km": "caliop_dust_polluted_fraction_0_2km",
        "dust_plus_polluted_dust_normalized_fraction_2_5km": "caliop_dust_polluted_fraction_2_5km",
        "dust_plus_polluted_dust_normalized_fraction_5_10km": "caliop_dust_polluted_fraction_5_10km",
        "dust_plus_polluted_dust_normalized_fraction_10_15km": "caliop_dust_polluted_fraction_10_15km",
    }
    cal = cal.rename(columns=rename_cal)
    needed = ["month", "regime", "caliop_dust_polluted_center_altitude_km"] + [
        f"caliop_dust_polluted_fraction_{label}" for label in BINS
    ]
    joined = cal[[col for col in needed if col in cal.columns]].merge(cams, on="month", how="inner")
    if joined.empty:
        blocked("CAMS and CALIOP profile tables have no overlapping months.")
        return
    joined["cams_minus_caliop_center_altitude_km"] = (
        joined["cams_dust_center_altitude_km"] - joined["caliop_dust_polluted_center_altitude_km"]
    )
    joined["vertical_overlap_score"] = joined.apply(overlap, axis=1)
    for label in BINS:
        joined[f"cams_minus_caliop_fraction_{label}"] = (
            joined[f"cams_dust_fraction_{label}"] - joined[f"caliop_dust_polluted_fraction_{label}"]
        )
    summary = (
        joined.groupby("regime", as_index=False)
        .agg(
            months=("month", "nunique"),
            mean_vertical_overlap_score=("vertical_overlap_score", "mean"),
            mean_center_height_bias_km=("cams_minus_caliop_center_altitude_km", "mean"),
            mean_near_surface_fraction_bias=("cams_minus_caliop_fraction_0_2km", "mean"),
            mean_free_troposphere_fraction_bias=("cams_minus_caliop_fraction_2_5km", "mean"),
        )
        .assign(_order=lambda d: d["regime"].map({r: i for i, r in enumerate(REGIME_ORDER)}).fillna(99))
        .sort_values("_order")
        .drop(columns="_order")
    )
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    joined.to_csv(MONTHLY_OUT, index=False)
    summary.to_csv(SUMMARY_OUT, index=False)
    pd.DataFrame([{"status": "ok", "message": "", "months": joined["month"].nunique()}]).to_csv(STATUS_OUT, index=False)

    plot = summary[summary["regime"].isin(REGIME_ORDER)].set_index("regime").reindex(REGIME_ORDER).dropna(how="all")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), dpi=300, constrained_layout=True)
    axes[0].barh(plot.index, plot["mean_center_height_bias_km"], color="#4C78A8")
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].set_xlabel("CAMS - CALIOP center altitude (km)")
    axes[1].barh(plot.index, plot["mean_vertical_overlap_score"], color="#F58518")
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("Vertical overlap score")
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", color="#DDDDDD", linewidth=0.4)
    fig.savefig(FIGURE_OUT)
    fig.savefig(FIGURE_PDF_OUT)
    plt.close(fig)
    assert MONTHLY_OUT.exists() and SUMMARY_OUT.exists() and FIGURE_OUT.exists()
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
