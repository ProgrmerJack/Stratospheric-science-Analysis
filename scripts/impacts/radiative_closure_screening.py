from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

BASE_DIR = Path(__file__).resolve().parents[2]
TABLE_DIR = BASE_DIR / "outputs" / "tables"
OUT_DIR = TABLE_DIR / "impacts"
CHART_DIR = BASE_DIR / "outputs" / "charts"

MODIS_MONTHLY = OUT_DIR / "modis_snow_albedo_regime_monthly.csv"
CERES_MONTHLY = OUT_DIR / "ceres_flux_regime_monthly.csv"
MONTHLY_OUT = OUT_DIR / "radiative_closure_monthly.csv"
SUMMARY_OUT = OUT_DIR / "radiative_closure_regime_summary.csv"
CORR_OUT = OUT_DIR / "radiative_closure_correlations.csv"
FIGURE_OUT = CHART_DIR / "radiative_closure_screening.png"
FIGURE_PDF_OUT = CHART_DIR / "radiative_closure_screening.pdf"

DOMAINS = ("pamir", "tien_shan")
REGIME_ORDER = ["Fine-mode stagnation", "Coarse dust transport", "Mixed stagnation-dust", "Transition"]
REGIME_COLORS = {
    "Fine-mode stagnation": "#0072B2",
    "Coarse dust transport": "#D55E00",
    "Mixed stagnation-dust": "#009E73",
    "Transition": "#999999",
}


def long_ceres() -> pd.DataFrame:
    ceres = pd.read_csv(CERES_MONTHLY)
    rows = []
    for domain in DOMAINS:
        cols = {
            "month": "month",
            f"{domain}_sfc_net_sw_clr_t_mon": "ceres_sfc_net_sw_clr_wm2",
            f"{domain}_sfc_net_sw_clr_t_mon_anom": "ceres_sfc_net_sw_clr_anom_wm2",
            f"{domain}_toa_sw_clr_t_mon_anom": "ceres_toa_sw_clr_anom_wm2",
        }
        rows.append(ceres[list(cols)].rename(columns=cols).assign(domain=domain))
    return pd.concat(rows, ignore_index=True)


def make_monthly() -> pd.DataFrame:
    modis = pd.read_csv(MODIS_MONTHLY)
    modis = modis[modis["domain"].isin(DOMAINS)].copy()
    df = modis.merge(long_ceres(), on=["month", "domain"], how="inner")
    df["estimated_down_sw_clr_wm2"] = df["ceres_sfc_net_sw_clr_wm2"] / (
        1 - df["mcd43_wsa_shortwave_albedo"].clip(upper=0.95)
    )
    df["albedo_implied_sfc_net_sw_anom_wm2"] = (
        -df["mcd43_wsa_shortwave_albedo_anom"] * df["estimated_down_sw_clr_wm2"]
    )
    df["closure_residual_wm2"] = (
        df["ceres_sfc_net_sw_clr_anom_wm2"] - df["albedo_implied_sfc_net_sw_anom_wm2"]
    )
    return df.sort_values(["month", "domain"])


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby(["domain", "regime"], as_index=False)
        .agg(
            months=("month", "nunique"),
            mean_dust_dep_mg_m2_month=("dust_dep_mg_m2_month", "mean"),
            mean_mcd43_wsa_albedo_anom_pct=("mcd43_wsa_shortwave_albedo_anom", lambda s: 100 * s.mean()),
            mean_modis_snow_albedo_anom_pct=("modis_snow_albedo_fraction_anom", lambda s: 100 * s.mean()),
            mean_albedo_implied_sfc_sw_anom_wm2=("albedo_implied_sfc_net_sw_anom_wm2", "mean"),
            mean_ceres_sfc_sw_anom_wm2=("ceres_sfc_net_sw_clr_anom_wm2", "mean"),
            mean_closure_residual_wm2=("closure_residual_wm2", "mean"),
        )
        .sort_values(["domain", "regime"])
    )
    order = {regime: i for i, regime in enumerate(REGIME_ORDER)}
    return out.assign(_order=out["regime"].map(order).fillna(99)).sort_values(["domain", "_order"]).drop(columns="_order")


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pairs = [
        ("dust_dep_mg_m2_month_anom", "albedo_implied_sfc_net_sw_anom_wm2"),
        ("albedo_implied_sfc_net_sw_anom_wm2", "ceres_sfc_net_sw_clr_anom_wm2"),
        ("dust_dep_mg_m2_month_anom", "ceres_sfc_net_sw_clr_anom_wm2"),
    ]
    for domain, group in df.groupby("domain"):
        for x, y in pairs:
            sub = group[[x, y]].dropna()
            r, p = pearsonr(sub[x], sub[y])
            rows.append({"domain": domain, "x": x, "y": y, "n": len(sub), "r": r, "p": p})
    return pd.DataFrame(rows)


def plot_summary(summary: pd.DataFrame) -> None:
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
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=300, sharey=True, constrained_layout=True)
    for ax, metric, title in [
        (axes[0], "mean_albedo_implied_sfc_sw_anom_wm2", "MODIS-implied SW anomaly"),
        (axes[1], "mean_ceres_sfc_sw_anom_wm2", "CERES observed SW anomaly"),
    ]:
        pivot = (
            summary[summary["regime"].isin(REGIME_ORDER)]
            .pivot(index="regime", columns="domain", values=metric)
            .reindex(REGIME_ORDER)
        )
        y = np.arange(len(pivot))
        height = 0.34
        for i, domain in enumerate(DOMAINS):
            ax.barh(
                y + (i - 0.5) * height,
                pivot[domain],
                height=height,
                label=domain.replace("_", " ").title(),
                color="#0072B2" if domain == "pamir" else "#D55E00",
            )
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(pivot.index)
        ax.invert_yaxis()
        ax.set_xlabel("W m-2")
        ax.set_title(title)
        ax.grid(axis="x", color="#DDDDDD", linewidth=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    axes[0].text(-0.16, 1.04, "a", transform=axes[0].transAxes, fontsize=10, fontweight="bold")
    axes[1].text(-0.16, 1.04, "b", transform=axes[1].transAxes, fontsize=10, fontweight="bold")
    fig.savefig(FIGURE_OUT)
    fig.savefig(FIGURE_PDF_OUT)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    monthly = make_monthly()
    summary = summarize(monthly)
    corr = correlations(monthly)
    monthly.to_csv(MONTHLY_OUT, index=False)
    summary.to_csv(SUMMARY_OUT, index=False)
    corr.to_csv(CORR_OUT, index=False)
    plot_summary(summary)

    assert len(monthly) >= 300
    assert set(DOMAINS).issubset(set(monthly["domain"]))
    assert FIGURE_OUT.exists() and FIGURE_OUT.stat().st_size > 0
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(corr.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
