from __future__ import annotations

from pathlib import Path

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
DEPOSITION_PATH = BASE_DIR / "Data" / "merra2" / "deposition" / "merra2_deposition_monthly_2010_2025.csv"
CHART_DIR.mkdir(parents=True, exist_ok=True)

DOMAINS = ["central_asia", "pamir", "tien_shan"]
REGIME_ORDER = ["Fine-mode stagnation", "Coarse dust transport", "Mixed stagnation-dust", "Weak/background", "Transition"]
REGIME_COLORS = {
    "Fine-mode stagnation": "#3f6fa6",
    "Coarse dust transport": "#b67a32",
    "Mixed stagnation-dust": "#7b4f9e",
    "Weak/background": "#b9c2c9",
    "Transition": "#5b8f5a",
}


def add_monthly_deposition(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    days = pd.to_datetime(out["month"]).dt.days_in_month
    seconds = days * 86400
    for domain in DOMAINS:
        dust_flux = out[f"{domain}_dust_dry_deposition"] + out[f"{domain}_dust_wet_deposition"]
        bc_flux = out[f"{domain}_bc_dry_deposition"] + out[f"{domain}_bc_wet_deposition"]
        oc_flux = out[f"{domain}_oc_dry_deposition"] + out[f"{domain}_oc_wet_deposition"]
        sulfate_flux = out[f"{domain}_sulfate_dry_deposition"] + out[f"{domain}_sulfate_wet_deposition"]
        out[f"{domain}_dust_dep_mg_m2_month"] = dust_flux * seconds * 1e6
        out[f"{domain}_bc_dep_ug_m2_month"] = bc_flux * seconds * 1e9
        out[f"{domain}_oc_dep_ug_m2_month"] = oc_flux * seconds * 1e9
        out[f"{domain}_sulfate_dep_ug_m2_month"] = sulfate_flux * seconds * 1e9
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
                    "mean_dust_dep_mg_m2_month": group[f"{domain}_dust_dep_mg_m2_month"].mean(),
                    "median_dust_dep_mg_m2_month": group[f"{domain}_dust_dep_mg_m2_month"].median(),
                    "mean_bc_dep_ug_m2_month": group[f"{domain}_bc_dep_ug_m2_month"].mean(),
                    "mean_oc_dep_ug_m2_month": group[f"{domain}_oc_dep_ug_m2_month"].mean(),
                    "mean_sulfate_dep_ug_m2_month": group[f"{domain}_sulfate_dep_ug_m2_month"].mean(),
                }
            )
    return pd.DataFrame(rows).sort_values(["domain", "mean_dust_dep_mg_m2_month"], ascending=[True, False])


def save_figure(summary: pd.DataFrame) -> None:
    plot_domains = ["pamir", "tien_shan", "central_asia"]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.6), dpi=220, sharey=True)
    for ax, domain in zip(axes, plot_domains):
        sub = summary[summary["domain"] == domain].set_index("regime").reindex(REGIME_ORDER).dropna(how="all")
        x = np.arange(len(sub))
        ax.bar(x, sub["mean_dust_dep_mg_m2_month"], color=[REGIME_COLORS[r] for r in sub.index])
        ax.set_title(domain.replace("_", " ").title())
        ax.set_xticks(x)
        ax.set_xticklabels(sub.index, rotation=60, ha="right", fontsize=7)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Dust deposition (mg m-2 month-1)")
    fig.suptitle("MERRA-2 dust deposition by aerosol regime", y=1.02)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "merra2_deposition_by_regime.png", bbox_inches="tight")
    plt.close(fig)


def self_check(joined: pd.DataFrame, summary: pd.DataFrame) -> None:
    assert len(joined) == 190, "expected full 2010-01 to 2025-10 MERRA-2 ADG coverage"
    assert joined["pamir_dust_dep_mg_m2_month"].notna().all()
    assert (summary["mean_dust_dep_mg_m2_month"] > 0).any()
    figure = CHART_DIR / "merra2_deposition_by_regime.png"
    assert figure.exists() and figure.stat().st_size > 0


def main() -> None:
    deposition = add_monthly_deposition(pd.read_csv(DEPOSITION_PATH))
    regimes = pd.read_csv(TABLE_DIR / "regimes" / "aerosol_regime_monthly.csv")[["month", "regime", "season"]]
    joined = deposition.merge(regimes, on="month", how="left")
    joined.to_csv(TABLE_DIR / "impacts" / "merra2_deposition_regime_monthly.csv", index=False)
    summary = summarize(joined)
    summary.to_csv(TABLE_DIR / "impacts" / "merra2_deposition_regime_summary.csv", index=False)
    save_figure(summary)
    self_check(joined, summary)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

