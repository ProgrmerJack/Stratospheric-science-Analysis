from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
TABLE_DIR = BASE_DIR / "outputs" / "tables"
OUT_DIR = TABLE_DIR / "trajectories"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def pct_rank(frame: pd.DataFrame, column: str, invert: bool = False) -> pd.Series:
    values = pd.to_numeric(frame.get(column), errors="coerce")
    ranks = values.rank(pct=True)
    return 1 - ranks if invert else ranks


def mean_score(parts: list[pd.Series]) -> pd.Series:
    return pd.concat(parts, axis=1).mean(axis=1, skipna=True)


def load_monthly() -> pd.DataFrame:
    monthly = pd.read_csv(TABLE_DIR / "regimes" / "aerosol_regime_monthly.csv")
    dep = pd.read_csv(TABLE_DIR / "impacts" / "merra2_deposition_regime_monthly.csv")
    pm = pd.read_csv(TABLE_DIR / "impacts" / "openaq_pm25_regime_monthly.csv")
    pm_month = (
        pm.groupby("month", as_index=False)
        .agg(mean_pm25_anom_ugm3=("pm25_anom_ugm3", "mean"), pm_city_count=("city", "nunique"))
    )
    keep_dep = [
        "month",
        "pamir_dust_dep_mg_m2_month",
        "tien_shan_dust_dep_mg_m2_month",
        "central_asia_dust_dep_mg_m2_month",
    ]
    out = monthly.merge(dep[keep_dep], on="month", how="left").merge(pm_month, on="month", how="left")
    out["mountain_dust_dep_mg_m2_month"] = out[["pamir_dust_dep_mg_m2_month", "tien_shan_dust_dep_mg_m2_month"]].mean(axis=1)
    return out


def candidate_table(monthly: pd.DataFrame, category: str, mask: pd.Series, score: pd.Series, top_n: int) -> pd.DataFrame:
    cols = [
        "month",
        "season",
        "regime",
        "theta_gradient_med",
        "era5_dushanbe_blh_m",
        "Coarse_Mode_AOD_500nm[tau_c]",
        "Fine_Mode_AOD_500nm[tau_f]",
        "FineModeFraction_500nm[eta]",
        "regional_DUEXTTAU",
        "regional_dust_aod",
        "regional_polluted_dust_aod",
        "mountain_dust_dep_mg_m2_month",
        "mean_pm25_anom_ugm3",
        "pm_city_count",
    ]
    out = monthly.loc[mask, cols].copy()
    out["target_category"] = category
    out["priority_score"] = score[mask]
    return out.sort_values("priority_score", ascending=False).head(top_n)


def main() -> None:
    monthly = load_monthly()
    top_n = 50
    dust_score = mean_score(
        [
            pct_rank(monthly, "regional_DUEXTTAU"),
            pct_rank(monthly, "regional_dust_aod"),
            pct_rank(monthly, "regional_polluted_dust_aod"),
            pct_rank(monthly, "Coarse_Mode_AOD_500nm[tau_c]"),
            pct_rank(monthly, "mountain_dust_dep_mg_m2_month"),
        ]
    )
    mixed_score = mean_score(
        [
            dust_score,
            pct_rank(monthly, "Fine_Mode_AOD_500nm[tau_f]"),
            pct_rank(monthly, "FineModeFraction_500nm[eta]"),
            pct_rank(monthly, "theta_gradient_med"),
        ]
    )
    fine_score = mean_score(
        [
            pct_rank(monthly, "Fine_Mode_AOD_500nm[tau_f]"),
            pct_rank(monthly, "FineModeFraction_500nm[eta]"),
            pct_rank(monthly, "theta_gradient_med"),
            pct_rank(monthly, "era5_dushanbe_blh_m", invert=True),
            pct_rank(monthly, "mean_pm25_anom_ugm3"),
        ]
    )
    targets = pd.concat(
        [
            candidate_table(
                monthly,
                "coarse_dust_transport",
                monthly["regime"].isin(["Coarse dust transport", "Mixed stagnation-dust"]),
                dust_score,
                top_n,
            ),
            candidate_table(
                monthly,
                "mixed_stagnation_dust",
                monthly["regime"].eq("Mixed stagnation-dust"),
                mixed_score,
                top_n,
            ),
            candidate_table(
                monthly,
                "fine_mode_stagnation",
                monthly["regime"].eq("Fine-mode stagnation"),
                fine_score,
                top_n,
            ),
        ],
        ignore_index=True,
    )
    targets["rank_within_category"] = targets.groupby("target_category")["priority_score"].rank("first", ascending=False).astype(int)
    targets = targets.sort_values(["target_category", "rank_within_category"])
    targets.to_csv(OUT_DIR / "source_attribution_target_months.csv", index=False)

    summary = (
        targets.groupby("target_category", as_index=False)
        .agg(months=("month", "count"), top_month=("month", "first"), top_score=("priority_score", "first"))
    )
    summary.to_csv(OUT_DIR / "source_attribution_target_summary.csv", index=False)
    assert targets["target_category"].nunique() == 3
    assert len(targets) >= 50
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
