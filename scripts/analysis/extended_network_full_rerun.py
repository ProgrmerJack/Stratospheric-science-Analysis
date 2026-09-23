"""Full-pipeline sensitivity: rebuild the stability index from every valid in-domain station.

The primary index uses nine pre-selected IGRA candidates (six contribute). This script copies
scripts/ and outputs/ to a temporary directory, links Data/ read-only, sets
IGRA_INDEX_NETWORK=extended (every in-domain station in the current NOAA list reporting after
2010; 14 give valid 700/925 hPa months) and reruns every stability-dependent analysis in pipeline
order. It then compares the central quantities with the committed primary-index outputs and writes
outputs/tables/validation/extended_network_full_rerun.csv. The committed outputs are not modified.
HYSPLIT and GEOS-Chem runs are not repeated; the table reports whether their event months change.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproducibility import write_run_record  # noqa: E402

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / "outputs" / "tables" / "validation" / "extended_network_full_rerun.csv"
CHAIN = [
    "analysis/process_near_space.py",
    "analysis/atmospheric_analysis.py",
    "analysis/validation_analysis.py",
    "analysis/aerosol_regime_analysis.py",
    "analysis/regime_change_analysis.py",
    "analysis/vertical_regime_diagnostics.py",
    "analysis/latent_regime_model.py",
    "analysis/pm_prediction_validation.py",
    "analysis/event_ensemble_diagnostics.py",
    "analysis/event_withheld_outcome_significance.py",
    "analysis/event_no_caliop_sensitivity.py",
    "analysis/radiosonde_trend_homogeneity.py",
]


def run_chain(root: Path) -> None:
    env = dict(os.environ, IGRA_INDEX_NETWORK="extended")
    for script in CHAIN:
        subprocess.run([sys.executable, str(root / "scripts" / script)], cwd=root, env=env, check=True,
                       stdout=subprocess.DEVNULL)


def table(root: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(root / "outputs" / "tables" / name)


def quantities(root: Path) -> dict[str, float]:
    q: dict[str, float] = {}
    corr = table(root, "validation/stability_layer_sensitivity.csv").set_index(["mode", "predictor"])
    q["raw r, stability vs fine-mode fraction"] = corr.loc[("raw", "theta_gradient_med"), "r"]
    anom = corr.loc[("deseasonalized", "theta_gradient_med_anom")]
    q["deseasonalized r"] = anom["r"]
    q["deseasonalized r, year-block CI low"] = anom["ci95_low_yearblock"]
    q["deseasonalized r, year-block CI high"] = anom["ci95_high_yearblock"]
    q["deseasonalized r, AR(1)-adjusted P"] = anom["p_ar1"]
    season = table(root, "validation/within_season_correlations.csv")
    season = season[season.metric.eq("fine_fraction")].set_index(["season", "mode"])
    q["SON raw r"] = season.loc[("SON", "raw"), "r"]
    q["SON calendar-month-anomaly r"] = season.loc[("SON", "calendar_month_anomaly"), "r"]
    regimes = table(root, "regimes/aerosol_regime_monthly.csv")
    for name in ["Coarse dust transport", "Transition", "Mixed stagnation-dust", "Fine-mode stagnation"]:
        q[f"months classified {name}"] = float((regimes.regime == name).sum())
    vert = table(root, "validation/caliop_vertical_regime_summary.csv")
    vert = vert[vert.aerosol_type.eq("dust_plus_polluted_dust") & vert.metric.eq("center_altitude_km")].set_index("regime")
    q["CALIOP centroid, coarse dust transport (km)"] = vert.loc["Coarse dust transport", "mean"]
    q["CALIOP centroid, fine-mode stagnation (km)"] = vert.loc["Fine-mode stagnation", "mean"]
    info = table(root, "validation/vertical_season_regime_information.csv")
    month = info[info.classifier.eq("regime") & info.seasonal_terms.eq("C(calendar_month)")]
    q["max adjusted-R2 gain from regime beyond calendar month"] = (month.adj_r2_season_plus_regime - month.adj_r2_season_only).max()
    q["min within-month permutation P of regime terms"] = month.within_group_permutation_p.min()
    q["max LOYO RMSE reduction from regime (%)"] = month.loyo_rmse_reduction_percent.max()
    events = table(root, "validation/event_withheld_outcome_significance.csv")
    cent = events[events.outcome.eq("center_altitude_km")]
    across = cent[cent.null.str.startswith("shuffle across")].iloc[0]
    within = cent[cent.null.str.startswith("shuffle within")].iloc[0]
    q["event contrast, elevated minus stagnation (km)"] = across.difference
    q["event contrast, calendar-month anomalies (km)"] = within.difference
    q["event contrast, within-month permutation P"] = within.permutation_p
    pm = table(root, "validation/pm_prediction_rmse_decomposition.csv").set_index(["cv", "contrast"])
    q["PM city-held-out: meteorology added (%)"] = pm.loc[("city_held_out", "meteorology_added"), "reduction_percent_aerosol_baseline"]
    q["PM city-held-out: vertical/regime added (%)"] = pm.loc[("city_held_out", "vertical_regime_added"), "reduction_percent_aerosol_baseline"]
    gmm = table(root, "validation/latent_regime_levels_comparison.csv").set_index("input")
    q["levels GMM Cramer's V with calendar month"] = gmm.loc["levels", "cramers_v_vs_calendar_month"]
    q["anomaly GMM bootstrap ARI median"] = gmm.loc["calendar_month_anomalies", "bootstrap_ari_median"]
    trend = table(root, "validation/radiosonde_trend_homogeneity.csv").set_index("model")
    q["panel stations"] = trend.loc["station_fixed_effects_panel", "n_stations"]
    q["panel trend (K/decade)"] = trend.loc["station_fixed_effects_panel", "slope_K_per_decade"]
    q["panel trend, wild-cluster P"] = trend.loc["station_fixed_effects_panel", "p_wildcluster_station"]
    q["break-adjusted panel trend (K/decade)"] = trend.loc["igra_era5_break_adjusted_panel", "slope_K_per_decade"]
    q["break-adjusted panel trend, wild-cluster P"] = trend.loc["igra_era5_break_adjusted_panel", "p_wildcluster_station"]
    q["ERA5 at the same station-months (K/decade)"] = trend.loc["era5_collocated_station_panel", "slope_K_per_decade"]
    return q


def event_months(root: Path) -> pd.DataFrame:
    return table(root, "validation/event_ensemble_top10_months.csv")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="extended_network_") as tmp:
        root = Path(tmp)
        shutil.copytree(BASE / "scripts", root / "scripts")
        shutil.copytree(BASE / "outputs", root / "outputs")
        (root / "Data").symlink_to(BASE / "Data", target_is_directory=True)
        run_chain(root)
        primary, extended = quantities(BASE), quantities(root)
        rows = [{"quantity": k, "primary_index": primary[k], "extended_index": extended[k]} for k in primary]
        reg_p = table(BASE, "regimes/aerosol_regime_monthly.csv").set_index("month").regime
        reg_x = table(root, "regimes/aerosol_regime_monthly.csv").set_index("month").regime
        moved = reg_p.index[reg_p != reg_x.reindex(reg_p.index)]
        rows.append({"quantity": "months reclassified", "primary_index": 0.0, "extended_index": float(len(moved)),
                     "detail": "; ".join(f"{m}: {reg_p[m]} -> {reg_x.get(m)}" for m in moved)})
        ev_p, ev_x = event_months(BASE), event_months(root)
        key = "event_type"
        for event in sorted(ev_p[key].unique()):
            before, after = set(ev_p[ev_p[key] == event].month), set(ev_x[ev_x[key] == event].month)
            rows.append({"quantity": f"event months replaced ({event})", "primary_index": 0.0,
                         "extended_index": float(len(before ^ after) // 2),
                         "detail": f"removed {sorted(before - after)}; added {sorted(after - before)}" if before != after else ""})
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    write_run_record(OUT.with_suffix(".run.json"), [Path(__file__)], seed=None,
                     specification="Full stability-dependent pipeline rerun with IGRA_INDEX_NETWORK=extended in an isolated copy; comparison with committed primary-index outputs.")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
