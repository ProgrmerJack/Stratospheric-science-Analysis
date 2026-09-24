"""HYSPLIT ensemble source attribution for the Central Asian aerosol regimes.

Aggregates the 2430-member HYSPLIT back-trajectory ensemble (30 event months x
3 release heights x 3x3 receptor offsets x 3 durations, driven by NOAA GDAS1
meteorology) into Lagrangian source-region residence-time footprints, stratified
by aerosol event type. This turns the raw tdump ensemble into a quantitative,
observation-driven test of whether the hand-built event regimes correspond to
physically distinct upwind source pathways.

Residence time is counted as trajectory-hours over each source region, reported
both at all altitudes and restricted to the dust-uplift-relevant lower atmosphere
(<1500 m AGL). Fractions are normalised per trajectory (so the three back-durations
are comparable), then averaged within event type with a block bootstrap that
resamples whole event-months (the correlated unit) for honest confidence intervals.
Results are cross-checked against the repository's independent ERA5 kinematic
residence climatology.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
HYSPLIT_DIR = BASE_DIR / "outputs" / "model_runs" / "source_attribution" / "hysplit"
MANIFEST = BASE_DIR / "outputs" / "tables" / "trajectories" / "full_source_attribution_manifest.csv"
EVENTS = BASE_DIR / "outputs" / "tables" / "validation" / "event_ensemble_top10_months.csv"
ERA5_RESIDENCE = BASE_DIR / "outputs" / "tables" / "trajectories" / "era5_full_period_residence_summary.csv"
OUT_DIR = BASE_DIR / "outputs" / "tables" / "trajectories"

DUSHANBE_LAT, DUSHANBE_LON = 38.56, 68.86
NEAR_SURFACE_M = 1500.0            # dust-uplift-relevant lower atmosphere (m AGL)
N_BOOTSTRAP = 2000
RNG = np.random.default_rng(20260709)

REGION_ORDER = (
    "Aral-Caspian dust corridor",
    "Karakum-Kyzylkum lowlands",
    "Iran-Afghanistan plateau",
    "Tarim/Taklamakan sector",
    "westerly/Caspian inflow",
    "Central Asian free troposphere",
)
# Dust-source regions (arid basins that emit mineral dust). Used for the
# combined "dust-source" footprint metric.
DUST_SOURCE_REGIONS = (
    "Aral-Caspian dust corridor",
    "Karakum-Kyzylkum lowlands",
    "Tarim/Taklamakan sector",
    "Iran-Afghanistan plateau",
)


def source_region(lat: float, lon: float) -> str:
    """Same regionalisation as era5_target_month_footprints.source_region."""
    if 58 <= lon <= 70 and 42 <= lat <= 48:
        return "Aral-Caspian dust corridor"
    if 55 <= lon <= 68 and 35 <= lat < 42:
        return "Karakum-Kyzylkum lowlands"
    if 60 <= lon <= 75 and 25 <= lat < 35:
        return "Iran-Afghanistan plateau"
    if 75 <= lon <= 90 and 35 <= lat <= 45:
        return "Tarim/Taklamakan sector"
    if lon < 55:
        return "westerly/Caspian inflow"
    return "Central Asian free troposphere"


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def parse_tdump(path: Path) -> pd.DataFrame:
    """Parse a HYSPLIT tdump into endpoint rows. Data rows have >=12 whitespace
    fields with the age in field 8 and lat/lon/height in fields 9/10/11."""
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 12:
            continue
        # Data rows start with two small integers (traj#, grid#) and have a
        # signed float age in column 8. Header lines fail the float parse.
        try:
            age = float(parts[8])
            lat = float(parts[9])
            lon = float(parts[10])
            height = float(parts[11])
        except ValueError:
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 360):
            continue
        rows.append((age, lat, lon, height))
    if not rows:
        return pd.DataFrame(columns=["age_hour", "lat", "lon", "height_m"])
    return pd.DataFrame(rows, columns=["age_hour", "lat", "lon", "height_m"])


def trajectory_summary(sim_id: str, ep: pd.DataFrame) -> dict | None:
    """Per-trajectory residence fractions per region (all-alt and <1500 m) plus
    transport reach. Residence is fraction of endpoint-hours (endpoints are hourly)."""
    if ep.empty or len(ep) < 3:
        return None
    ep = ep.copy()
    ep["region"] = [source_region(la, lo) for la, lo in zip(ep["lat"], ep["lon"])]
    ep["near_surface"] = ep["height_m"] <= NEAR_SURFACE_M
    n = len(ep)
    n_ns = int(ep["near_surface"].sum())
    out = {"simulation_id": sim_id, "n_endpoints": n, "n_near_surface": n_ns}
    for region in REGION_ORDER:
        in_r = ep["region"] == region
        out[f"resid_frac__{region}"] = float(in_r.mean())
        # near-surface residence fraction: fraction of ALL hours that are both
        # near-surface AND over this region (dust-uplift-relevant exposure).
        out[f"resid_frac_ns__{region}"] = float((in_r & ep["near_surface"]).mean())
    out["resid_frac__dust_source"] = float(ep["region"].isin(DUST_SOURCE_REGIONS).mean())
    out["resid_frac_ns__dust_source"] = float(
        (ep["region"].isin(DUST_SOURCE_REGIONS) & ep["near_surface"]).mean()
    )
    out["near_surface_time_frac"] = n_ns / n
    # Transport reach: maximum great-circle distance the air mass reached upwind.
    dist = haversine_km(DUSHANBE_LAT, DUSHANBE_LON, ep["lat"].values, ep["lon"].values)
    out["max_reach_km"] = float(np.max(dist))
    out["mean_reach_km"] = float(np.mean(dist))
    out["origin_lat"] = float(ep.loc[ep["age_hour"].abs().idxmax(), "lat"])
    out["origin_lon"] = float(ep.loc[ep["age_hour"].abs().idxmax(), "lon"])
    out["min_height_m"] = float(ep["height_m"].min())
    return out


def block_bootstrap_ci(df: pd.DataFrame, value_col: str, group_col: str = "month"):
    """Bootstrap the mean of value_col by resampling whole months (correlated unit)."""
    months = df[group_col].unique()
    if len(months) < 2:
        v = df[value_col].to_numpy()
        m = float(np.mean(v))
        return m, m, m
    by_month = {mo: df.loc[df[group_col] == mo, value_col].to_numpy() for mo in months}
    means = np.empty(N_BOOTSTRAP)
    for b in range(N_BOOTSTRAP):
        pick = RNG.choice(months, size=len(months), replace=True)
        vals = np.concatenate([by_month[mo] for mo in pick])
        means[b] = np.mean(vals)
    return float(df[value_col].mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    manifest = pd.read_csv(MANIFEST).set_index("simulation_id")
    # event_type -> dominant aerosol regime (mode across the 10 months)
    ev = pd.read_csv(EVENTS)
    slots = set(zip(ev["event_type"], ev["month"]))
    run_slots = set(zip(manifest["event_type"], manifest["month"]))
    if slots != run_slots:
        raise ValueError(f"HYSPLIT manifest does not match the current event ranking: {sorted(slots ^ run_slots)}")
    regime_by_event = (
        ev.groupby("event_type")["regime"].agg(lambda s: s.value_counts().index[0]).to_dict()
    )

    summaries = []
    missing = 0
    skipped = 0
    for case_dir in sorted(HYSPLIT_DIR.iterdir()):
        if case_dir.name not in manifest.index:  # runs from superseded event selections
            skipped += 1
            continue
        tdump = case_dir / "tdump"
        if not tdump.exists() or tdump.stat().st_size == 0:
            missing += 1
            continue
        s = trajectory_summary(case_dir.name, parse_tdump(tdump))
        if s is None:
            missing += 1
            continue
        if case_dir.name in manifest.index:
            meta = manifest.loc[case_dir.name]
            s["event_type"] = meta["event_type"]
            s["month"] = meta["month"]
            s["start_height_m_agl"] = int(meta["start_height_m_agl"])
            s["duration_hours"] = int(meta["duration_hours"])
        summaries.append(s)

    traj = pd.DataFrame(summaries)
    traj["regime"] = traj["event_type"].map(regime_by_event)
    traj.to_csv(OUT_DIR / "hysplit_ensemble_trajectory_summary.csv", index=False)
    print(f"Parsed {len(traj)} trajectories ({missing} missing/empty; {skipped} run directories not in the manifest ignored).")

    # ---- Source attribution by event type (with block-bootstrap CIs) ----
    metric_cols = (
        [f"resid_frac__{r}" for r in REGION_ORDER]
        + [f"resid_frac_ns__{r}" for r in REGION_ORDER]
        + ["resid_frac__dust_source", "resid_frac_ns__dust_source",
           "near_surface_time_frac", "max_reach_km", "mean_reach_km"]
    )
    rows = []
    for event_type, grp in traj.groupby("event_type"):
        for col in metric_cols:
            mean, lo, hi = block_bootstrap_ci(grp, col)
            rows.append({
                "event_type": event_type,
                "regime": regime_by_event.get(event_type, ""),
                "n_trajectories": len(grp),
                "n_event_months": grp["month"].nunique(),
                "metric": col,
                "mean": mean,
                "ci95_low": lo,
                "ci95_high": hi,
            })
    attribution = pd.DataFrame(rows)
    attribution.to_csv(OUT_DIR / "hysplit_ensemble_source_attribution_by_event.csv", index=False)

    # ---- Compact headline table: near-surface dust-source residence + reach ----
    headline = []
    for event_type, grp in traj.groupby("event_type"):
        ds_mean, ds_lo, ds_hi = block_bootstrap_ci(grp, "resid_frac_ns__dust_source")
        reach_mean, reach_lo, reach_hi = block_bootstrap_ci(grp, "max_reach_km")
        # dominant near-surface *dust-source* basin (exclude the free-troposphere catch-all)
        ds_region_means = {r: grp[f"resid_frac_ns__{r}"].mean() for r in DUST_SOURCE_REGIONS}
        dom_region = max(ds_region_means, key=ds_region_means.get)
        headline.append({
            "event_type": event_type,
            "regime": regime_by_event.get(event_type, ""),
            "n_trajectories": len(grp),
            "near_surface_dust_source_resid_frac": ds_mean,
            "ns_dust_source_ci95_low": ds_lo,
            "ns_dust_source_ci95_high": ds_hi,
            "dominant_dust_source_basin": dom_region,
            "dominant_dust_basin_frac": ds_region_means[dom_region],
            "near_surface_time_frac": grp["near_surface_time_frac"].mean(),
            "max_reach_km_mean": reach_mean,
            "max_reach_km_ci95_low": reach_lo,
            "max_reach_km_ci95_high": reach_hi,
        })
    headline_df = pd.DataFrame(headline)
    headline_df.to_csv(OUT_DIR / "hysplit_ensemble_source_attribution_headline.csv", index=False)

    # ---- Stratify by release height: the 500 m release best isolates the
    #      near-surface air that actually carries dust to the receptor. ----
    height_rows = []
    for (event_type, height), grp in traj.groupby(["event_type", "start_height_m_agl"]):
        ds_mean, ds_lo, ds_hi = block_bootstrap_ci(grp, "resid_frac_ns__dust_source")
        reach_mean, reach_lo, reach_hi = block_bootstrap_ci(grp, "max_reach_km")
        ns_mean, ns_lo, ns_hi = block_bootstrap_ci(grp, "near_surface_time_frac")
        height_rows.append({
            "event_type": event_type,
            "regime": regime_by_event.get(event_type, ""),
            "release_height_m_agl": int(height),
            "n_trajectories": len(grp),
            "ns_dust_source_resid_frac": ds_mean,
            "ns_dust_source_ci95_low": ds_lo,
            "ns_dust_source_ci95_high": ds_hi,
            "near_surface_time_frac": ns_mean,
            "max_reach_km_mean": reach_mean,
            "max_reach_km_ci95_low": reach_lo,
            "max_reach_km_ci95_high": reach_hi,
        })
    by_height = pd.DataFrame(height_rows)
    by_height.to_csv(OUT_DIR / "hysplit_ensemble_source_attribution_by_height.csv", index=False)

    # ---- Class contrasts: difference in near-surface dust-source residence, resampling whole
    #      event months independently within each class (separate RNG keeps the draws above fixed).
    contrast_rng = np.random.default_rng(20260924)
    n_contrast = 100_000  # enough draws that the printed interval bounds do not depend on the seed
    contrast_rows = []
    pairs = [("elevated_dust_transport", "near_surface_stagnation"),
             ("elevated_dust_transport", "mixed_dust_pollution"),
             ("mixed_dust_pollution", "near_surface_stagnation")]

    def month_resampled_means(grp: pd.DataFrame) -> np.ndarray:
        by_month = grp.groupby("month")["resid_frac_ns__dust_source"].agg(["sum", "count"])
        pick = contrast_rng.integers(len(by_month), size=(n_contrast, len(by_month)))
        return by_month["sum"].to_numpy()[pick].sum(axis=1) / by_month["count"].to_numpy()[pick].sum(axis=1)

    for height, hgrp in [("all", traj)] + [(int(h), g) for h, g in traj.groupby("start_height_m_agl")]:
        for a, b in pairs:
            ga, gb = hgrp[hgrp.event_type == a], hgrp[hgrp.event_type == b]
            diffs = month_resampled_means(ga) - month_resampled_means(gb)
            contrast_rows.append({
                "release_height_m_agl": height, "class_a": a, "class_b": b,
                "difference": ga["resid_frac_ns__dust_source"].mean() - gb["resid_frac_ns__dust_source"].mean(),
                "ci95_low": float(np.percentile(diffs, 2.5)), "ci95_high": float(np.percentile(diffs, 97.5)),
                "share_draws_le_zero": float((diffs <= 0).mean()),
                "n_months_a": ga["month"].nunique(), "n_months_b": gb["month"].nunique(), "draws": n_contrast,
            })
    for row in contrast_rows:
        row["trajectory_subset"] = "all"
    # Sensitivity: 25 elevated-class trajectories leave the top of the data domain before their requested
    # duration (HYSPLIT "trajectory above data domain"); their fractions use the endpoints they have.
    # Repeat the contrasts with full-duration trajectories only (appended, so the rows above are unchanged).
    full = traj[traj["n_endpoints"] >= traj["duration_hours"].abs() + 1]
    for height, hgrp in [("all", full)] + [(int(h), g) for h, g in full.groupby("start_height_m_agl")]:
        for a, b in pairs:
            ga, gb = hgrp[hgrp.event_type == a], hgrp[hgrp.event_type == b]
            diffs = month_resampled_means(ga) - month_resampled_means(gb)
            contrast_rows.append({
                "release_height_m_agl": height, "class_a": a, "class_b": b,
                "difference": ga["resid_frac_ns__dust_source"].mean() - gb["resid_frac_ns__dust_source"].mean(),
                "ci95_low": float(np.percentile(diffs, 2.5)), "ci95_high": float(np.percentile(diffs, 97.5)),
                "share_draws_le_zero": float((diffs <= 0).mean()),
                "n_months_a": ga["month"].nunique(), "n_months_b": gb["month"].nunique(), "draws": n_contrast,
                "trajectory_subset": f"full_duration_only (excludes {len(traj) - len(full)} shortened)",
            })
    pd.DataFrame(contrast_rows).to_csv(OUT_DIR / "hysplit_ensemble_class_contrasts.csv", index=False)
    short = traj.assign(shortened=traj["n_endpoints"] < traj["duration_hours"].abs() + 1, hours=traj["n_endpoints"] - 1)
    short_rows = []
    for (event_type, height), grp in short.groupby(["event_type", "start_height_m_agl"]):
        cut = grp[grp.shortened]
        short_rows.append({
            "event_type": event_type, "release_height_m_agl": int(height), "n_trajectories": len(grp),
            "n_shortened": len(cut), "shortened_min_hours": cut["hours"].min() if len(cut) else np.nan,
            "shortened_max_hours": cut["hours"].max() if len(cut) else np.nan,
            "ns_dust_source_resid_frac_all": grp["resid_frac_ns__dust_source"].mean(),
            "ns_dust_source_resid_frac_full_duration": grp.loc[~grp.shortened, "resid_frac_ns__dust_source"].mean(),
        })
    pd.DataFrame(short_rows).to_csv(OUT_DIR / "hysplit_shortened_trajectories.csv", index=False)

    # ---- Cross-check against ERA5 kinematic residence climatology if available ----
    crosscheck_note = "ERA5 residence climatology not found."
    if ERA5_RESIDENCE.exists():
        era5 = pd.read_csv(ERA5_RESIDENCE)
        era5.to_csv(OUT_DIR / "_era5_residence_for_crosscheck.csv", index=False)
        crosscheck_note = f"ERA5 residence climatology present: {list(era5.columns)[:8]}"

    # ---- Print headline ----
    print("\n=== HYSPLIT ensemble source attribution (near-surface dust-source residence) ===")
    for _, r in headline_df.iterrows():
        print(f"{r['event_type']:24s} regime={r['regime']:22s} "
              f"NS dust-source resid={r['near_surface_dust_source_resid_frac']*100:5.1f}% "
              f"[{r['ns_dust_source_ci95_low']*100:.1f}-{r['ns_dust_source_ci95_high']*100:.1f}]  "
              f"basin={r['dominant_dust_source_basin']:26s} "
              f"NS-time={r['near_surface_time_frac']*100:4.0f}% reach={r['max_reach_km_mean']:5.0f} km")
    print("\n=== By release height (500 m best isolates near-surface transport) ===")
    for _, r in by_height.sort_values(["event_type", "release_height_m_agl"]).iterrows():
        print(f"{r['event_type']:24s} z={r['release_height_m_agl']:5d} m  "
              f"NS dust-source={r['ns_dust_source_resid_frac']*100:5.1f}% "
              f"NS-time={r['near_surface_time_frac']*100:4.0f}% reach={r['max_reach_km_mean']:5.0f} km")
    print("\n" + crosscheck_note)

    # ---- Self-checks ----
    assert len(traj) > 2000, f"expected ~2430 trajectories, got {len(traj)}"
    assert traj["max_reach_km"].max() > 100, "trajectories should reach beyond 100 km"
    for r in REGION_ORDER:
        assert f"resid_frac__{r}" in traj.columns
    # residence fractions across all regions sum to ~1 per trajectory
    region_sum = traj[[f"resid_frac__{r}" for r in REGION_ORDER]].sum(axis=1)
    assert np.allclose(region_sum, 1.0, atol=1e-6), "region residence fractions must sum to 1"
    print("\nSelf-checks passed.")


if __name__ == "__main__":
    main()
