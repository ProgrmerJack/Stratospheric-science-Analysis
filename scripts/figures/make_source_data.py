"""Source Data workbook: the values plotted in every main and supplementary figure panel.

Each sheet is read from the table, or the helper function, that the corresponding figure script
plots, so the workbook cannot drift from the figures. Nothing here recomputes a statistic.

Output: outputs/source_data/Source_Data.xlsx (one sheet per panel group, plus a README sheet).
Run from the repository root: python scripts/figures/make_source_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR / "scripts" / "analysis"))
sys.path.insert(0, str(BASE_DIR / "scripts" / "figures"))
TABLES = BASE_DIR / "outputs" / "tables"
OUT = BASE_DIR / "outputs" / "source_data" / "Source_Data.xlsx"


def fig1() -> pd.DataFrame:
    import make_location_map as m
    used = m.station_coordinates(list(m.IGRA_USED)).assign(
        kind="IGRA station used", name=lambda d: d["id"].map(m.IGRA_USED))
    excluded = m.station_coordinates(list(m.IGRA_EXCLUDED)).assign(
        kind="IGRA station excluded (no 925 hPa level)", name=lambda d: d["id"].map(m.IGRA_EXCLUDED))
    aeronet = pd.read_csv(m.AERONET)
    aeronet = aeronet[aeronet["site"].isin(["Dushanbe", "Issyk-Kul"])]
    aeronet = pd.DataFrame({"kind": "AERONET site", "name": aeronet["site"], "lon": aeronet["longitude"],
                            "lat": aeronet["latitude"]})
    cities = pd.read_csv(m.OPENAQ).groupby("city")[["latitude", "longitude"]].mean().reset_index()
    cities = pd.DataFrame({"kind": "OpenAQ city (mean sensor position)", "name": cities["city"],
                           "lon": cities["longitude"], "lat": cities["latitude"]})
    receptor = pd.DataFrame([{"kind": "Dushanbe receptor", "name": "Dushanbe", "lon": m.RECEPTOR[0], "lat": m.RECEPTOR[1]}])
    points = pd.concat([used, excluded, aeronet, cities, receptor], ignore_index=True)
    boxes = pd.DataFrame([{"kind": "Dust-source box", "name": name, "lon_min": lon0, "lon_max": lon1,
                           "lat_min": lat0, "lat_max": lat1} for lon0, lon1, lat0, lat1, name, *_ in m.SOURCE_BOXES])
    domain = pd.DataFrame([{"kind": "Study domain", "name": "Study domain", "lon_min": m.DOMAIN[0],
                            "lon_max": m.DOMAIN[1], "lat_min": m.DOMAIN[2], "lat_max": m.DOMAIN[3]}])
    return pd.concat([points, boxes, domain], ignore_index=True)[
        ["kind", "name", "id", "lon", "lat", "lon_min", "lon_max", "lat_min", "lat_max"]]


def fig2() -> pd.DataFrame:
    monthly = pd.read_csv(TABLES / "validation" / "reanalysis_validation_monthly.csv")
    return monthly[["month", "theta_gradient_med", "era5_theta_gradient_700_925_K"]].rename(columns={
        "theta_gradient_med": "IGRA regional theta700-theta925 (K)",
        "era5_theta_gradient_700_925_K": "ERA5 regional theta700-theta925 (K)"})


def fig3() -> tuple[pd.DataFrame, pd.DataFrame]:
    import aerosol_regime_analysis as a
    regimes = pd.read_csv(TABLES / "regimes" / "aerosol_regime_monthly.csv")
    panel_a = regimes[["month", "year", "calendar_month", "regime"]]
    return panel_a, a.seasonal_structure(regimes)


VERTICAL_COLUMNS = {
    "dust_plus_polluted_dust_normalized_fraction_0_2km": "a: CALIOP occurrence fraction 0-2 km AMSL",
    "dust_plus_polluted_dust_normalized_fraction_2_5km": "a: CALIOP occurrence fraction 2-5 km AMSL",
    "dust_plus_polluted_dust_normalized_fraction_5_10km": "a: CALIOP occurrence fraction 5-10 km AMSL",
    "dust_plus_polluted_dust_normalized_fraction_10_15km": "a: CALIOP occurrence fraction 10-12 km AMSL",
    "merra2_3d_dust_fraction_0_15norm_0_2km": "b: MERRA-2 mass fraction 0-2 km AMSL",
    "merra2_3d_dust_fraction_0_15norm_2_5km": "b: MERRA-2 mass fraction 2-5 km AMSL",
    "merra2_3d_dust_fraction_0_15norm_5_10km": "b: MERRA-2 mass fraction 5-10 km AMSL",
    "merra2_3d_dust_fraction_0_15norm_10_15km": "b: MERRA-2 mass fraction 10-12 km AMSL",
    "dust_plus_polluted_dust_center_altitude_km": "c: CALIOP occurrence-index centroid (km AMSL)",
    "merra2_3d_dust_center_altitude_amsl_km": "c: MERRA-2 mass centroid (km AMSL)",
    "merra2_3d_dust_center_altitude_agl_km": "c: MERRA-2 mass centroid (km AGL)",
    "dust_plus_polluted_dust_near_surface_fraction_0_2km": "d: CALIOP occurrence fraction, 0-2 km AMSL bin",
    "merra2_3d_dust_fraction_0_15norm_0_2km_d": "d: MERRA-2 mass fraction, 0-2 km AMSL bin",
    "merra2_3d_dust_fraction_agl_0_2km": "d: MERRA-2 mass fraction, 0-2 km AGL (near-surface)",
}


def fig4() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import vertical_regime_diagnostics as v
    monthly = pd.read_csv(v.MONTHLY_OUT)
    sample = monthly[monthly["dust_plus_polluted_dust_center_altitude_km"].notna()].copy()
    sample["merra2_3d_dust_fraction_0_15norm_0_2km_d"] = sample["merra2_3d_dust_fraction_0_15norm_0_2km"]
    panels_a_d = sample[["month", "regime", *VERTICAL_COLUMNS]].rename(columns=VERTICAL_COLUMNS)
    tests = pd.read_csv(v.TESTS_OUT)
    panel_e = tests[tests["met_scope"].eq("dushanbe")][["metric", "model", "n", "adj_r2"]]
    information = pd.read_csv(v.SEASON_REGIME_OUT)
    panel_f = information[information["classifier"].eq("regime") & information["seasonal_terms"].eq("C(calendar_month)")][
        ["outcome", "outcome_label", "n", "adj_r2_season_only", "adj_r2_season_plus_regime", "hac12_wald_p"]]
    intervals = v.plot_from_saved_tables(save=False)  # the means and intervals drawn in panels c and d
    return panels_a_d, intervals, panel_e, panel_f


def fig5() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import make_hysplit_source_figure as h
    grids = h.collect_near_surface_density()
    lon_c = 0.5 * (h.LON_EDGES[:-1] + h.LON_EDGES[1:])
    lat_c = 0.5 * (h.LAT_EDGES[:-1] + h.LAT_EDGES[1:])
    rows = []
    for event_type, grid in grids.items():
        iy, ix = np.nonzero(grid)
        rows.append(pd.DataFrame({"event_class": event_type, "lon_centre": lon_c[ix], "lat_centre": lat_c[iy],
                                  "near_surface_residence_density": grid[iy, ix]}))
    panels_a_c = pd.concat(rows, ignore_index=True)
    trajectories = TABLES / "trajectories"
    by_height = pd.read_csv(trajectories / "hysplit_ensemble_source_attribution_by_height.csv")[
        ["event_type", "release_height_m_agl", "n_trajectories", "ns_dust_source_resid_frac",
         "ns_dust_source_ci95_low", "ns_dust_source_ci95_high"]]
    traj = pd.read_csv(trajectories / "hysplit_ensemble_trajectory_summary.csv")
    month_means = (traj.groupby(["event_type", "start_height_m_agl", "month"])["resid_frac_ns__dust_source"]
                   .agg(["mean", "count"]).reset_index()
                   .rename(columns={"start_height_m_agl": "release_height_m_agl",
                                    "mean": "ns_dust_source_resid_frac", "count": "n_trajectories"}))
    return panels_a_c, by_height, month_means


def fig6() -> tuple[pd.DataFrame, pd.DataFrame]:
    import make_geoschem_tagged_source_figure as g
    lon, lat, total = g.tagged_surface_total()
    lon2, lat2 = np.meshgrid(lon, lat)
    panel_a = pd.DataFrame({"lon_centre": lon2.ravel(), "lat_centre": lat2.ravel(),
                            "near_surface_tagged_tracer_mol_per_mol": total.ravel()})
    panel_b = pd.read_csv(TABLES / "impacts" / "geoschem_hysplit_source_attribution_comparison.csv")[
        ["region", "geoschem_connectivity_pct", "hysplit_connectivity_pct", "native_emission_attribution_pct"]]
    return panel_a, panel_b


def supplementary() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    annual = pd.read_csv(TABLES / "validation" / "regime_change_annual_summary.csv")
    trends = pd.read_csv(TABLES / "validation" / "regime_change_trends.csv")
    trend = trends[trends["metric"].eq("IGRA 700-925 hPa stability")][["metric", "n", "slope_per_decade", "p_hac12"]]
    profile = pd.read_csv(TABLES / "impacts" / "geoschem_dust_vertical_profile.csv")
    comparison = pd.read_csv(TABLES / "impacts" / "geoschem_dust_comparison.csv")
    return annual, trend, profile, comparison


README = [
    ("Fig1", "Fig. 1 map: site and station coordinates (degrees), dust-source boxes and study domain."),
    ("Fig2", "Fig. 2: monthly regional stability, n = 184 months."),
    ("Fig3a", "Fig. 3a: regime of each of the 184 classified months."),
    ("Fig3b", "Fig. 3b: calendar-month medians, their 0-1 rescaling and the number of months per calendar month."),
    ("Fig4a-d", "Fig. 4a-d: per-month values for the 154 months with CALIOP profiles; panels a-b plot regime means, "
                "panels c-d plot every month plus regime means with bootstrap 95% intervals (2000 resamples)."),
    ("Fig4cd_intervals", "Fig. 4c,d outlined markers and error bars: regime means and bootstrap 95% intervals (2000 resamples of months) as drawn."),
    ("Fig4e", "Fig. 4e: adjusted R2 of HAC(12) anomaly regressions, Dushanbe-grid predictors."),
    ("Fig4f", "Fig. 4f: adjusted R2 of calendar-month and calendar-month-plus-regime models and HAC(12) P values."),
    ("Fig5a-c", "Fig. 5a-c: near-surface residence density per 1-degree cell (non-zero cells only)."),
    ("Fig5d_class", "Fig. 5d bars and error bars: class means and 95% intervals from 2000 event-month resamples."),
    ("Fig5d_months", "Fig. 5d points: means of the ten individual event months per class and release height."),
    ("Fig6a", "Fig. 6a: GEOS-Chem near-surface total of the four regional tagged tracers (1-5 July 2019)."),
    ("Fig6b", "Fig. 6b: regional contributions (%) from GEOS-Chem, HYSPLIT and native-emission weighting."),
    ("SFig1a", "Supplementary Fig. 1a: annual mean deseasonalized stability anomaly and the HAC trend annotation."),
    ("SFig1b", "Supplementary Fig. 1b: annual regime fractions (columns *_fraction)."),
    ("SFig2a", "Supplementary Fig. 2a: GEOS-Chem domain-mean dust profile."),
    ("SFig2b", "Supplementary Fig. 2b: centroid altitudes and 0-2 km fractions of GEOS-Chem, CALIOP and MERRA-2."),
]


def main() -> None:
    fig3a, fig3b = fig3()
    fig4ad, fig4cd, fig4e, fig4f = fig4()
    fig5ac, fig5d_class, fig5d_months = fig5()
    fig6a, fig6b = fig6()
    annual, trend, profile, comparison = supplementary()
    sheets = {
        "Fig1": fig1(), "Fig2": fig2(), "Fig3a": fig3a, "Fig3b": fig3b,
        "Fig4a-d": fig4ad, "Fig4cd_intervals": fig4cd, "Fig4e": fig4e, "Fig4f": fig4f,
        "Fig5a-c": fig5ac, "Fig5d_class": fig5d_class, "Fig5d_months": fig5d_months,
        "Fig6a": fig6a, "Fig6b": fig6b,
        "SFig1a": annual[["year", "theta_gradient_anom_mean_K"]].merge(trend, how="cross"),
        "SFig1b": annual[["year", *[c for c in annual.columns if c.endswith("_fraction")]]],
        "SFig2a": profile, "SFig2b": comparison,
    }
    assert [name for name, _ in README] == list(sheets), "README rows must match the sheets"
    # Self-checks against numbers stated in the figure legends.
    assert len(sheets["Fig2"]) == 184 and len(fig3a) == 184
    assert len(fig4ad) == 154
    assert len(fig4cd) == 24 and fig4cd.groupby("regime")["n"].first().to_dict() == {
        "Coarse dust transport": 73, "Transition": 33, "Mixed stagnation-dust": 31, "Fine-mode stagnation": 17}
    assert fig4ad["regime"].value_counts().to_dict() == {
        "Coarse dust transport": 73, "Transition": 33, "Mixed stagnation-dust": 31, "Fine-mode stagnation": 17}
    assert fig5d_months.groupby(["event_type", "release_height_m_agl"]).size().eq(10).all()
    assert fig5d_months["n_trajectories"].eq(27).all()
    check = fig5d_months.groupby(["event_type", "release_height_m_agl"])["ns_dust_source_resid_frac"].mean()
    ref = fig5d_class.set_index(["event_type", "release_height_m_agl"])["ns_dust_source_resid_frac"]
    assert np.allclose(check.reindex(ref.index), ref), "event-month means must average to the class means"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT) as writer:
        pd.DataFrame(README, columns=["sheet", "content"]).to_excel(writer, sheet_name="README", index=False)
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    print(f"wrote {OUT.relative_to(BASE_DIR)}: " + ", ".join(f"{k} {len(v)} rows" for k, v in sheets.items()))


if __name__ == "__main__":
    main()
