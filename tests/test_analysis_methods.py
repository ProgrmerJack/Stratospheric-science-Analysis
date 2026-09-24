"""Regression checks for calendar alignment, paired model comparisons and vertical integration."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
from validation_analysis import ar1, corr_stats, within_season_correlations
from pm_prediction_validation import paired_rmse_decomposition
from reproducibility import write_run_record


def test_ar1_does_not_bridge_missing_months():
    s = pd.Series([1., 4., 2., 8., 3., 7., 5., 10.],
                  index=pd.PeriodIndex(["2020-01", "2020-02", "2020-03", "2020-05", "2020-06", "2020-07", "2020-09", "2020-10"], freq="M"))
    # Five actual adjacent-month pairs; March->May and July->September excluded.
    expected = np.corrcoef([4, 2, 3, 7, 10], [1, 4, 8, 3, 5])[0, 1]
    assert ar1(s) == pytest.approx(expected)


def test_correlation_rejects_duplicate_months_and_handles_constant():
    d = pd.DataFrame({"month": ["2020-01"] * 4, "x": [1, 2, 3, 4], "y": [4, 3, 2, 1]})
    with pytest.raises(ValueError, match="one observation"):
        corr_stats(d, "x", "y")
    d["month"] = pd.period_range("2020-01", periods=4, freq="M").astype(str)
    d["x"] = 1
    assert corr_stats(d, "x", "y") is None


def test_son_anomalies_against_month_dummy_residuals():
    from scipy.stats import pearsonr
    root = Path(__file__).resolve().parents[1]
    d = pd.read_csv(root / "outputs/tables/validation/reanalysis_validation_monthly.csv")
    x, y = "theta_gradient_med", "FineModeFraction_500nm[eta]"
    month = pd.to_datetime(d.month).dt.month
    residuals = []
    # Independent least-squares removal of calendar-month effects, on each series' valid rows.
    design = pd.get_dummies(month, dtype=float).to_numpy()
    for col in [x, y]:
        a = d[col].to_numpy(); valid = np.isfinite(a)
        beta = np.linalg.lstsq(design[valid], a[valid], rcond=None)[0]
        residuals.append(a - design @ beta)
    valid = month.isin([9, 10, 11]).to_numpy() & np.isfinite(residuals[0]) & np.isfinite(residuals[1])
    expected = pearsonr(residuals[0][valid], residuals[1][valid]).statistic
    result = within_season_correlations(d).query("season == 'SON' and metric == 'fine_fraction'")
    assert set(result["mode"]) == {"raw", "calendar_month_anomaly"}
    assert result.set_index("mode").loc["calendar_month_anomaly", "r"] == pytest.approx(expected, abs=1e-12)


def prediction_fixture():
    rows = []
    for city in ["a", "b", "c", "d"]:
        for model, error in [("aerosol_column", 3), ("aerosol_meteorology", 2), ("aerosol_meteorology_vertical_regime", 1)]:
            rows.append(dict(city=city, month="2020-01", year=2020, fold=ord(city)-97, model=model,
                             task="regression", cv="city_held_out", target_local=10., prediction=10.+error))
    return pd.DataFrame(rows)


def test_paired_decomposition_adds_to_total():
    result = paired_rmse_decomposition(prediction_fixture(), reps=50).set_index("contrast")
    assert result.loc["meteorology_added", "rmse_reduction"] == pytest.approx(1)
    assert result.loc["vertical_regime_added", "rmse_reduction"] == pytest.approx(1)
    assert result.loc["total_added", "rmse_reduction"] == pytest.approx(2)
    assert result.loc["total_added", "reduction_ci95_low"] == pytest.approx(2)
    parts = result.loc[["meteorology_added", "vertical_regime_added"], "reduction_percent_aerosol_baseline"].sum()
    assert parts == pytest.approx(result.loc["total_added", "reduction_percent_aerosol_baseline"])


def test_paired_decomposition_rejects_unmatched_predictions():
    with pytest.raises(ValueError, match="same observations"):
        paired_rmse_decomposition(prediction_fixture().iloc[1:], reps=10)


def test_run_record_hashes_actual_input(tmp_path):
    import hashlib, json
    p = tmp_path / "input.csv"; p.write_bytes(b"x\n1\n")
    out = tmp_path / "run.json"
    write_run_record(out, [p], seed=7, specification="test")
    record = json.loads(out.read_text())
    assert record["inputs_sha256"][str(p)] == hashlib.sha256(b"x\n1\n").hexdigest()
    with pytest.raises(FileNotFoundError):
        write_run_record(out, [tmp_path / "absent"], seed=None, specification="invalid")


def _merra_module():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "download"))
    import download_merra2_3d_dust_profiles as merra
    return merra


def test_column_integrals_two_layer_analytic():
    merra = _merra_module()
    dz = np.full((72, 1, 1), 1000.0)
    burden = np.zeros((72, 1, 1))
    burden[71], burden[70] = 2e-3, 1e-3  # surface layer 1-2 km AMSL, next layer 2-3 km AMSL
    out = merra.column_integrals(burden, dz, np.array([[1.0]]), {"blh": np.array([[0.5]])})
    assert out["support"][0, 0] == pytest.approx(3e-3)
    assert out["moment_amsl"][0, 0] / out["support"][0, 0] == pytest.approx((2e-3 * 1.5 + 1e-3 * 2.5) / 3e-3)
    assert out["moment_agl"][0, 0] / out["support"][0, 0] == pytest.approx((2e-3 * 0.5 + 1e-3 * 1.5) / 3e-3)
    assert out["amsl_0_2km"][0, 0] == pytest.approx(2e-3)
    assert out["agl_0_2km"][0, 0] == pytest.approx(3e-3)
    assert out["above_blh"][0, 0] == pytest.approx(2e-3)  # half the surface layer plus the layer above


def test_column_integrals_clip_at_top_and_reject_bad_input():
    merra = _merra_module()
    dz = np.full((72, 1, 1), 1000.0)
    burden = np.zeros((72, 1, 1)); burden[71] = 1.0
    out = merra.column_integrals(burden, dz, np.array([[11.5]]), {})
    assert out["support"][0, 0] == pytest.approx(0.5)
    assert out["moment_amsl"][0, 0] / out["support"][0, 0] == pytest.approx(11.75)
    with pytest.raises(ValueError):
        merra.column_integrals(-burden, dz, np.array([[1.0]]), {})
    with pytest.raises(ValueError):
        merra.column_integrals(burden, dz * 0, np.array([[1.0]]), {})


def test_cell_area_weights_halve_domain_edge_cells():
    merra = _merra_module()
    w = merra.cell_area_weights()
    s = lambda deg: np.sin(np.deg2rad(deg))
    # Row 0 is the 50.0 N cell (49.75-50.25 N), of which only 49.75-50.0 N lies in the domain.
    assert w[0, 10] / w[1, 10] == pytest.approx((s(50.0) - s(49.75)) / (s(49.75) - s(49.25)), rel=1e-9)
    assert w[10, 0] == pytest.approx(w[10, 10] * 0.5, rel=1e-9)   # 55.0 E column half inside


def test_difference_breakpoint_finds_planted_shift():
    from radiosonde_trend_homogeneity import difference_breakpoint
    rng = np.random.default_rng(1)
    values = rng.normal(0, 0.3, 180)
    values[120:] -= 1.5
    idx, stat, p = difference_breakpoint(values, permutations=200)
    assert abs(idx - 120) <= 2 and p < 0.01
    idx0, stat0, p0 = difference_breakpoint(rng.normal(0, 0.3, 180), permutations=200)
    assert p0 > 0.05


def test_station_list_parser_uses_corrected_almaty_coordinates():
    from radiosonde_trend_homogeneity import station_coordinates
    coords = station_coordinates().set_index("station")
    assert coords.loc["KZM00036872", "station_lat"] == pytest.approx(43.3636)
    assert coords.loc["KZM00038341", "station_lon"] == pytest.approx(71.3)


def test_index_network_switch(monkeypatch):
    from process_near_space import IGRA_STATION_IDS, index_station_ids
    monkeypatch.delenv("IGRA_INDEX_NETWORK", raising=False)
    assert index_station_ids() == IGRA_STATION_IDS
    monkeypatch.setenv("IGRA_INDEX_NETWORK", "extended")
    extended = index_station_ids()
    assert len(extended) == 22
    assert set(IGRA_STATION_IDS) <= set(extended)
    assert {"CHM00051431", "CHM00051076"} <= set(extended)  # Yining and Altay


def _derived_header(year, month, hour, mixhgt, numlev):
    line = [" "] * 157
    def put(start, end, text):
        text = str(text).rjust(end - start + 1)
        line[start - 1:end] = list(text)
    line[0] = "#"
    put(2, 12, "KZM00000000"); put(14, 17, year); put(19, 20, f"{month:02d}"); put(22, 23, "15")
    put(25, 26, f"{hour:02d}"); put(32, 36, numlev); put(68, 73, mixhgt)
    return "".join(line)


def _derived_level(ptemp):
    line = [" "] * 151
    text = str(ptemp).rjust(7)
    line[40:47] = list(text)
    return "".join(line)


def test_mixed_layer_parser_rules(tmp_path):
    from process_near_space import read_mixed_layer_heights
    lines = [
        _derived_header(2015, 7, 12, 850, 2), _derived_level(3000), _derived_level(2995),       # reported value
        _derived_header(2015, 1, 0, -99999, 2), _derived_level(2700), _derived_level(2720),     # stable surface layer -> 0
        _derived_header(2015, 1, 12, -99999, 2), _derived_level(2700), _derived_level(2690),    # no stable layer -> missing
        _derived_header(2009, 7, 12, 900, 1), _derived_level(3000),                              # outside window
        _derived_header(2015, 7, 6, 900, 1), _derived_level(3000),                               # non-synoptic hour
    ]
    path = tmp_path / "X-drvd.txt"
    path.write_text("\n".join(lines) + "\n")
    out = read_mixed_layer_heights(path)
    assert len(out) == 3
    assert out.iloc[0].mixed_layer_agl_m == 850
    assert out.iloc[1].mixed_layer_agl_m == 0
    assert np.isnan(out.iloc[2].mixed_layer_agl_m)


def _igra_header(day, numlev):
    line = [" "] * 71
    def put(start, end, text):
        text = str(text).rjust(end - start + 1)
        line[start - 1:end] = list(text)
    line[0] = "#"
    put(2, 12, "KZM00035394"); put(14, 17, 2015); put(19, 20, "01"); put(22, 23, f"{day:02d}")
    put(25, 26, "00"); put(33, 36, numlev); put(56, 62, 498000); put(64, 71, 731500)
    return "".join(line)


def _igra_level(pressure_pa, temp_c):
    line = [" "] * 51
    line[0:2] = list("10")
    line[9:15] = list(str(pressure_pa).rjust(6))
    line[16:21] = list("  100")
    line[22:27] = list(str(int(round(temp_c * 10))).rjust(5))
    line[28:33] = list("  500")
    return "".join(line)


def test_parser_uses_exact_standard_levels_only(tmp_path):
    from process_near_space import parse_igra_soundings, _potential_temperature
    lines = [
        _igra_header(1, 2), _igra_level(92520, 0.0), _igra_level(70000, -5.0),                            # no exact 925 hPa
        _igra_header(2, 3), _igra_level(92500, 0.0), _igra_level(70000, -5.0), _igra_level(69970, -20.0),  # 699.7 after 700
    ]
    path = tmp_path / "KZM00035394-data.txt"
    path.write_text("\n".join(lines) + "\n")
    meta = {"station_id": "KZM00035394", "name": "KARAGANDA", "lat": 49.8, "lon": 73.15}
    out = parse_igra_soundings(path, meta)
    assert len(out) == 1
    expected = _potential_temperature(-5.0, 700.0) - _potential_temperature(0.0, 925.0)
    assert out.iloc[0]["theta_gradient_700_925_K"] == pytest.approx(expected)


def test_cats_bin_depths_boundaries():
    from cats_vertical_replication import bin_depths
    L = 3
    top = np.full((4, L), -999.0); base = np.full((4, L), -999.0)
    feature = np.zeros((4, L), int); aerosol = np.zeros((4, L), int)
    score = np.full((4, L), -10); opacity = np.zeros((4, L), int)
    # 0: dust 1-3 km over a 0.5 km surface
    top[0, 0], base[0, 0], feature[0, 0], aerosol[0, 0] = 3.0, 1.0, 3, 3
    # 1: opaque smoke 4-6 km hides a dust-mixture layer at 1-2 km
    top[1, 0], base[1, 0], feature[1, 0], aerosol[1, 0], opacity[1, 0] = 6.0, 4.0, 3, 7, 1
    top[1, 1], base[1, 1], feature[1, 1], aerosol[1, 1] = 2.0, 1.0, 3, 4
    # 2: dust 11-14 km truncated at 12.05 km; low-confidence dust at 2-3 km; a cloud at 6-7 km
    top[2, 0], base[2, 0], feature[2, 0], aerosol[2, 0] = 14.0, 11.0, 3, 3
    top[2, 1], base[2, 1], feature[2, 1], aerosol[2, 1], score[2, 1] = 3.0, 2.0, 3, 3, -3
    top[2, 2], base[2, 2], feature[2, 2] = 7.0, 6.0, 1
    surface = np.array([0.5, 0.0, 0.0, 13.0])  # 3: surface above the grid top (no searchable depth)
    searched, dust = bin_depths(top, base, feature, aerosol, score, opacity, surface)
    assert np.allclose(searched[0], [1.5, 3.0, 5.0, 2.05])
    assert np.allclose(dust[0], [1.0, 1.0, 0.0, 0.0])
    assert np.allclose(searched[1], [0.0, 1.0, 5.0, 2.05]) and np.allclose(dust[1], 0.0)
    assert np.allclose(dust[2], [0.0, 1.0, 0.0, 1.05])
    assert np.allclose(searched[3], 0.0) and np.allclose(dust[3], 0.0)
    _, strict = bin_depths(top, base, feature, aerosol, score, opacity, surface, min_score=5)
    assert np.allclose(strict[2], [0.0, 0.0, 0.0, 1.05])


def test_cats_anomaly_correlation_uses_partial_dof():
    import statsmodels.formula.api as smf
    from cats_vertical_replication import anomaly_correlation
    rng = np.random.default_rng(3)
    months = pd.period_range("2015-03", "2017-09", freq="M").astype(str)
    df = pd.DataFrame({"month": months, "x": rng.normal(size=len(months))})
    df["y"] = 0.5 * df.x + rng.normal(size=len(months))
    cal = df.month.str.slice(5, 7)
    for c in ("x", "y"):
        df[c + "_a"] = df[c] - df.groupby(cal)[c].transform("mean")
    out = anomaly_correlation(df, "x_a", "y_a")
    ols = smf.ols("y ~ x + C(cal)", data=df.assign(cal=cal)).fit()
    assert out["dof"] == int(ols.df_resid)
    assert abs(out["p"] - ols.pvalues["x"]) < 1e-10
