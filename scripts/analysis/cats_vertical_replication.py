"""Independent-lidar replication of the CALIOP regime contrast in dust vertical placement, using CATS.

Pre-specified plan (fixed and committed before any CATS granule over the domain was analysed):

Question. Does the ISS Cloud-Aerosol Transport System (CATS, 1064 nm, non-sun-synchronous orbit)
reproduce the CALIOP result that dust-plus-polluted-dust occurrence sits higher in coarse
dust-transport months than in fine-mode stagnation months (CALIOP vertical-centroid altitude
2.25 versus 1.69 km on four above-sea-level bins)?

Inputs. CATS-ISS L2O 5 km layer products, Mode 7.2, version V3-01, night (N) and day (D) files,
25 March 2015 to 29 October 2017 (the whole Mode 7.2 record; Mode 7.1 used other fields of view
and is excluded). Profiles whose fore-FOV centre lies in 35-50 N, 55-90 E. Regime labels from
outputs/tables/regimes/aerosol_regime_monthly.csv; CALIOP monthly metrics from
outputs/tables/validation/caliop_vertical_regime_monthly.csv.

Occurrence index (mirrors the CALIOP Level 3 cloud-free detection frequency). Only cloud-free
profiles are used (Sky_Condition 0 or 1). For each profile and each above-sea-level bin
(0-2, 2-5, 5-10, 10-15 km, with the top bin truncated at 12.05 km as on the CALIOP V5 grid) the
searched depth is the part of the bin above the DEM surface and above the base of the highest
opaque layer; the dust depth is the overlap of that searched range with aerosol layers
(Feature_Type 3) typed dust (3) or dust mixture (4), the CATS counterparts of CALIOP dust and
polluted dust. Monthly regional detection frequency per bin = sum of dust depth / sum of searched
depth over all selected profiles. Frequencies are normalised to sum to one; the vertical-centroid
altitude uses the CALIOP nominal midpoints (1, 3.5, 7.5, 12.5 km) and the 0-2 km fraction is the
lowest normalised bin, exactly as in vertical_regime_diagnostics.py. Months need at least 100
cloud-free in-domain profiles.

Primary tests.
  P1 Coarse dust-transport minus fine-mode stagnation difference in regime-mean CATS centroid,
     95% interval from resampling months independently within each regime (100,000 draws,
     seed 20260925). Replication succeeds if the difference is positive and the interval
     excludes zero.
  P2 Pearson correlation of monthly CATS and CALIOP centroids over overlapping months, with the
     repository's AR(1)-adjusted interval (corr_stats). Agreement if r > 0 and the interval
     excludes zero.
Secondary (reported whatever the outcome): the same two tests for the 0-2 km fraction
(fine-mode stagnation expected higher); the calendar-month-anomaly correlation of the two
centroids (only about three years, so low power); the CALIOP P1 contrast on the same months as a
like-for-like benchmark.
Sensitivities (pre-specified, all reported): night profiles only (Day_Night_Flag 0); aerosol
layers with |Feature_Type_Score| >= 5 only.

What would show the approach is wrong: a P1 interval including zero or a negative difference, or
a P2 correlation that is not positive. Threats: CATS 1064 nm typing differs from CALIOP 532 nm
typing, CATS samples all local times while CALIOP samples about 01:30 and 13:30, and daytime
CATS detection is noisier. All results are reported in SI Table S29 regardless of outcome.

Post hoc (labelled as such in all outputs): because only two fine-mode stagnation months fall in the
CATS record, an April-June minus November-February contrast was added after the pre-specified run.
Also post hoc, after an independent code review: an equal day-night weighting of the monthly index
(CALIOP's monthly product averages its day and night fractions, whereas the plan pooled all profiles).

Corrections after the independent code review (not changes of method): nine granules were processed
twice by NASA (start times 1-2 s apart), so only the latest processing of each is used; and the
calendar-month-anomaly correlation now takes its P value and interval from the partial-correlation
degrees of freedom (n - 2 - 11 month dummies) instead of treating the anomalies as independent.
"""
from __future__ import annotations

from pathlib import Path
import re
import sys

import h5py
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproducibility import write_run_record  # noqa: E402
from validation_analysis import corr_stats  # noqa: E402

BASE = Path(__file__).resolve().parents[2]
RAW_DIR = BASE / "Data" / "cats" / "raw"
MONTHLY_OUT = BASE / "outputs" / "tables" / "validation" / "cats_vertical_monthly.csv"
SUMMARY_OUT = BASE / "outputs" / "tables" / "validation" / "cats_vertical_replication.csv"
GRANULE_LOG = BASE / "outputs" / "tables" / "validation" / "cats_vertical_granule_log.csv"
REGIMES = BASE / "outputs" / "tables" / "regimes" / "aerosol_regime_monthly.csv"
CALIOP = BASE / "outputs" / "tables" / "validation" / "caliop_vertical_regime_monthly.csv"

DOMAIN = (35.0, 50.0, 55.0, 90.0)
BINS = [(0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 15.0)]
CENTERS = np.array([1.0, 3.5, 7.5, 12.5])
TOP_KM = 12.05
DUST_TYPES = (3, 4)
MIN_PROFILES = 100
# variant: (profiles selected by Day_Night_Flag, minimum |Feature_Type_Score|); 0 = night, 1 = twilight, 2 = day
VARIANTS = {"all_profiles": ("all", 0), "night_only": ("night", 0), "score_ge5": ("all", 5), "day_only": ("day", 0)}
DUPLICATE_SECONDS = 10
COARSE, FINE = "Coarse dust transport", "Fine-mode stagnation"


def bin_depths(top, base, feature, aerosol, score, opacity, surface, min_score=0):
    """Searched and dust depth (km) per profile and bin.

    top, base, feature, aerosol, score, opacity: (P, L) layer arrays; surface: (P,) DEM altitude (km).
    Returns two (P, 4) arrays. Invalid layers carry altitudes of -999.
    """
    valid = (top > -900) & (base > -900) & (top > base)
    opaque_base = np.where(valid & (opacity == 1), base, -np.inf).max(axis=1)
    lower = np.maximum(surface, opaque_base)
    dust = valid & (feature == 3) & np.isin(aerosol, DUST_TYPES) & (np.abs(score) >= min_score)
    searched = np.zeros((len(surface), len(BINS)))
    dusty = np.zeros_like(searched)
    for k, (lo, hi) in enumerate(BINS):
        hi = min(hi, TOP_KM)
        start = np.maximum(lo, lower)
        searched[:, k] = np.clip(hi - start, 0.0, None)
        overlap = np.minimum(top, hi) - np.maximum(base, start[:, None])
        dusty[:, k] = np.where(dust, np.clip(overlap, 0.0, None), 0.0).sum(axis=1)
    return searched, dusty


def granule_sums(path: Path) -> pd.DataFrame:
    """Monthly sums (per variant) of searched and dust depth for the in-domain cloud-free profiles."""
    with h5py.File(path, "r") as f:
        g, d = f["geolocation"], f["layer_descriptor"]
        lat, lon = g["CATS_Fore_FOV_Latitude"][:, 1], g["CATS_Fore_FOV_Longitude"][:, 1]
        keep = (lat >= DOMAIN[0]) & (lat <= DOMAIN[1]) & (lon >= DOMAIN[2]) & (lon <= DOMAIN[3])
        keep &= np.isin(d["Sky_Condition_Fore_FOV"][()], (0, 1))
        if not keep.any():
            return pd.DataFrame()
        arrays = {name: d[name][()][keep] for name in [
            "Layer_Top_Altitude_Fore_FOV", "Layer_Base_Altitude_Fore_FOV", "Feature_Type_Fore_FOV",
            "Aerosol_Type_Fore_FOV", "Feature_Type_Score_Fore_FOV", "Opacity_Fore_FOV",
            "DEM_Surface_Altitude_Fore_FOV", "Day_Night_Flag", "Profile_UTC_Date"]}
    month = pd.Series(arrays["Profile_UTC_Date"]).astype(str).str.slice(0, 4) + "-" + \
        pd.Series(arrays["Profile_UTC_Date"]).astype(str).str.slice(4, 6)
    rows = []
    for variant, night in VARIANTS.items():
        searched, dusty = bin_depths(
            arrays["Layer_Top_Altitude_Fore_FOV"], arrays["Layer_Base_Altitude_Fore_FOV"],
            arrays["Feature_Type_Fore_FOV"], arrays["Aerosol_Type_Fore_FOV"],
            arrays["Feature_Type_Score_Fore_FOV"], arrays["Opacity_Fore_FOV"],
            arrays["DEM_Surface_Altitude_Fore_FOV"], min_score=night[1])
        flag = arrays["Day_Night_Flag"]
        select = {"all": np.ones(len(month), bool), "night": flag == 0, "day": flag != 0}[night[0]]
        for m in np.unique(month[select]):
            idx = select & (month.to_numpy() == m)
            row = {"variant": variant, "month": m, "profiles": int(idx.sum())}
            for k in range(len(BINS)):
                row[f"searched_{k}"] = searched[idx, k].sum()
                row[f"dust_{k}"] = dusty[idx, k].sum()
            rows.append(row)
    return pd.DataFrame(rows)


def select_granules(files: list[Path]) -> tuple[list[Path], pd.DataFrame]:
    """Drop NASA reprocessings of the same orbit segment (same mode and stop time, start within a few
    seconds), keeping the latest production."""
    pattern = re.compile(r"L2O_([ND])-.*\.(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})T(\d{2}-\d{2}-\d{2})UTC")
    rows = []
    for path in files:
        mode, start, stop = pattern.search(path.name).groups()
        start_ts = pd.Timestamp(start[:10] + " " + start[11:].replace("-", ":"))
        with h5py.File(path, "r") as f:
            produced = f["metadata_parameters/Granule_Production_DateTime"][()].decode()
        rows.append({"granule": path.name, "mode": mode, "start": start_ts, "stop": stop, "produced": produced})
    log = pd.DataFrame(rows).sort_values(["mode", "start"]).reset_index(drop=True)
    log["duplicate_of"] = ""
    for (_, _), group in log.groupby(["mode", "stop"]):
        if len(group) < 2:
            continue
        group = group.sort_values("start")
        for i in range(1, len(group)):
            a, b = group.iloc[i - 1], group.iloc[i]
            if (b.start - a.start).total_seconds() <= DUPLICATE_SECONDS and b.start.date() == a.start.date():
                older, newer = (a, b) if a.produced < b.produced else (b, a)
                log.loc[log.granule == older.granule, "duplicate_of"] = newer.granule
    kept = [p for p in files if p.name in set(log.loc[log.duplicate_of == "", "granule"])]
    return kept, log


def normalised(frequencies: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norm = frequencies / frequencies.sum(axis=1, keepdims=True)
    return norm @ CENTERS, norm[:, 0]


def monthly_metrics(sums: pd.DataFrame) -> pd.DataFrame:
    total = sums.groupby(["variant", "month"], as_index=False).sum(numeric_only=True)
    freq = np.column_stack([total[f"dust_{k}"] / total[f"searched_{k}"] for k in range(len(BINS))])
    # POST HOC variant: equal day-night weighting of the bin frequencies, as in CALIOP's monthly product.
    day = total[total.variant == "day_only"].set_index("month")
    night = total[total.variant == "night_only"].set_index("month")
    common = day.index.intersection(night.index)
    equal = pd.DataFrame({"variant": "day_night_equal_post_hoc", "month": common,
                          "profiles": np.minimum(day.loc[common, "profiles"], night.loc[common, "profiles"]).to_numpy()})
    eq_freq = np.column_stack([
        0.5 * (day.loc[common, f"dust_{k}"] / day.loc[common, f"searched_{k}"]
               + night.loc[common, f"dust_{k}"] / night.loc[common, f"searched_{k}"]).to_numpy()
        for k in range(len(BINS))])
    total["cats_center_altitude_km"], total["cats_near_surface_fraction_0_2km"] = normalised(freq)
    equal["cats_center_altitude_km"], equal["cats_near_surface_fraction_0_2km"] = normalised(eq_freq)
    total = pd.concat([total, equal], ignore_index=True)
    total.loc[total.profiles < MIN_PROFILES, ["cats_center_altitude_km", "cats_near_surface_fraction_0_2km"]] = np.nan
    return total


def group_difference(df: pd.DataFrame, col: str, mask_a, mask_b, seed: int = 20260925, draws: int = 100_000):
    a = df.loc[mask_a, col].dropna().to_numpy()
    b = df.loc[mask_b, col].dropna().to_numpy()
    rng = np.random.default_rng(seed)
    diff = rng.choice(a, (draws, len(a))).mean(1) - rng.choice(b, (draws, len(b))).mean(1)
    return {"n_coarse": len(a), "n_fine": len(b), "coarse_mean": a.mean(), "fine_mean": b.mean(),
            "difference": a.mean() - b.mean(), "ci95_low": np.quantile(diff, 0.025),
            "ci95_high": np.quantile(diff, 0.975), "share_draws_le_zero": float((diff <= 0).mean())}


def anomaly_correlation(both: pd.DataFrame, x: str, y: str) -> dict:
    """Correlation of calendar-month anomalies with partial-correlation degrees of freedom:
    removing k calendar-month means uses k - 1 dummy covariates, so df = n - 2 - (k - 1)."""
    q = both["month"].str.slice(5, 7).nunique() - 1
    n = len(both)
    r = float(np.corrcoef(both[x], both[y])[0, 1])
    dof = n - 2 - q
    t_value = abs(r) * np.sqrt(dof / max(1e-12, 1 - r**2))
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3 - q)
    return {"n": n, "r": r, "p": float(2 * t_dist.sf(t_value, dof)), "dof": dof,
            "ci95_low": float(np.tanh(z - 1.959964 * se)), "ci95_high": float(np.tanh(z + 1.959964 * se))}


def regime_difference(df: pd.DataFrame, col: str, seed: int = 20260925, draws: int = 100_000):
    return group_difference(df, col, df.regime == COARSE, df.regime == FINE, seed, draws)


def season_difference(df: pd.DataFrame, col: str):
    """POST HOC (added after the pre-specified run showed only two fine-mode stagnation months in the
    CATS record): April-June minus November-February, the season split used for the event classes.
    Columns n_coarse/n_fine then hold the warm-season and winter month counts."""
    cal = df["month"].str.slice(5, 7).astype(int)
    return group_difference(df, col, cal.isin([4, 5, 6]), cal.isin([11, 12, 1, 2]))


def main() -> None:
    files = sorted(RAW_DIR.glob("CATS-ISS_L2O_*-M7.2-V3-01_05kmLay.*.hdf5"))
    if not files:
        raise FileNotFoundError(f"No CATS granules in {RAW_DIR}; run scripts/download/download_cats_l2o_layers.py")
    files, log = select_granules(files)
    parts = {p.name: granule_sums(p) for p in files}
    log["cloud_free_domain_profiles_used"] = log.granule.isin([k for k, v in parts.items() if not v.empty])
    log.to_csv(GRANULE_LOG, index=False)
    print(f"{len(log)} granules listed, {int((log.duplicate_of != '').sum())} duplicate processings dropped, "
          f"{int(log.cloud_free_domain_profiles_used.sum())} with cloud-free profiles centred in the domain")
    sums = pd.concat(parts.values(), ignore_index=True)
    monthly = monthly_metrics(sums)
    regimes = pd.read_csv(REGIMES)[["month", "regime"]]
    caliop = pd.read_csv(CALIOP)[["month", "dust_plus_polluted_dust_center_altitude_km",
                                  "dust_plus_polluted_dust_near_surface_fraction_0_2km"]]
    monthly = monthly.merge(regimes, on="month", how="left").merge(caliop, on="month", how="left")
    monthly.to_csv(MONTHLY_OUT, index=False)

    rows = []
    for variant, frame in monthly.groupby("variant"):
        if variant == "day_only":  # only an ingredient of the post-hoc equal day-night weighting
            continue
        frame = frame.copy()
        for metric, caliop_col in [("cats_center_altitude_km", "dust_plus_polluted_dust_center_altitude_km"),
                                   ("cats_near_surface_fraction_0_2km", "dust_plus_polluted_dust_near_surface_fraction_0_2km")]:
            rows.append({"variant": variant, "test": "regime_contrast", "metric": metric,
                         **regime_difference(frame, metric)})
            stats = corr_stats(frame, metric, caliop_col) or {}
            rows.append({"variant": variant, "test": "caliop_correlation", "metric": metric, **stats})
            both = frame.dropna(subset=[metric, caliop_col]).copy()
            cal_month = both["month"].str.slice(5, 7)
            for col in (metric, caliop_col):
                both[col + "_anom"] = both[col] - both.groupby(cal_month)[col].transform("mean")
            stats = anomaly_correlation(both, metric + "_anom", caliop_col + "_anom")
            rows.append({"variant": variant, "test": "caliop_anomaly_correlation", "metric": metric, **stats})
            rows.append({"variant": variant, "test": "season_contrast_post_hoc", "metric": metric,
                         **season_difference(frame, metric)})
            if variant == "all_profiles":
                same = frame.dropna(subset=[metric])
                rows.append({"variant": "caliop_same_months", "test": "regime_contrast", "metric": caliop_col,
                             **regime_difference(same, caliop_col)})
                rows.append({"variant": "caliop_same_months", "test": "season_contrast_post_hoc", "metric": caliop_col,
                             **season_difference(same, caliop_col)})
    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_OUT, index=False)
    write_run_record(SUMMARY_OUT.with_suffix(".run.json"), [Path(__file__), REGIMES, CALIOP], seed=20260925,
                     specification="CATS L2O 5 km layer M7.2 V3-01 cloud-free dust+dust-mixture occurrence on "
                                   "CALIOP bins; pre-specified in the module docstring.")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
