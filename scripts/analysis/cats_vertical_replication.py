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
"""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproducibility import write_run_record  # noqa: E402
from validation_analysis import corr_stats  # noqa: E402

BASE = Path(__file__).resolve().parents[2]
RAW_DIR = BASE / "Data" / "cats" / "raw"
MONTHLY_OUT = BASE / "outputs" / "tables" / "validation" / "cats_vertical_monthly.csv"
SUMMARY_OUT = BASE / "outputs" / "tables" / "validation" / "cats_vertical_replication.csv"
REGIMES = BASE / "outputs" / "tables" / "regimes" / "aerosol_regime_monthly.csv"
CALIOP = BASE / "outputs" / "tables" / "validation" / "caliop_vertical_regime_monthly.csv"

DOMAIN = (35.0, 50.0, 55.0, 90.0)
BINS = [(0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 15.0)]
CENTERS = np.array([1.0, 3.5, 7.5, 12.5])
TOP_KM = 12.05
DUST_TYPES = (3, 4)
MIN_PROFILES = 100
VARIANTS = {"all_profiles": None, "night_only": 0, "score_ge5": None}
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
            arrays["DEM_Surface_Altitude_Fore_FOV"], min_score=5 if variant == "score_ge5" else 0)
        select = np.ones(len(month), bool) if night is None else arrays["Day_Night_Flag"] == night
        for m in np.unique(month[select]):
            idx = select & (month.to_numpy() == m)
            row = {"variant": variant, "month": m, "profiles": int(idx.sum())}
            for k in range(len(BINS)):
                row[f"searched_{k}"] = searched[idx, k].sum()
                row[f"dust_{k}"] = dusty[idx, k].sum()
            rows.append(row)
    return pd.DataFrame(rows)


def monthly_metrics(sums: pd.DataFrame) -> pd.DataFrame:
    total = sums.groupby(["variant", "month"], as_index=False).sum(numeric_only=True)
    freq = np.column_stack([total[f"dust_{k}"] / total[f"searched_{k}"] for k in range(len(BINS))])
    norm = freq / freq.sum(axis=1, keepdims=True)
    total["cats_center_altitude_km"] = norm @ CENTERS
    total["cats_near_surface_fraction_0_2km"] = norm[:, 0]
    total.loc[total.profiles < MIN_PROFILES, ["cats_center_altitude_km", "cats_near_surface_fraction_0_2km"]] = np.nan
    return total


def regime_difference(df: pd.DataFrame, col: str, seed: int = 20260925, draws: int = 100_000):
    a = df.loc[df.regime == COARSE, col].dropna().to_numpy()
    b = df.loc[df.regime == FINE, col].dropna().to_numpy()
    rng = np.random.default_rng(seed)
    diff = rng.choice(a, (draws, len(a))).mean(1) - rng.choice(b, (draws, len(b))).mean(1)
    return {"n_coarse": len(a), "n_fine": len(b), "coarse_mean": a.mean(), "fine_mean": b.mean(),
            "difference": a.mean() - b.mean(), "ci95_low": np.quantile(diff, 0.025),
            "ci95_high": np.quantile(diff, 0.975), "share_draws_le_zero": float((diff <= 0).mean())}


def main() -> None:
    files = sorted(RAW_DIR.glob("CATS-ISS_L2O_*-M7.2-V3-01_05kmLay.*.hdf5"))
    if not files:
        raise FileNotFoundError(f"No CATS granules in {RAW_DIR}; run scripts/download/download_cats_l2o_layers.py")
    sums = pd.concat([granule_sums(p) for p in files], ignore_index=True)
    monthly = monthly_metrics(sums)
    regimes = pd.read_csv(REGIMES)[["month", "regime"]]
    caliop = pd.read_csv(CALIOP)[["month", "dust_plus_polluted_dust_center_altitude_km",
                                  "dust_plus_polluted_dust_near_surface_fraction_0_2km"]]
    monthly = monthly.merge(regimes, on="month", how="left").merge(caliop, on="month", how="left")
    monthly.to_csv(MONTHLY_OUT, index=False)

    rows = []
    for variant, frame in monthly.groupby("variant"):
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
            stats = corr_stats(both, metric + "_anom", caliop_col + "_anom") or {}
            rows.append({"variant": variant, "test": "caliop_anomaly_correlation", "metric": metric, **stats})
            if variant == "all_profiles":
                same = frame.dropna(subset=[metric])
                rows.append({"variant": "caliop_same_months", "test": "regime_contrast", "metric": caliop_col,
                             **regime_difference(same, caliop_col)})
    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_OUT, index=False)
    write_run_record(SUMMARY_OUT.with_suffix(".run.json"), [Path(__file__), REGIMES, CALIOP], seed=20260925,
                     specification="CATS L2O 5 km layer M7.2 V3-01 cloud-free dust+dust-mixture occurrence on "
                                   "CALIOP bins; pre-specified in the module docstring.")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
