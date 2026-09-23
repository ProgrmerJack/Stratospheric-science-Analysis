from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import os

import math
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data"
STATION_LIST_FILE = DATA_DIR / "igra" / "metadata" / "igra2-station-list.txt"
CENTRAL_ASIA_BOUNDS = {"lat_min": 35.0, "lat_max": 50.0, "lon_min": 55.0, "lon_max": 90.0}
# NOAA list of 2026-09-22, used for the inventory and the extended network. It corrects
# ALMATY AS to 43.3636 N and moves Urumqi to 43.7433 N, 87.7433 E, 1013 m. The archived
# list above is kept only as the elevation fallback (see _fill_missing_elevations).
CURRENT_STATION_LIST_FILE = DATA_DIR / "igra" / "metadata" / "igra2-station-list_2026-09-22.txt"
# Standard pressure levels read from each sounding (Pa -> hPa key).
STANDARD_LEVELS_PA = {92500: 925, 85000: 850, 70000: 700, 50000: 500, 30000: 300, 10000: 100}
DERIVED_DIR = DATA_DIR / "igra" / "derived"
IGRA_STATION_IDS = [
    "KZM00036872",  # Almaty AS
    "KZM00038341",  # Taraz
    "KZM00038064",  # Kyzylorda AS
    "KZM00035394",  # Karaganda
    "KZM00035671",  # Zhezkazgan
    "CHM00051709",  # Kashi
    "CHM00051828",  # Hotan
    "CHM00051463",  # Urumqi
    "IRM00040745",  # Mashhad
]
AOD_FILE = DATA_DIR / "aeronet" / "AOD" / "AOD20" / "MONTHLY" / "19930101_20251101_Dushanbe.lev20"
SDA_FILE = (
    DATA_DIR
    / "aeronet"
    / "SDA"
    / "SDA20"
    / "MONTHLY"
    / "19930101_20251101_Dushanbe.ONEILL_lev20"
)
AOD_DIR = DATA_DIR / "aeronet" / "AOD" / "AOD20" / "MONTHLY"
SDA_DIR = DATA_DIR / "aeronet" / "SDA" / "SDA20" / "MONTHLY"
OUTPUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
for _table_group in ("ingest", "validation", "regimes", "impacts", "trajectories"):
    (TABLE_DIR / _table_group).mkdir(parents=True, exist_ok=True)
SOUNDING_COLUMNS = [
    "station_id",
    "station_name",
    "station_lat",
    "station_lon",
    "datetime",
    "theta_gradient_700_925_K",
    "n2_300_100_s2",
    "theta_850_K",
    "relative_humidity_850_pct",
    "height_925_m",
    "height_diff_700_925_m",
]


def _parse_int(segment: str) -> Optional[int]:
    segment = segment.strip()
    if not segment or segment in {"-9999", "-8888"}:
        return None
    return int(segment)


def _parse_float(segment: str, scale: float) -> Optional[float]:
    value = _parse_int(segment)
    if value is None:
        return None
    return value / scale


def _potential_temperature(temp_c: float, pressure_hpa: float) -> float:
    """Compute potential temperature (K) using Poisson's equation."""
    temp_k = temp_c + 273.15
    exponent = 0.2854  # R/cp for dry air
    return temp_k * (1000.0 / pressure_hpa) ** exponent


def _in_central_asia(lat: float, lon: float) -> bool:
    return (
        CENTRAL_ASIA_BOUNDS["lat_min"] <= lat <= CENTRAL_ASIA_BOUNDS["lat_max"]
        and CENTRAL_ASIA_BOUNDS["lon_min"] <= lon <= CENTRAL_ASIA_BOUNDS["lon_max"]
    )


def read_igra_station_list(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if len(line) < 88:
            continue
        try:
            rows.append(
                {
                    "station_id": line[:11].strip(),
                    "lat": float(line[12:20]),
                    "lon": float(line[21:30]),
                    "elevation_m": float(line[31:37]),
                    "name": line[41:72].strip(),
                    "first_year": int(line[72:76]),
                    "last_year": int(line[77:81]),
                    "soundings_total": int(line[82:88]),
                }
            )
        except ValueError:
            continue
    return pd.DataFrame(rows)


def _fill_missing_elevations(stations: pd.DataFrame, fallback: pd.DataFrame) -> pd.DataFrame:
    """Carry archived elevations where the current NOAA list reports the -999.9 fill value.

    The 2026-09-22 list dropped the elevations of Kashi and Hotan, which the screening
    uses to explain why they never report a 925 hPa level.
    """
    archived = fallback.set_index("station_id")["elevation_m"]
    missing = stations["elevation_m"] <= -999.0
    out = stations.copy()
    out["elevation_source"] = "current_list"
    out.loc[missing, "elevation_source"] = "archived_list"
    out.loc[missing, "elevation_m"] = out.loc[missing, "station_id"].map(archived)
    return out


def index_station_ids() -> list[str]:
    """Stations entering the stability index.

    Default: the nine-station candidate list. With IGRA_INDEX_NETWORK=extended, every station in
    the current NOAA list inside the domain with records after 2010 (full-pipeline sensitivity run
    by extended_network_full_rerun.py).
    """
    if os.environ.get("IGRA_INDEX_NETWORK", "primary") == "extended":
        stations = read_igra_station_list(CURRENT_STATION_LIST_FILE)
        inside = stations.apply(lambda row: _in_central_asia(row["lat"], row["lon"]), axis=1)
        return stations.loc[inside & stations["last_year"].ge(2010), "station_id"].tolist()
    return IGRA_STATION_IDS


def _station_inventory(stations: pd.DataFrame) -> pd.DataFrame:
    inventory = stations[stations["station_id"].isin(index_station_ids())].copy()
    inventory["data_file"] = inventory["station_id"].map(
        lambda station_id: f"Data/igra/stations/{station_id}-data.txt"
    )
    inventory["file_available"] = inventory["data_file"].map(lambda path: (BASE_DIR / path).exists())
    inventory["in_central_asia"] = inventory.apply(lambda row: _in_central_asia(row["lat"], row["lon"]), axis=1)
    return inventory.sort_values(["file_available", "last_year", "station_id"], ascending=[False, False, True])


def _validate_sounding_header(header: str, station_meta: dict) -> None:
    station_id = header[1:12].strip()
    lat = _parse_float(header[55:62], 10000.0)
    lon = _parse_float(header[63:71], 10000.0)
    if station_id != station_meta["station_id"]:
        raise ValueError(f"{station_meta['station_id']} file contains header for {station_id}")
    if lat is None or lon is None or not _in_central_asia(lat, lon):
        raise ValueError(f"{station_id} is outside Central Asia bounds: lat={lat}, lon={lon}")


def _n2_between(level_low: dict, level_high: dict) -> float:
    if any(math.isnan(level["temp_c"]) or math.isnan(level["gph"]) for level in (level_low, level_high)):
        return math.nan
    theta_low = _potential_temperature(level_low["temp_c"], level_low["pressure_hpa"])
    theta_high = _potential_temperature(level_high["temp_c"], level_high["pressure_hpa"])
    dz = level_high["gph"] - level_low["gph"]
    if dz <= 0:
        return math.nan
    theta_mid = (theta_low + theta_high) / 2.0
    return 9.80665 / theta_mid * ((theta_high - theta_low) / dz)


def parse_igra_soundings(path: Path, station_meta: dict) -> pd.DataFrame:
    records: List[Dict[str, float]] = []
    checked_header = False
    with path.open("r", encoding="utf-8") as handle:
        while True:
            header = handle.readline()
            if not header:
                break
            if not header.startswith("#"):
                continue
            if not checked_header:
                _validate_sounding_header(header, station_meta)
                checked_header = True

            year = _parse_int(header[13:17])
            month = _parse_int(header[18:20])
            day = _parse_int(header[21:23])
            hour = _parse_int(header[24:26])
            num_levels = _parse_int(header[32:36]) or 0

            if not (year and month and day):
                # skip malformed entries
                for _ in range(num_levels):
                    handle.readline()
                continue

            sounding_ts = pd.Timestamp(
                year=int(year),
                month=int(month),
                day=int(day),
                hour=int(hour) if hour is not None and hour <= 23 else 0,
            )

            level_store: Dict[int, Dict[str, Optional[float]]] = {}

            for _ in range(num_levels):
                data_line = handle.readline()
                if not data_line:
                    break
                lvl_type_major = _parse_int(data_line[0:1])
                pressure = _parse_int(data_line[9:15])
                gph = _parse_int(data_line[16:21])
                temp_c = _parse_float(data_line[22:27], 10.0)
                rh = _parse_float(data_line[28:33], 10.0)

                if pressure is None or lvl_type_major is None:
                    continue
                # Only exact standard pressure levels; nearby significant levels (e.g. 925.2
                # or 699.7 hPa) are neither accepted in place of nor allowed to replace them.
                pressure_key = STANDARD_LEVELS_PA.get(pressure)
                if pressure_key is None:
                    continue
                if pressure_key in level_store and not math.isnan(level_store[pressure_key]["temp_c"]):
                    continue
                pressure_hpa = pressure / 100.0

                level_store[pressure_key] = {
                    "pressure_hpa": pressure_hpa,
                    "gph": float(gph) if gph is not None else math.nan,
                    "temp_c": temp_c if temp_c is not None else math.nan,
                    "rh": rh if rh is not None else math.nan,
                }

            lvl925 = level_store.get(925)
            lvl850 = level_store.get(850)
            lvl700 = level_store.get(700)
            lvl500 = level_store.get(500)
            lvl300 = level_store.get(300)
            lvl100 = level_store.get(100)

            if not lvl925 or not lvl700:
                continue
            if math.isnan(lvl925["temp_c"]) or math.isnan(lvl700["temp_c"]):
                continue

            theta925 = _potential_temperature(
                lvl925["temp_c"], lvl925["pressure_hpa"]
            )
            theta700 = _potential_temperature(
                lvl700["temp_c"], lvl700["pressure_hpa"]
            )
            theta850 = (
                _potential_temperature(lvl850["temp_c"], lvl850["pressure_hpa"])
                if lvl850 and not math.isnan(lvl850["temp_c"])
                else math.nan
            )

            record = {
                "station_id": station_meta["station_id"],
                "station_name": station_meta["name"],
                "station_lat": station_meta["lat"],
                "station_lon": station_meta["lon"],
                "datetime": sounding_ts,
                "theta_gradient_700_925_K": theta700 - theta925,
                "n2_300_100_s2": _n2_between(lvl300, lvl100) if lvl300 and lvl100 else math.nan,
                "theta_850_K": theta850,
                "relative_humidity_850_pct": lvl850["rh"]
                if lvl850 and not math.isnan(lvl850["rh"])
                else math.nan,
                "height_925_m": lvl925["gph"]
                if lvl925 and not math.isnan(lvl925["gph"])
                else math.nan,
                "height_diff_700_925_m": (
                    lvl700["gph"] - lvl925["gph"]
                    if lvl700
                    and lvl925
                    and not math.isnan(lvl700["gph"])
                    and not math.isnan(lvl925["gph"])
                    else math.nan
                ),
            }
            records.append(record)
    df = pd.DataFrame.from_records(records, columns=SOUNDING_COLUMNS)
    df = df.dropna(subset=["theta_gradient_700_925_K"])
    return df


def compute_station_monthly_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month"] = df["datetime"].dt.to_period("M")
    agg = (
        df.groupby(["station_id", "station_name", "station_lat", "station_lon", "month"])
        .agg(
            theta_gradient_med=("theta_gradient_700_925_K", "median"),
            theta_gradient_iqr=("theta_gradient_700_925_K", lambda s: s.quantile(0.75) - s.quantile(0.25)),
            n2_300_100_med=("n2_300_100_s2", "median"),
            rh_850_med=("relative_humidity_850_pct", "median"),
            height_diff_med=("height_diff_700_925_m", "median"),
            soundings=("theta_gradient_700_925_K", "count"),
        )
        .reset_index()
    )
    agg["month"] = agg["month"].astype(str)
    return agg


def read_mixed_layer_heights(path: Path, first: str = "2010-07", last: str = "2025-10") -> pd.DataFrame:
    """Parcel-method mixed-layer height (m above the surface) per sounding from an IGRA2 derived file.

    Columns follow igra2-derived-format.txt (header: YEAR 14-17, MONTH 19-20, HOUR 25-26, NUMLEV 32-36,
    MIXHGT 68-73; data: PTEMP 41-47, surface level first; missing -99999). IGRA leaves MIXHGT
    missing when no surface parcel rises; where potential temperature increases from the surface
    to the next level (a surface-based stable layer) the mixed-layer depth is set to 0 m, otherwise
    it stays missing.
    """
    rows = []
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        header = lines[i]
        numlev = int(header[31:36])
        levels = lines[i + 1:i + 1 + numlev]
        i += 1 + numlev
        month = f"{int(header[13:17]):04d}-{int(header[18:20]):02d}"
        hour = int(header[24:26])
        if not (first <= month <= last) or hour not in (0, 12):
            continue
        mix = int(header[67:73])
        if mix == -99999:
            theta = [int(level[40:47]) for level in levels if int(level[40:47]) != -99999]
            mix = 0 if len(theta) >= 2 and theta[1] > theta[0] else None
        rows.append({"month": month, "hour": hour, "mixed_layer_agl_m": np.nan if mix is None else float(mix)})
    return pd.DataFrame(rows, columns=["month", "hour", "mixed_layer_agl_m"])


def radiosonde_mixed_layer_monthly(inventory: pd.DataFrame) -> pd.DataFrame:
    """Regional monthly radiosonde boundary-layer top above sea level from the index stations.

    Station-month medians at 00 and 12 UTC; the main value is their mean (both hours required),
    the 12 UTC (local late afternoon) median is a sensitivity. Tops above sea level add the station
    elevation, and the regional value is the median across stations, as for the stability index.
    """
    used = inventory[inventory["used_in_stability_analysis"]]
    frames = []
    for meta in used.to_dict("records"):
        path = DERIVED_DIR / f"{meta['station_id']}-drvd.txt"
        if not path.exists():
            raise FileNotFoundError(f"Run download_igra_regional_stations.py; missing {path.name}")
        by_hour = read_mixed_layer_heights(path).groupby(["month", "hour"])["mixed_layer_agl_m"].median().unstack("hour")
        station = pd.DataFrame(index=by_hour.index)
        station["mixed_layer_agl_m"] = by_hour.reindex(columns=[0, 12]).mean(axis=1, skipna=False)
        station["mixed_layer_agl_m_12utc"] = by_hour.get(12)
        elevation_km = float(meta["elevation_m"]) / 1000.0
        station["bl_top_amsl_km"] = elevation_km + station["mixed_layer_agl_m"] / 1000.0
        station["bl_top_amsl_km_12utc"] = elevation_km + station["mixed_layer_agl_m_12utc"] / 1000.0
        frames.append(station.reset_index())
    stations = pd.concat(frames, ignore_index=True)
    return stations.groupby("month").agg(
        radiosonde_mixed_layer_agl_m=("mixed_layer_agl_m", "median"),
        radiosonde_mixed_layer_agl_m_12utc=("mixed_layer_agl_m_12utc", "median"),
        radiosonde_bl_top_amsl_km=("bl_top_amsl_km", "median"),
        radiosonde_bl_top_amsl_km_12utc=("bl_top_amsl_km_12utc", "median"),
        radiosonde_bl_stations=("bl_top_amsl_km", "count"),
    ).reset_index()


def radiosonde_mixed_layer_screening(inventory: pd.DataFrame, era5_blh: pd.Series) -> pd.DataFrame:
    """Screen IGRA2 parcel-method mixed-layer heights at the index stations as a boundary-layer reference.

    Per station: share of 00/12 UTC soundings with a zero-depth (surface-based stable) mixed layer,
    months with both 00 and 12 UTC medians, the July 12 UTC (late-afternoon local) median, and the
    correlation of the 12 UTC calendar-month climatology with the domain-mean ERA5 BLH climatology.
    era5_blh is indexed by calendar month (1-12).
    """
    rows = []
    used = inventory[inventory["used_in_stability_analysis"]]
    for meta in used.to_dict("records"):
        path = DERIVED_DIR / f"{meta['station_id']}-drvd.txt"
        if not path.exists():
            raise FileNotFoundError(f"Run download_igra_regional_stations.py; missing {path.name}")
        soundings = read_mixed_layer_heights(path)
        by_hour = soundings.groupby(["month", "hour"])["mixed_layer_agl_m"].median().unstack("hour")
        both = by_hour.reindex(columns=[0, 12]).notna().all(axis=1).sum()
        noon = by_hour.get(12, pd.Series(dtype=float)).rename("value").reset_index()
        noon["calendar_month"] = noon["month"].str[5:7].astype(int)
        climatology = noon.groupby("calendar_month")["value"].median()
        rows.append({
            "station_id": meta["station_id"], "name": meta["name"], "soundings_00_12utc": int(len(soundings)),
            "zero_depth_share": float((soundings["mixed_layer_agl_m"] == 0).mean()),
            "missing_share": float(soundings["mixed_layer_agl_m"].isna().mean()),
            # Of the soundings without an IGRA MIXHGT, the share with potential temperature rising from
            # the surface (set to zero depth) rather than left missing.
            "undefined_resolved_as_zero_share": float((soundings["mixed_layer_agl_m"] == 0).sum()
                                                      / max(1, (soundings["mixed_layer_agl_m"] == 0).sum()
                                                            + soundings["mixed_layer_agl_m"].isna().sum())),
            "months_with_00_and_12utc": int(both),
            "july_12utc_median_m": float(climatology.get(7, np.nan)),
            "seasonal_r_12utc_vs_era5_domain_blh": float(climatology.corr(era5_blh.reindex(climatology.index))),
        })
    return pd.DataFrame(rows)


def compute_regional_monthly_metrics(station_monthly: pd.DataFrame) -> pd.DataFrame:
    agg = (
        station_monthly.groupby("month")
        .agg(
            theta_gradient_med=("theta_gradient_med", "median"),
            theta_gradient_iqr=("theta_gradient_iqr", "median"),
            n2_300_100_med=("n2_300_100_med", "median"),
            rh_850_med=("rh_850_med", "median"),
            height_diff_med=("height_diff_med", "median"),
            soundings=("soundings", "sum"),
            stations=("station_id", "nunique"),
        )
        .reset_index()
    )
    return agg


def extended_igra_network(first_year: int = 2010) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Every IGRA2 station inside the domain with records after first_year, same 700/925 hPa rule.

    Sensitivity only: the primary index uses the nine-station candidate list (IGRA_STATION_IDS).
    """
    stations = read_igra_station_list(CURRENT_STATION_LIST_FILE)
    inside = stations.apply(lambda row: _in_central_asia(row["lat"], row["lon"]), axis=1)
    candidates = stations[inside & stations["last_year"].ge(first_year)].copy()
    candidates["data_file"] = candidates["station_id"].map(lambda sid: f"Data/igra/stations/{sid}-data.txt")
    missing = [sid for sid, path in zip(candidates["station_id"], candidates["data_file"]) if not (BASE_DIR / path).exists()]
    if missing:
        raise FileNotFoundError(f"Run download_igra_regional_stations.py; missing {missing}")
    frames = [parse_igra_soundings(BASE_DIR / meta["data_file"], meta) for meta in candidates.to_dict("records")]
    station_monthly = compute_station_monthly_metrics(pd.concat([f for f in frames if not f.empty], ignore_index=True))
    regional = compute_regional_monthly_metrics(station_monthly)
    months = station_monthly.query("month >= '2010-07' and month <= '2025-10'").groupby("station_id")["month"].nunique()
    candidates["stability_months_2010_07_2025_10"] = candidates["station_id"].map(months).fillna(0).astype(int)
    candidates["in_published_index"] = candidates["station_id"].isin(IGRA_STATION_IDS) & candidates["stability_months_2010_07_2025_10"].gt(0)
    return candidates, station_monthly, regional


def compute_station_seasonal_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    def season_label(ts: pd.Timestamp) -> str:
        month = ts.month
        if month in (12, 1, 2):
            season = "DJF"
            year = ts.year if month != 12 else ts.year + 1
        elif month in (3, 4, 5):
            season = "MAM"
            year = ts.year
        elif month in (6, 7, 8):
            season = "JJA"
            year = ts.year
        else:
            season = "SON"
            year = ts.year
        return f"{year}-{season}"

    df["season"] = df["datetime"].apply(season_label)
    agg = (
        df.groupby(["station_id", "station_name", "season"])
        .agg(
            theta_gradient_med=("theta_gradient_700_925_K", "median"),
            theta_gradient_iqr=("theta_gradient_700_925_K", lambda s: s.quantile(0.75) - s.quantile(0.25)),
            n2_300_100_med=("n2_300_100_s2", "median"),
            rh_850_med=("relative_humidity_850_pct", "median"),
            height_diff_med=("height_diff_700_925_m", "median"),
            soundings=("theta_gradient_700_925_K", "count"),
        )
        .reset_index()
    )
    return agg


def read_aeronet_monthly(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        skiprows=6,
        na_values=["-999.000000"],
    )
    df = df[df["Month"].astype(str).str.contains("-")]
    df["month"] = pd.to_datetime(df["Month"], format="%Y-%b").dt.to_period("M")
    df = df.rename(columns={"440-870_Angstrom_Exponent": "AE_440_870"})
    keep_cols = [
        "month",
        "AOD_500nm",
        "AOD_870nm",
        "AE_440_870",
        "NUM_DAYS[AOD_500nm]",
    ]
    return df[keep_cols]


def read_sda_monthly(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=6, na_values=["-999.000000"])
    df = df[df["Month"].astype(str).str.contains("-")]
    df["month"] = pd.to_datetime(df["Month"], format="%Y-%b").dt.to_period("M")
    keep_cols = [
        "month",
        "Total_AOD_500nm[tau_a]",
        "Fine_Mode_AOD_500nm[tau_f]",
        "Coarse_Mode_AOD_500nm[tau_c]",
        "FineModeFraction_500nm[eta]",
    ]
    keep_cols.extend(
        column
        for column in ["Latitude(degrees)", "Longitude(degrees)", "Elevation(meters)"]
        if column in df.columns
    )
    return df[keep_cols]


def _site_from_aod_path(path: Path) -> str:
    return path.name.replace("19930101_20251101_", "").replace(".lev20", "")


def aeronet_site_pairs() -> list[tuple[str, Path, Path]]:
    pairs = []
    for aod_path in sorted(AOD_DIR.glob("19930101_20251101_*.lev20")):
        site = _site_from_aod_path(aod_path)
        sda_path = SDA_DIR / f"19930101_20251101_{site}.ONEILL_lev20"
        if sda_path.exists():
            pairs.append((site, aod_path, sda_path))
    return pairs


def read_aeronet_site_monthly(site: str, aod_path: Path, sda_path: Path) -> pd.DataFrame:
    aod_monthly = read_aeronet_monthly(aod_path)
    sda_monthly = read_sda_monthly(sda_path)
    out = (
        aod_monthly.merge(sda_monthly, on="month", how="inner")
        .sort_values("month")
        .rename(columns={"NUM_DAYS[AOD_500nm]": "obs_days"})
    )
    out["site"] = site
    out["aod_file"] = str(aod_path.relative_to(BASE_DIR))
    out["sda_file"] = str(sda_path.relative_to(BASE_DIR))
    out["month"] = out["month"].astype(str)
    return out


def aeronet_network_survey(window=("2010-07", "2025-10"), box=((30.0, 55.0), (45.0, 100.0))) -> pd.DataFrame:
    """Level 2.0 SDA monthly coverage of every AERONET site in the full network archive.

    Reads each site file directly from SDA_Level20_Monthly_V3.tar.gz (all sites, version of
    2025-11-01) and keeps sites inside a box wider than the study domain; a valid month has a
    Level 2.0 fine-mode fraction, as in aeronet_site_coverage.
    """
    import io
    import tarfile
    rows = []
    with tarfile.open(DATA_DIR / "aeronet" / "SDA_Level20_Monthly_V3.tar.gz") as archive:
        for member in archive.getmembers():
            if not member.name.endswith(".ONEILL_lev20"):
                continue
            # Some site headers are Latin-1 encoded.
            frame = read_sda_monthly(io.StringIO(archive.extractfile(member).read().decode("latin-1")))
            lat = frame["Latitude(degrees)"].median()
            lon = frame["Longitude(degrees)"].median()
            if not (box[0][0] <= lat <= box[0][1] and box[1][0] <= lon <= box[1][1]):
                continue
            month = frame["month"].astype(str)
            valid = frame["FineModeFraction_500nm[eta]"].notna()
            in_window = valid & month.between(*window)
            rows.append({"site": member.name.rsplit("/", 1)[-1].replace("19930101_20251101_", "").replace(".ONEILL_lev20", ""),
                         "latitude": lat, "longitude": lon, "elevation_m": frame["Elevation(meters)"].median(),
                         "in_study_domain": bool(35.0 <= lat <= 50.0 and 55.0 <= lon <= 90.0),
                         "valid_sda_months_all": int(valid.sum()),
                         "valid_sda_months_study_window": int(in_window.sum()),
                         "first_month_study_window": month[in_window].min() if in_window.any() else None,
                         "last_month_study_window": month[in_window].max() if in_window.any() else None})
    return pd.DataFrame(rows).sort_values(["in_study_domain", "valid_sda_months_study_window"], ascending=False)


def aeronet_site_coverage(site_monthly: pd.DataFrame) -> pd.DataFrame:
    valid = site_monthly.dropna(subset=["FineModeFraction_500nm[eta]"]).copy()
    coverage = (
        valid.groupby("site")
        .agg(
            valid_sda_months=("month", "nunique"),
            first_month=("month", "min"),
            last_month=("month", "max"),
            latitude=("Latitude(degrees)", "median"),
            longitude=("Longitude(degrees)", "median"),
            elevation_m=("Elevation(meters)", "median"),
        )
        .reset_index()
        .sort_values("valid_sda_months", ascending=False)
    )
    return coverage


def aeronet_regional_monthly(site_monthly: pd.DataFrame) -> pd.DataFrame:
    valid = site_monthly[site_monthly["month"].ge("2010-01")].dropna(
        subset=["FineModeFraction_500nm[eta]"]
    )
    out = (
        valid.groupby("month")
        .agg(
            aeronet_regional_total_aod_500=("Total_AOD_500nm[tau_a]", "median"),
            aeronet_regional_fine_aod_500=("Fine_Mode_AOD_500nm[tau_f]", "median"),
            aeronet_regional_coarse_aod_500=("Coarse_Mode_AOD_500nm[tau_c]", "median"),
            aeronet_regional_fine_fraction=("FineModeFraction_500nm[eta]", "median"),
            aeronet_site_count=("site", "nunique"),
        )
        .reset_index()
    )
    return out


def aeronet_site_seasonal_metrics(site_monthly: pd.DataFrame) -> pd.DataFrame:
    valid = site_monthly[site_monthly["month"].ge("2010-01")].dropna(
        subset=["FineModeFraction_500nm[eta]"]
    ).copy()
    dt = pd.to_datetime(valid["month"])
    valid["season"] = np.select(
        [dt.dt.month.isin([12, 1, 2]), dt.dt.month.isin([3, 4, 5]), dt.dt.month.isin([6, 7, 8])],
        ["DJF", "MAM", "JJA"],
        default="SON",
    )
    return (
        valid.groupby(["site", "season"])
        .agg(
            valid_sda_months=("month", "nunique"),
            mean_total_aod_500=("Total_AOD_500nm[tau_a]", "mean"),
            mean_fine_aod_500=("Fine_Mode_AOD_500nm[tau_f]", "mean"),
            mean_coarse_aod_500=("Coarse_Mode_AOD_500nm[tau_c]", "mean"),
            mean_fine_fraction=("FineModeFraction_500nm[eta]", "mean"),
        )
        .reset_index()
        .sort_values(["site", "season"])
    )


def main():
    stations = _fill_missing_elevations(
        read_igra_station_list(CURRENT_STATION_LIST_FILE),
        read_igra_station_list(STATION_LIST_FILE),
    )
    inventory = _station_inventory(stations)
    inventory.to_csv(TABLE_DIR / "ingest" / "igra_station_inventory.csv", index=False)
    available = inventory[inventory["file_available"] & inventory["in_central_asia"]]
    if available.empty:
        missing = ", ".join(index_station_ids())
        raise FileNotFoundError(f"No regional IGRA files found. Download one or more station files: {missing}")

    station_frames = []
    for station_meta in available.to_dict("records"):
        station_path = BASE_DIR / station_meta["data_file"]
        station_frame = parse_igra_soundings(station_path, station_meta)
        if not station_frame.empty:
            station_frames.append(station_frame)
    if not station_frames:
        raise ValueError("Regional IGRA files were present, but none contained valid 700/925 hPa stability pairs.")
    igra_df = pd.concat(station_frames, ignore_index=True)
    station_monthly = compute_station_monthly_metrics(igra_df)
    station_seasonal = compute_station_seasonal_metrics(igra_df)
    igra_monthly = compute_regional_monthly_metrics(station_monthly)
    igra_seasonal = compute_regional_monthly_metrics(station_seasonal.rename(columns={"season": "month"})).rename(columns={"month": "season"})

    coverage = station_monthly.groupby("station_id").size().rename("stability_months").reset_index()
    inventory = inventory.merge(coverage, on="station_id", how="left")
    inventory["stability_months"] = inventory["stability_months"].fillna(0).astype(int)
    inventory["used_in_stability_analysis"] = inventory["stability_months"] > 0
    inventory.to_csv(TABLE_DIR / "ingest" / "igra_station_inventory.csv", index=False)

    station_monthly.to_csv(TABLE_DIR / "ingest" / "igra_station_monthly_metrics.csv", index=False)
    if os.environ.get("IGRA_INDEX_NETWORK", "primary") != "extended":
        # Screening of radiosonde mixed-layer heights as a boundary-layer reference (index stations only).
        era5 = pd.read_csv(TABLE_DIR / "validation" / "reanalysis_validation_monthly.csv", usecols=["month", "era5_blh_m"])
        era5_blh = era5.groupby(era5["month"].str[5:7].astype(int))["era5_blh_m"].mean()
        screening = radiosonde_mixed_layer_screening(inventory, era5_blh)
        regional = radiosonde_mixed_layer_monthly(inventory)
        regional.to_csv(TABLE_DIR / "ingest" / "igra_mixed_layer_monthly.csv", index=False)
        # Regional series against ERA5: calendar-month climatology and calendar-month anomalies.
        joined = regional.merge(era5, on="month")
        joined = joined[(joined["month"] >= "2010-07") & (joined["month"] <= "2025-10")].copy()
        joined["calendar_month"] = joined["month"].str[5:7].astype(int)
        row = {"station_id": "regional", "name": "median of index stations",
               "months_with_00_and_12utc": int(joined["radiosonde_mixed_layer_agl_m"].notna().sum())}
        for column, tag in (("radiosonde_mixed_layer_agl_m", ""), ("radiosonde_mixed_layer_agl_m_12utc", "_12utc")):
            climatology = joined.groupby("calendar_month")[[column, "era5_blh_m"]].mean()
            anomalies = joined[[column, "era5_blh_m"]] - joined.groupby("calendar_month")[[column, "era5_blh_m"]].transform("mean")
            row[f"regional_seasonal_r{tag}_vs_era5_domain_blh"] = float(climatology[column].corr(climatology["era5_blh_m"]))
            row[f"regional_anomaly_r{tag}_vs_era5_domain_blh"] = float(anomalies[column].corr(anomalies["era5_blh_m"]))
        pd.concat([screening, pd.DataFrame([row])], ignore_index=True).to_csv(
            TABLE_DIR / "ingest" / "igra_mixed_layer_screening.csv", index=False)
    extended_inventory, extended_station_monthly, extended_monthly = extended_igra_network()
    extended_inventory.to_csv(TABLE_DIR / "ingest" / "igra_extended_station_inventory.csv", index=False)
    extended_station_monthly.to_csv(TABLE_DIR / "ingest" / "igra_extended_station_monthly_metrics.csv", index=False)
    extended_monthly.to_csv(TABLE_DIR / "ingest" / "igra_extended_monthly_metrics.csv", index=False)
    station_seasonal.to_csv(TABLE_DIR / "ingest" / "igra_station_seasonal_metrics.csv", index=False)
    igra_monthly.to_csv(TABLE_DIR / "ingest" / "igra_monthly_metrics.csv", index=False)
    igra_seasonal.to_csv(TABLE_DIR / "ingest" / "igra_seasonal_metrics.csv", index=False)

    site_frames = [read_aeronet_site_monthly(site, aod_path, sda_path) for site, aod_path, sda_path in aeronet_site_pairs()]
    if not site_frames:
        raise FileNotFoundError("No paired AERONET AOD/SDA files found.")
    site_monthly = pd.concat(site_frames, ignore_index=True)
    site_monthly.to_csv(TABLE_DIR / "ingest" / "aeronet_site_monthly_metrics.csv", index=False)
    coverage = aeronet_site_coverage(site_monthly[site_monthly["month"].ge("2010-01")])
    coverage.to_csv(TABLE_DIR / "ingest" / "aeronet_site_coverage.csv", index=False)
    aeronet_site_seasonal_metrics(site_monthly).to_csv(TABLE_DIR / "ingest" / "aeronet_site_seasonal_metrics.csv", index=False)
    aeronet_network_survey().to_csv(TABLE_DIR / "ingest" / "aeronet_network_survey.csv", index=False)
    regional_aeronet = aeronet_regional_monthly(site_monthly)
    regional_aeronet.to_csv(TABLE_DIR / "ingest" / "aeronet_regional_monthly_metrics.csv", index=False)

    aerosol_monthly = site_monthly[site_monthly["site"].eq("Dushanbe")].drop(
        columns=["site", "aod_file", "sda_file"], errors="ignore"
    )
    if aerosol_monthly.empty:
        raise FileNotFoundError(f"Required primary AERONET site is missing: {AOD_FILE}")
    aerosol_monthly.to_csv(TABLE_DIR / "ingest" / "aeronet_monthly_metrics.csv", index=False)

    merged = (
        igra_monthly.merge(
            aerosol_monthly,
            on="month",
            how="inner",
        )
        .query("month >= '2010-01'")
        .reset_index(drop=True)
    )
    merged.to_csv(TABLE_DIR / "ingest" / "near_space_monthly_combo.csv", index=False)

    assert coverage["valid_sda_months"].ge(24).sum() >= 2, "need at least two AERONET sites with 24+ valid SDA months"
    assert (TABLE_DIR / "ingest" / "aeronet_regional_monthly_metrics.csv").stat().st_size > 0


if __name__ == "__main__":
    main()

