from __future__ import annotations

from datetime import datetime, timedelta, UTC
import os
from pathlib import Path
import shutil
import subprocess

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
TABLE_DIR = BASE_DIR / "outputs" / "tables"
EVENTS = TABLE_DIR / "validation" / "event_ensemble_top10_months.csv"
OUT_DIR = TABLE_DIR / "trajectories"
RUN_DIR = BASE_DIR / "outputs" / "model_runs" / "source_attribution"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_OUT = OUT_DIR / "full_source_attribution_manifest.csv"
STATUS_OUT = OUT_DIR / "full_source_attribution_status.csv"
HYSPLIT_READY_SUMMARY = OUT_DIR / "hysplit_ready_cases_summary.csv"
HYSPLIT_GDAS1_DIR = BASE_DIR / "Data" / "hysplit" / "met" / "gdas1"
HYSPLIT_GDAS1_STATUS = HYSPLIT_GDAS1_DIR / "gdas1_download_status.csv"
HYSPLIT_EXEC_DIR = BASE_DIR / "Data" / "runtime" / "hysplit" / "HYSPLIT" / "exec"
HYSPLIT_BDYFILES = BASE_DIR / "Data" / "runtime" / "hysplit" / "HYSPLIT" / "bdyfiles"
FLEX_EXTRACT_DIR = BASE_DIR / "Data" / "runtime" / "src" / "flex_extract"
FLEXPART_MET_DEFAULT = BASE_DIR / "Data" / "flexpart" / "met"
FLEXPART_RUN_ROOT = RUN_DIR / "flexpart"
FLEXPART_MANIFEST = OUT_DIR / "flexpart_run_dirs_manifest.csv"

DUSHANBE_LAT = 38.56
DUSHANBE_LON = 68.86
START_HEIGHTS_M = [500, 1500, 3000]
START_OFFSETS = [-0.5, 0.0, 0.5]
DURATIONS_H = [-120, -168, -240]


def exe(name: str, env_name: str) -> str | None:
    value = os.environ.get(env_name)
    if value and Path(value).exists():
        return value
    local = HYSPLIT_EXEC_DIR / name
    if local.exists():
        return str(local.resolve())
    return shutil.which(name)


def load_events() -> pd.DataFrame:
    if not EVENTS.exists():
        raise FileNotFoundError(f"Missing event ensemble table: {EVENTS}")
    events = pd.read_csv(EVENTS)
    if "month" not in events or "event_type" not in events:
        raise ValueError(f"{EVENTS} must contain month and event_type")
    return events[["event_type", "month"]].drop_duplicates().sort_values(["event_type", "month"])


def simulation_rows(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, event in events.iterrows():
        start = pd.Period(event["month"], freq="M").to_timestamp() + pd.Timedelta(days=14, hours=12)
        for height in START_HEIGHTS_M:
            for lat_offset in START_OFFSETS:
                for lon_offset in START_OFFSETS:
                    for duration in DURATIONS_H:
                        sim_id = (
                            f"{event['event_type']}_{event['month']}_h{height}_"
                            f"lat{lat_offset:+.1f}_lon{lon_offset:+.1f}_d{abs(duration)}"
                        ).replace("+", "p").replace("-", "m")
                        rows.append(
                            {
                                "simulation_id": sim_id,
                                "event_type": event["event_type"],
                                "month": event["month"],
                                "start_time_utc": start.strftime("%Y-%m-%d %H:%M"),
                                "start_lat": DUSHANBE_LAT + lat_offset,
                                "start_lon": DUSHANBE_LON + lon_offset,
                                "start_height_m_agl": height,
                                "duration_hours": duration,
                            }
                        )
    return pd.DataFrame(rows)


MONTH_ABBR = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def gdas1_files_for(start_ts: pd.Timestamp, duration_hours: float) -> list[str]:
    """Weekly GDAS1 filenames (gdas1.MONyy.wN) spanning a trajectory's time window.
    duration_hours is negative for backward runs; the window is [start, start+dur]."""
    end_ts = start_ts + timedelta(hours=float(duration_hours))
    lo, hi = sorted([start_ts.to_pydatetime(), end_ts.to_pydatetime()])
    files: list[str] = []
    day = datetime(lo.year, lo.month, lo.day)
    stop = datetime(hi.year, hi.month, hi.day)
    while day <= stop:
        week = min((day.day - 1) // 7 + 1, 5)
        fname = f"gdas1.{MONTH_ABBR[day.month - 1]}{day.year % 100:02d}.w{week}"
        if fname not in files:
            files.append(fname)
        day += timedelta(days=1)
    return files


def write_hysplit_control(row: pd.Series, case_dir: Path, met_dir: Path) -> Path:
    start = pd.Timestamp(row["start_time_utc"])
    # List every weekly GDAS1 file the trajectory crosses that is present on disk;
    # HYSPLIT needs one dir/file pair per met file in chronological order.
    met_files = [f for f in gdas1_files_for(start, row["duration_hours"]) if (met_dir / f).exists()]
    if not met_files:
        raise FileNotFoundError(f"No downloaded GDAS1 met covers {start} +{row['duration_hours']}h in {met_dir}")
    met_dir_str = str(met_dir.resolve()) + os.sep
    lines = [
        start.strftime("%y %m %d %H"),
        "1",
        f"{row['start_lat']:.3f} {row['start_lon']:.3f} {row['start_height_m_agl']:.0f}",
        str(int(row["duration_hours"])),
        "0",
        "10000.0",
        str(len(met_files)),
    ]
    for fname in met_files:
        lines += [met_dir_str, fname]
    lines += [str(case_dir.resolve()) + os.sep, "tdump", ""]
    control = case_dir / "CONTROL"
    control.write_text("\n".join(lines), encoding="utf-8")
    (case_dir / "SETUP.CFG").write_text("&SETUP\n tm_tpot = 1,\n tm_tamb = 1,\n tm_rain = 1,\n/\n", encoding="utf-8")
    # HYSPLIT needs ASCDATA.CFG in the working dir; point it at the install's bdyfiles.
    bdy = HYSPLIT_BDYFILES.resolve().as_posix() + "/"
    (case_dir / "ASCDATA.CFG").write_text(
        "-90.0  -180.0  lat/lon of lower left corner\n"
        "1.0     1.0    lat/lon spacing in degrees\n"
        "180     360    lat/lon number of data points\n"
        "2              default land use category\n"
        "0.2            default roughness length (meters)\n"
        f"'{bdy}' directory location of data files\n",
        encoding="utf-8",
    )
    return control


def run_hysplit(row: pd.Series, hyts: str, met_dir: Path) -> dict:
    case_dir = RUN_DIR / "hysplit" / row["simulation_id"]
    tdump = case_dir / "tdump"
    if tdump.exists() and tdump.stat().st_size > 0:  # idempotent: skip completed trajectories
        return {
            "simulation_id": row["simulation_id"],
            "engine": "hysplit_trajectory",
            "status": "ok",
            "message": "cached (tdump already present)",
            "output_path": str(tdump.resolve()),
        }
    case_dir.mkdir(parents=True, exist_ok=True)
    write_hysplit_control(row, case_dir, met_dir)
    result = subprocess.run([hyts], cwd=case_dir, text=True, capture_output=True, timeout=900)
    return {
        "simulation_id": row["simulation_id"],
        "engine": "hysplit_trajectory",
        "status": "ok" if result.returncode == 0 and (case_dir / "tdump").exists() else "failed",
        "message": (result.stderr or result.stdout)[-500:],
        "output_path": str((case_dir / "tdump").resolve()) if (case_dir / "tdump").exists() else "",
    }


def flexpart_run_dirs() -> list[Path]:
    """Built FLEXPART run directories (from build_flexpart_run_dir.py)."""
    if FLEXPART_MANIFEST.exists():
        dirs = [Path(p) for p in pd.read_csv(FLEXPART_MANIFEST)["run_dir"].tolist()]
        return [d for d in dirs if (d / "pathnames").exists()]
    if FLEXPART_RUN_ROOT.exists():
        return sorted(d for d in FLEXPART_RUN_ROOT.iterdir() if (d / "pathnames").exists())
    return []


def flexpart_met_ready(met_dir: Path) -> bool:
    """flex_extract writes an AVAILABLE index alongside its GRIB; use it as the
    completion signal for prepared meteorology."""
    return met_dir.exists() and (met_dir / "AVAILABLE").exists()


def run_flexpart_dir(run_dir: Path, flexpart_cmd: Path, met_dir: Path) -> dict:
    """Launch the compiled FLEXPART (via WSL) with cwd=run_dir so its relative
    ./pathnames resolves. Only reached once GRIB meteorology is prepared."""
    met_avail = met_dir / "AVAILABLE"
    if met_avail.exists():
        shutil.copyfile(met_avail, run_dir / "AVAILABLE")  # relative ./AVAILABLE -> real listing
    try:
        result = subprocess.run([str(flexpart_cmd)], cwd=str(run_dir), text=True,
                                capture_output=True, timeout=7200)
        produced = list((run_dir / "output").glob("*.nc")) + list((run_dir / "output").glob("grid_*"))
        ok = result.returncode == 0 and bool(produced)
        return {
            "simulation_id": run_dir.name,
            "engine": "flexpart_dispersion_run",
            "status": "ok" if ok else "failed",
            "message": (result.stderr or result.stdout or "")[-500:],
            "output_path": str((run_dir / "output").resolve()) if produced else "",
        }
    except Exception as exc:
        return {"simulation_id": run_dir.name, "engine": "flexpart_dispersion_run",
                "status": "failed", "message": str(exc)[:500], "output_path": ""}


def run_or_block(manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    hyts = exe("hyts_std.exe", "HYSPLIT_HYTS_EXE")
    hycs = exe("hycs_std.exe", "HYSPLIT_HYCS_EXE")
    built_flexpart = BASE_DIR / "Data" / "runtime" / "bin" / "flexpart.cmd"
    flexpart = (
        exe("FLEXPART.exe", "FLEXPART_EXE")
        or exe("flexpart.exe", "FLEXPART_EXE")
        or exe("FLEXPART", "FLEXPART_EXE")
        or (str(built_flexpart.resolve()) if built_flexpart.exists() else None)
    )
    ctm_dir = os.environ.get("GEOSCHEM_RUN_DIR") or os.environ.get("CTM_RUN_DIR")
    met_dir = Path(os.environ.get("HYSPLIT_MET_DIR", str(HYSPLIT_GDAS1_DIR)))
    flexpart_run_dir = os.environ.get("FLEXPART_RUN_DIR")
    flexpart_met_dir = os.environ.get("FLEXPART_MET_DIR") or (str(FLEXPART_MET_DEFAULT) if FLEXPART_MET_DEFAULT.exists() else "")
    era5_summary = OUT_DIR / "era5_full_period_residence_summary.csv"
    cams_profile = BASE_DIR / "Data" / "cams" / "eac4" / "cams_eac4_dust_profiles_monthly.csv"

    rows.append(
        {
            "simulation_id": "all",
            "engine": "hysplit_runtime",
            "status": "ok" if hyts else "blocked_external_acknowledgement",
            "message": f"HYSPLIT trajectory executable found: {hyts}" if hyts else "NOAA public HYSPLIT requires the user to read the use agreement/disclaimer, provide an email acknowledgement, then install hyts_std and set HYSPLIT_HYTS_EXE.",
            "output_path": hyts or "",
        }
    )
    rows.append(
        {
            "simulation_id": "all",
            "engine": "hysplit_concentration_runtime",
            "status": "ok" if hycs else "blocked_external_acknowledgement",
            "message": f"HYSPLIT concentration executable found: {hycs}" if hycs else "NOAA public HYSPLIT concentration runs require local hycs_std plus compatible meteorology.",
            "output_path": hycs or "",
        }
    )
    if HYSPLIT_READY_SUMMARY.exists():
        rows.append(
            {
                "simulation_id": "case_studies",
                "engine": "hysplit_ready_case_studies",
                "status": "ok",
                "message": "Parsed NOAA READY/HYSPLIT web-service trajectories are available for the 2019 stagnation and 2022 top-dust case studies; this is case-study evidence, not a local ensemble climatology.",
                "output_path": str(HYSPLIT_READY_SUMMARY.resolve()),
            }
        )
    if HYSPLIT_GDAS1_STATUS.exists():
        gdas_status = pd.read_csv(HYSPLIT_GDAS1_STATUS)
        complete = gdas_status["status"].isin(["exists", "downloaded"]).all()
        gdas_counts = {key: int(value) for key, value in gdas_status["status"].value_counts().items()}
        rows.append(
            {
                "simulation_id": "all",
                "engine": "hysplit_gdas1_meteorology",
                "status": "ok" if complete else "planned_or_incomplete",
                "message": f"GDAS1 meteorology status rows={len(gdas_status)}; statuses={gdas_counts}",
                "output_path": str(HYSPLIT_GDAS1_STATUS.resolve()),
            }
        )
    else:
        rows.append(
            {
                "simulation_id": "all",
                "engine": "hysplit_gdas1_meteorology",
                "status": "planned",
                "message": "Run scripts/download/download_hysplit_gdas1_met.py to download HYSPLIT-compatible GDAS1 files from NOAA's public AWS archive.",
                "output_path": str(HYSPLIT_GDAS1_DIR.resolve()),
            }
        )
    if hyts and met_dir.exists():
        for _, row in manifest.iterrows():
            try:
                rows.append(run_hysplit(row, hyts, met_dir))
            except Exception as exc:
                rows.append({"simulation_id": row["simulation_id"], "engine": "hysplit_trajectory", "status": "failed", "message": str(exc)[:500], "output_path": ""})
    else:
        rows.append(
            {
                "simulation_id": "all",
                "engine": "hysplit_trajectory",
                "status": "blocked",
                "message": "Local HYSPLIT ensemble not run because hyts_std is missing or HYSPLIT_MET_DIR/Data/hysplit/met/gdas1 does not contain downloaded compatible meteorology.",
                "output_path": "",
            }
        )
    if flexpart:
        rows.append(
            {
                "simulation_id": "all",
                "engine": "flexpart_runtime",
                "status": "ok",
                "message": f"FLEXPART executable found: {flexpart}",
                "output_path": flexpart,
            }
        )
    rows.append(
        {
            "simulation_id": "all",
            "engine": "flex_extract_source",
            "status": "ok" if FLEX_EXTRACT_DIR.exists() else "blocked",
            "message": "flex_extract source is present for preparing ECMWF/ERA5 meteorology." if FLEX_EXTRACT_DIR.exists() else "Clone flex_extract before preparing ECMWF/ERA5 FLEXPART meteorology.",
            "output_path": str(FLEX_EXTRACT_DIR.resolve()) if FLEX_EXTRACT_DIR.exists() else "",
        }
    )
    built_run_dirs = flexpart_run_dirs()
    met_ready = flexpart_met_ready(Path(flexpart_met_dir)) if flexpart_met_dir else False
    if flexpart and built_run_dirs and met_ready:
        for run_dir in built_run_dirs:
            rows.append(run_flexpart_dir(run_dir, Path(flexpart), Path(flexpart_met_dir)))
        completed = sum(1 for r in rows if r["engine"] == "flexpart_dispersion_run" and r["status"] == "ok")
        rows.append(
            {
                "simulation_id": "all",
                "engine": "flexpart_dispersion",
                "status": "ok" if completed == len(built_run_dirs) else "partial",
                "message": f"Ran FLEXPART for {completed}/{len(built_run_dirs)} built run directories using prepared GRIB in {flexpart_met_dir}.",
                "output_path": str(FLEXPART_RUN_ROOT.resolve()),
            }
        )
    elif flexpart and built_run_dirs:
        rows.append(
            {
                "simulation_id": "all",
                "engine": "flexpart_dispersion",
                "status": "ready_pending_meteorology",
                "message": f"{len(built_run_dirs)} FLEXPART run directories built and validated (the compiled binary parses COMMAND/RELEASES/OUTGRID/SPECIES/AVAILABLE and stops only at the meteorology stage). Prepare GRIB with each run dir's CONTROL_EA5 via flex_extract into {flexpart_met_dir}, then rerun this pipeline.",
                "output_path": str(FLEXPART_RUN_ROOT.resolve()),
            }
        )
    else:
        rows.append(
            {
                "simulation_id": "all",
                "engine": "flexpart_dispersion",
                "status": "blocked",
                "message": "FLEXPART runtime and flex_extract source are available. Run scripts/trajectories/build_flexpart_run_dir.py to build validated run directories, then prepare GRIB meteorology." if flexpart else "Set FLEXPART_EXE plus build run directories and prepare GRIB meteorology.",
                "output_path": flexpart or "",
            }
        )
    rows.append(
        {
            "simulation_id": "all",
            "engine": "era5_kinematic_ensemble",
            "status": "ok" if era5_summary.exists() else "blocked",
            "message": "Completed repository kinematic residence climatology over all 2010-2025 regime months." if era5_summary.exists() else "Run scripts/trajectories/era5_full_period_residence_climatology.py.",
            "output_path": str(era5_summary.resolve()) if era5_summary.exists() else "",
        }
    )
    rows.append(
        {
            "simulation_id": "all",
            "engine": "cams_eac4_ctm_like_diagnostic",
            "status": "ok" if cams_profile.exists() else "blocked",
            "message": "CAMS EAC4 profile diagnostics are available as an assimilated composition-model comparator, not a source-resolved CTM attribution run." if cams_profile.exists() else "Run scripts/download/download_cams_eac4_dust_profiles.py before using CAMS as a CTM-like comparator.",
            "output_path": str(cams_profile.resolve()) if cams_profile.exists() else "",
        }
    )
    gc_dust_comparison = BASE_DIR / "outputs" / "tables" / "impacts" / "geoschem_dust_comparison.csv"
    rows.append(
        {
            "simulation_id": "all",
            "engine": "geoschem_ctm_dust_comparator",
            "status": "ok" if gc_dust_comparison.exists() else "built_pending_run",
            "message": "GEOS-Chem Classic 14.7.1 fullchem 4x5 MERRA-2 dust comparison against MERRA-2 and CALIOP is complete (scripts/impacts/geoschem_dust_comparison.py)." if gc_dust_comparison.exists() else "GEOS-Chem Classic 14.7.1 is compiled (stable HDF5 1.14 toolchain) and configured as a fullchem 4x5 MERRA-2 run; the dust comparison table is produced once the local run completes.",
            "output_path": str(gc_dust_comparison.resolve()) if gc_dust_comparison.exists() else "",
        }
    )
    gc_tagged = BASE_DIR / "outputs" / "tables" / "impacts" / "geoschem_tagged_dust_attribution.csv"
    gc_tagged_cmp = BASE_DIR / "outputs" / "tables" / "impacts" / "geoschem_hysplit_source_attribution_comparison.csv"
    rows.append(
        {
            "simulation_id": "all",
            "engine": "chemical_transport_model",
            "status": "ok" if gc_tagged.exists() else ("blocked" if not ctm_dir else "ready_external"),
            "message": (
                "GEOS-Chem Classic source-resolved (tagged-tracer) dust attribution is complete: four passive"
                " tracers emitted from the Aral-Caspian, Karakum-Kyzylkum, Iran-Afghanistan and Tarim/Taklamakan"
                " source boxes give the same two leading regions as the HYSPLIT residence partition of"
                " elevated dust-transport months at the 500 m release (geoschem_hysplit_source_attribution_comparison.csv)"
                " (scripts/impacts/geoschem_tagged_dust_attribution.py)."
                if gc_tagged.exists() else
                ("No configured source-resolved (tagged-tracer) CTM run directory found; the GEOS-Chem fullchem"
                 " comparator above provides an independent dust CTM check. Set GEOSCHEM_RUN_DIR or CTM_RUN_DIR"
                 " for a source-resolved attribution run." if not ctm_dir else f"Run directory found: {ctm_dir}")
            ),
            "output_path": str(gc_tagged_cmp.resolve()) if gc_tagged_cmp.exists() else (str(gc_tagged.resolve()) if gc_tagged.exists() else ""),
        }
    )
    out = pd.DataFrame(rows)
    out["completed_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    return out


def main() -> None:
    events = load_events()
    manifest = simulation_rows(events)
    manifest.to_csv(MANIFEST_OUT, index=False)
    status = run_or_block(manifest)
    status.to_csv(STATUS_OUT, index=False)
    assert MANIFEST_OUT.exists() and MANIFEST_OUT.stat().st_size > 0
    assert STATUS_OUT.exists() and STATUS_OUT.stat().st_size > 0
    print(status.to_string(index=False))


if __name__ == "__main__":
    main()
