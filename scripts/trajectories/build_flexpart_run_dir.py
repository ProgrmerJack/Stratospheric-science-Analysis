"""Build validated FLEXPART backward-dispersion run directories for the
Central Asian source-attribution ensemble.

The compiled FLEXPART v11 binary (run through WSL) and the flex_extract source
are already present; the only missing pieces for full dispersion attribution
were (a) a FLEXPART run directory with COMMAND/RELEASES/OUTGRID/options/pathnames
and (b) prepared GRIB meteorology. This script builds (a) completely and emits a
flex_extract CONTROL file plus a runbook for (b), which stays user-gated because
ERA5 model-level retrieval requires one-time Copernicus licence acceptance with
the CDS key already stored in .env.

For each anchor event (top-ranked elevated-dust / mixed-pollution /
near-surface-stagnation month from the event ensemble) it writes a self-contained
FLEXPART run directory that the compiled binary parses without error, failing
only when GRIB meteorology is absent. Drop GRIB into FLEXPART_MET_DIR, list it in
AVAILABLE, and full_source_attribution_pipeline.py runs the dispersion.
"""
from __future__ import annotations

from datetime import datetime, timedelta, UTC
import os
from pathlib import Path
import shutil

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
EVENTS = BASE_DIR / "outputs" / "tables" / "validation" / "event_ensemble_top10_months.csv"
FLEXPART_SRC = BASE_DIR / "Data" / "runtime" / "src" / "flexpart"
TEMPLATE_OPTIONS = FLEXPART_SRC / "options"           # binary-matched v11 option set
RUN_ROOT = BASE_DIR / "outputs" / "model_runs" / "source_attribution" / "flexpart"
MET_DIR = Path(os.environ.get("FLEXPART_MET_DIR", str(BASE_DIR / "Data" / "flexpart" / "met")))
MANIFEST_OUT = BASE_DIR / "outputs" / "tables" / "trajectories" / "flexpart_run_dirs_manifest.csv"

# Dushanbe receptor (matches the trajectory pipeline) and a +/-0.25 deg box.
RECEPTOR_LAT, RECEPTOR_LON = 38.56, 68.86
RECEPTOR_HALF_BOX = 0.25
# Release height bins (m a.g.l.) mirror the HYSPLIT ensemble start heights.
HEIGHT_BINS_M = [(0.0, 500.0), (500.0, 1500.0), (1500.0, 3000.0)]
BACKWARD_DAYS = 10
PARTS_PER_RELEASE = 50000
SPECNUM_AIRTRACER = 24   # SPECIES_AIRTRACER copied to SPECIES_024 (passive footprint tracer)

# Central Asian output/footprint domain: covers Dushanbe plus the Aralkum,
# Karakum, Kyzylkum and Taklamakan dust source regions upwind.
OUT_LON0, OUT_LAT0 = 35.0, 25.0
OUT_LON1, OUT_LAT1 = 100.0, 55.0
OUT_DXY = 0.5
OUT_HEIGHTS = [100.0, 500.0, 1000.0, 3000.0]

# GRIB retrieval domain = output domain + margin so back-trajectories stay inside.
MET_LEFT, MET_LOWER, MET_RIGHT, MET_UPPER = 30.0, 20.0, 105.0, 60.0
MET_GRID = 0.5


def wsl_path(path: Path) -> str:
    """C:/foo -> /mnt/c/foo for the WSL-hosted FLEXPART binary."""
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    rest = resolved.as_posix()[len(resolved.drive):]
    return f"/mnt/{drive}{rest}"


def anchor_events() -> pd.DataFrame:
    if not EVENTS.exists():
        raise FileNotFoundError(f"Missing event ensemble table: {EVENTS}")
    events = pd.read_csv(EVENTS)
    top = events[events["rank_within_event_type"] == 1].copy()
    if top.empty:
        raise ValueError(f"No rank-1 anchor events in {EVENTS}")
    return top[["event_type", "month", "regime", "event_score"]].sort_values("event_type")


def event_window(month: str) -> dict:
    """Backward simulation + release window for an event month (day-15 daytime)."""
    day = pd.Period(month, freq="M").to_timestamp() + pd.Timedelta(days=14)
    rel_start = day + pd.Timedelta(hours=6)
    rel_end = day + pd.Timedelta(hours=18)
    sim_start = rel_start - pd.Timedelta(days=BACKWARD_DAYS)   # earliest (IBDATE)
    return {"rel_start": rel_start, "rel_end": rel_end, "sim_start": sim_start, "sim_end": rel_end}


def write_command(path: Path, win: dict) -> None:
    """Backward (LDIRECT=-1) v11 COMMAND for residence-time footprints."""
    path.write_text(
        "&COMMAND\n"
        " LDIRECT=              -1,\n"
        f" IBDATE=         {win['sim_start'].strftime('%Y%m%d')},\n"
        f" IBTIME=           {win['sim_start'].strftime('%H%M%S')},\n"
        f" IEDATE=         {win['sim_end'].strftime('%Y%m%d')},\n"
        f" IETIME=           {win['sim_end'].strftime('%H%M%S')},\n"
        " LOUTSTEP=          10800,\n"
        " LOUTAVER=          10800,\n"
        " LOUTSAMPLE=          900,\n"
        " LOUTRESTART=          -1,\n"
        " LRECOUTSTEP=       10800,\n"
        " LRECOUTAVER=       10800,\n"
        " LRECOUTSAMPLE=      1200,\n"
        " LSYNCTIME=           900,\n"
        " CTL=          -5.0000000,\n"
        " IFINE=                 4,\n"
        " IOUT=                  1,\n"
        " IPOUT=                 0,\n"
        " LSUBGRID=              1,\n"
        " LCONVECTION=           1,\n"
        " LTURBULENCE=           1,\n"
        " LTURBULENCE_MESO=      0,\n"
        " LAGESPECTRA=           1,\n"
        " IPIN=                  0,\n"
        " IOUTPUTFOREACHRELEASE= 1,\n"
        " IFLUX=                 0,\n"
        " MDOMAINFILL=           0,\n"
        " IND_SOURCE=            1,\n"
        " IND_RECEPTOR=          1,\n"
        " MQUASILAG=             0,\n"
        " NESTED_OUTPUT=         0,\n"
        " LNETCDFOUT=            1,\n"
        " LINIT_COND=            0,\n"
        " SFC_ONLY=              0,\n"
        " CBLFLAG=               0,\n"
        " NXSHIFT=               0,\n"   # 0 for the limited-area extraction; use 359 for global ECMWF
        " MAXTHREADGRID=         1,\n"
        " MAXFILESIZE=       10000,\n"
        " LOGVERTINTERP=         0,\n"
        " LCMOUTPUT=             0,\n"
        " /\n",
        encoding="utf-8",
        newline="\n",
    )


def write_outgrid(path: Path) -> None:
    nx = int(round((OUT_LON1 - OUT_LON0) / OUT_DXY)) + 1
    ny = int(round((OUT_LAT1 - OUT_LAT0) / OUT_DXY)) + 1
    heights = ", ".join(f"{h:.1f}" for h in OUT_HEIGHTS)
    path.write_text(
        "&OUTGRID\n"
        f" OUTLON0=   {OUT_LON0:.2f},\n"
        f" OUTLAT0=   {OUT_LAT0:.2f},\n"
        f" NUMXGRID=  {nx},\n"
        f" NUMYGRID=  {ny},\n"
        f" DXOUT=     {OUT_DXY:.2f},\n"
        f" DYOUT=     {OUT_DXY:.2f},\n"
        f" OUTHEIGHTS= {heights},\n"
        " /\n",
        encoding="utf-8",
        newline="\n",
    )


def write_releases(path: Path, win: dict) -> None:
    lat1, lat2 = RECEPTOR_LAT - RECEPTOR_HALF_BOX, RECEPTOR_LAT + RECEPTOR_HALF_BOX
    lon1, lon2 = RECEPTOR_LON - RECEPTOR_HALF_BOX, RECEPTOR_LON + RECEPTOR_HALF_BOX
    blocks = [
        "&RELEASES_CTRL\n"
        " NSPEC      =           1,\n"
        f" SPECNUM_REL= {SPECNUM_AIRTRACER:>11},\n"
        " /\n"
    ]
    for z1, z2 in HEIGHT_BINS_M:
        blocks.append(
            "&RELEASE\n"
            f" IDATE1  =       {win['rel_start'].strftime('%Y%m%d')},\n"
            f" ITIME1  =         {win['rel_start'].strftime('%H%M%S')},\n"
            f" IDATE2  =       {win['rel_end'].strftime('%Y%m%d')},\n"
            f" ITIME2  =         {win['rel_end'].strftime('%H%M%S')},\n"
            f" LON1    =    {lon1:.3f},\n"
            f" LON2    =    {lon2:.3f},\n"
            f" LAT1    =    {lat1:.3f},\n"
            f" LAT2    =    {lat2:.3f},\n"
            f" Z1      =    {z1:.3f},\n"
            f" Z2      =    {z2:.3f},\n"
            " ZKIND   =              1,\n"
            " MASS    =       1.0000E0,\n"
            f" PARTS   = {PARTS_PER_RELEASE:>11},\n"
            f' COMMENT =    "Dushanbe {z1:.0f}-{z2:.0f} m AGL",\n'
            " /\n"
        )
    path.write_text("".join(blocks), encoding="utf-8", newline="\n")


def write_pathnames(run_dir: Path) -> None:
    # FLEXPART stores each path line in a 120-char buffer (com_mod: path(*)*120),
    # so options/output/AVAILABLE are relative (run with cwd=run_dir) and only the
    # met directory is absolute (well under 120 chars).
    (run_dir / "output").mkdir(exist_ok=True)
    lines = [
        "./options/",
        "./output/",
        wsl_path(MET_DIR) + "/",
        "./AVAILABLE",
        "",
    ]
    (run_dir / "pathnames").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def write_available_template(run_dir: Path, win: dict) -> None:
    """AVAILABLE = exactly 3 header lines (FLEXPART skips 3, then reads
    'YYYYMMDD HHMMSS <6sp>filename' rows). Kept empty until GRIB exists; guidance
    lives in AVAILABLE.README so it cannot corrupt the fixed-format record read."""
    header = (
        "DATE     TIME      FILENAME             SPECIFICATIONS\n"
        "YYYYMMDD HHMMSS\n"
        "________ ______   __________________   __________________\n"
    )
    (run_dir / "AVAILABLE").write_text(header, encoding="utf-8", newline="\n")
    readme = (
        f"GRIB meteorology required from {win['sim_start']:%Y-%m-%d %H:%M} to "
        f"{win['sim_end']:%Y-%m-%d %H:%M} UTC (backward run).\n\n"
        "After flex_extract writes GRIB into the met directory, append one row per\n"
        "file to AVAILABLE (keep the 3-line header). Fixed format is:\n"
        "  YYYYMMDD HHMMSS<6 spaces>FILENAME<spaces>ON DISC\n"
        "Example:\n"
        "  20230605 060000      EA23060506           ON DISC\n"
    )
    (run_dir / "AVAILABLE.README").write_text(readme, encoding="utf-8", newline="\n")


def write_species(options_dir: Path) -> None:
    """Copy named library species to the numbered slots FLEXPART reads by index."""
    species_dir = options_dir / "SPECIES"
    mapping = {
        "SPECIES_AIRTRACER": f"SPECIES_{SPECNUM_AIRTRACER:03d}",
        "SPECIES_DUST-FINE": "SPECIES_001",
        "SPECIES_DUST-COARSE": "SPECIES_002",
    }
    for named, numbered in mapping.items():
        src = species_dir / named
        if src.exists():
            shutil.copyfile(src, species_dir / numbered)


def write_flex_extract_control(run_dir: Path, win: dict) -> None:
    """flex_extract CONTROL for model-level ERA5 over the met domain + window."""
    control = (
        f"START_DATE {win['sim_start'].strftime('%Y%m%d')}\n"
        f"END_DATE {win['sim_end'].strftime('%Y%m%d')}\n"
        "DTIME 3\n"
        "TYPE AN AN AN AN AN AN AN AN\n"
        "TIME 00 03 06 09 12 15 18 21\n"
        "STEP 00 00 00 00 00 00 00 00\n"
        "ACCTYPE FC\n"
        "ACCTIME 06/18\n"
        "ACCMAXSTEP 12\n"
        "CLASS EA\n"
        "STREAM OPER\n"
        f"GRID {MET_GRID}\n"
        f"LEFT {MET_LEFT}\n"
        f"LOWER {MET_LOWER}\n"
        f"UPPER {MET_UPPER}\n"
        f"RIGHT {MET_RIGHT}\n"
        "LEVELIST 1/to/137\n"
        "RESOL 399\n"
        "ETA 1\n"
        "FORMAT GRIB2\n"
        "PREFIX EA\n"
        "CWC 1\n"
        "# Public CDS access: accept the ERA5-complete licence once, then run\n"
        "#   flex_extract --controlfile CONTROL_EA5 --start_date ... --public 1\n"
    )
    (run_dir / "CONTROL_EA5").write_text(control, encoding="utf-8", newline="\n")


def build_run_dir(event: pd.Series) -> dict:
    event_id = f"{event['event_type']}_{event['month']}"
    win = event_window(event["month"])
    run_dir = RUN_ROOT / event_id
    options_dir = run_dir / "options"
    if options_dir.exists():
        shutil.rmtree(options_dir)
    shutil.copytree(TEMPLATE_OPTIONS, options_dir)   # binary-matched base set
    write_command(options_dir / "COMMAND", win)
    write_outgrid(options_dir / "OUTGRID")
    write_releases(options_dir / "RELEASES", win)
    write_species(options_dir)
    write_pathnames(run_dir)
    write_available_template(run_dir, win)
    write_flex_extract_control(run_dir, win)
    return {
        "event_id": event_id,
        "event_type": event["event_type"],
        "month": event["month"],
        "regime": event["regime"],
        "run_dir": str(run_dir),
        "run_dir_wsl": wsl_path(run_dir),
        "pathnames_wsl": wsl_path(run_dir / "pathnames"),
        "sim_start_utc": win["sim_start"].strftime("%Y-%m-%d %H:%M"),
        "sim_end_utc": win["sim_end"].strftime("%Y-%m-%d %H:%M"),
        "backward_days": BACKWARD_DAYS,
        "n_releases": len(HEIGHT_BINS_M),
        "specnum_rel": SPECNUM_AIRTRACER,
    }


def selfcheck(run_dirs: list[dict]) -> None:
    required = ["pathnames", "AVAILABLE", "CONTROL_EA5",
                "options/COMMAND", "options/OUTGRID", "options/RELEASES",
                f"options/SPECIES/SPECIES_{SPECNUM_AIRTRACER:03d}",
                "options/IGBP_int1.dat", "output"]
    for row in run_dirs:
        run_dir = Path(row["run_dir"])
        for rel in required:
            assert (run_dir / rel).exists(), f"missing {rel} in {run_dir}"
        cmd = (run_dir / "options" / "COMMAND").read_text(encoding="utf-8")
        assert "LDIRECT=              -1" in cmd, f"COMMAND not backward in {run_dir}"
        rel = (run_dir / "options" / "RELEASES").read_text(encoding="utf-8")
        assert rel.count("&RELEASE\n") == len(HEIGHT_BINS_M), f"release count wrong in {run_dir}"


def main() -> None:
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    MET_DIR.mkdir(parents=True, exist_ok=True)
    events = anchor_events()
    rows = [build_run_dir(event) for _, event in events.iterrows()]
    selfcheck(rows)
    manifest = pd.DataFrame(rows)
    manifest["built_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(MANIFEST_OUT, index=False)
    print(manifest.to_string(index=False))
    print(f"\nBuilt {len(rows)} FLEXPART run directories under {RUN_ROOT}")
    print(f"Meteorology directory (drop GRIB here): {MET_DIR}")
    print("Next: prepare GRIB with flex_extract (CONTROL_EA5 in each run dir), then run")
    print("  py -3 -X utf8 scripts/trajectories/full_source_attribution_pipeline.py")


if __name__ == "__main__":
    main()
