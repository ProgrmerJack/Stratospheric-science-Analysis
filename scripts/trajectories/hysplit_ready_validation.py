from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data" / "hysplit"
OUTPUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
for _table_group in ("ingest", "validation", "regimes", "impacts", "trajectories"):
    (TABLE_DIR / _table_group).mkdir(parents=True, exist_ok=True)
CHART_DIR = OUTPUT_DIR / "charts"
CASES = [
    {
        "case": "2019_11_case",
        "job": "198725",
        "tdump": DATA_DIR / "2019_11_case" / "tdump.198725.txt",
        "gif": DATA_DIR / "2019_11_case" / "198725_trj001.gif",
        "png": CHART_DIR / "hysplit_ready_2019_11.png",
    },
    {
        "case": "2022_05_top_dust",
        "job": "199489",
        "tdump": DATA_DIR / "2022_05_top_dust" / "tdump.199489.txt",
        "gif": DATA_DIR / "2022_05_top_dust" / "199489_trj001.gif",
        "png": CHART_DIR / "hysplit_ready_2022_05_top_dust.png",
    },
]


def source_region(lat: float, lon: float) -> str:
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


def parse_tdump(path: Path) -> pd.DataFrame:
    rows = []
    diagnostic_names: list[str] = []
    data_started = False
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0].isdigit() and len(parts) > 1 and not parts[1].isdigit():
            diagnostic_names = parts[1:]
            data_started = True
            continue
        if not data_started or len(parts) < 12 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        base = {
            "trajectory": int(parts[0]),
            "grid": int(parts[1]),
            "year": 2000 + int(parts[2]) if int(parts[2]) < 70 else 1900 + int(parts[2]),
            "month": int(parts[3]),
            "day": int(parts[4]),
            "hour": int(parts[5]),
            "minute": int(parts[6]),
            "forecast_hour": int(parts[7]),
            "age_hour": float(parts[8]),
            "lat": float(parts[9]),
            "lon": float(parts[10]),
            "height_m_agl": float(parts[11]),
        }
        for name, value in zip(diagnostic_names, parts[12:]):
            base[name.lower()] = float(value)
        rows.append(base)
    out = pd.DataFrame(rows)
    out["time"] = pd.to_datetime(out[["year", "month", "day", "hour", "minute"]])
    out["source_region"] = [source_region(lat, lon) for lat, lon in zip(out["lat"], out["lon"])]
    return out


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for trajectory, group in frame.groupby("trajectory"):
        start = group.loc[group["age_hour"].idxmax()]
        end = group.loc[group["age_hour"].idxmin()]
        rows.append(
            {
                "trajectory": trajectory,
                "start_height_m_agl": start["height_m_agl"],
                "five_day_back_lat": end["lat"],
                "five_day_back_lon": end["lon"],
                "five_day_back_height_m_agl": end["height_m_agl"],
                "five_day_back_pressure_hPa": end.get("pressure", pd.NA),
                "five_day_back_source_region": end["source_region"],
            }
        )
    return pd.DataFrame(rows).sort_values("start_height_m_agl")


def convert_plot(gif_path: Path, png_path: Path) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    with Image.open(gif_path) as image:
        image.save(png_path)


def self_check(frame: pd.DataFrame, summary: pd.DataFrame, png_path: Path) -> None:
    assert frame["trajectory"].nunique() == 3
    assert frame["age_hour"].min() <= -120
    assert len(summary) == 3
    assert png_path.exists() and png_path.stat().st_size > 0


def main() -> None:
    all_frames = []
    all_summaries = []
    for case in CASES:
        frame = parse_tdump(case["tdump"])
        frame["case"] = case["case"]
        frame["job"] = case["job"]
        summary = summarize(frame)
        summary["case"] = case["case"]
        summary["job"] = case["job"]
        convert_plot(case["gif"], case["png"])
        self_check(frame, summary, case["png"])
        all_frames.append(frame)
        all_summaries.append(summary)

        if case["case"] == "2019_11_case":
            frame.to_csv(TABLE_DIR / "trajectories" / "hysplit_ready_2019_11_endpoints.csv", index=False)
            summary.to_csv(TABLE_DIR / "trajectories" / "hysplit_ready_2019_11_summary.csv", index=False)

    endpoints = pd.concat(all_frames, ignore_index=True)
    summaries = pd.concat(all_summaries, ignore_index=True)
    endpoints.to_csv(TABLE_DIR / "trajectories" / "hysplit_ready_cases_endpoints.csv", index=False)
    summaries.to_csv(TABLE_DIR / "trajectories" / "hysplit_ready_cases_summary.csv", index=False)
    print(summaries.to_string(index=False))


if __name__ == "__main__":
    main()

