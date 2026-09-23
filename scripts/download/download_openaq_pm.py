from __future__ import annotations

from pathlib import Path
import time

import matplotlib.pyplot as plt
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "Data" / "openaq"
OUTPUT_DIR = BASE_DIR / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
for _table_group in ("ingest", "validation", "regimes", "impacts", "trajectories"):
    (TABLE_DIR / _table_group).mkdir(parents=True, exist_ok=True)
CHART_DIR = OUTPUT_DIR / "charts"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

OPENAQ_MONTHLY = "https://api.openaq.org/v3/sensors/{sensor_id}/days/monthly"
DATE_FROM = "2010-01-01T00:00:00Z"
DATE_TO = "2025-11-01T00:00:00Z"

SENSORS = [
    {"city": "Dushanbe", "location": "Dushanbe", "country": "TJ", "sensor_id": 25215},
    {"city": "Dushanbe", "location": "US Diplomatic Post: Dushanbe", "country": "TJ", "sensor_id": 30477},
    {"city": "Tashkent", "location": "US Diplomatic Post: Tashkent", "country": "UZ", "sensor_id": 25916},
    {"city": "Almaty", "location": "Almaty", "country": "KZ", "sensor_id": 25903},
    {"city": "Bishkek", "location": "US Diplomatic Post: Bishkek", "country": "KG", "sensor_id": 23972},
    {"city": "Bishkek", "location": "Bishkek", "country": "KG", "sensor_id": 25744},
]

REGIME_COLORS = {
    "Fine-mode stagnation": "#3f6fa6",
    "Coarse dust transport": "#b67a32",
    "Mixed stagnation-dust": "#7b4f9e",
    "Weak/background": "#b9c2c9",
    "Transition": "#5b8f5a",
}


def openaq_key() -> str:
    env_path = BASE_DIR / ".env"
    for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip().lower() == "openaq":
            return value.strip().strip("'\"")
    raise RuntimeError("OpenAQ API key not found in .env")


def get_json(session: requests.Session, url: str, params: dict) -> dict:
    for attempt in range(1, 5):
        response = session.get(url, params=params, timeout=60)
        if response.status_code in {429, 500, 502, 503, 504} and attempt < 4:
            time.sleep(2 * attempt)
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError("unreachable retry loop")


def monthly_sensor_rows(session: requests.Session, sensor: dict) -> list[dict]:
    data = get_json(
        session,
        OPENAQ_MONTHLY.format(sensor_id=sensor["sensor_id"]),
        {"date_from": DATE_FROM, "date_to": DATE_TO, "limit": 1000},
    )
    rows = []
    for item in data.get("results", []):
        start = item["period"]["datetimeFrom"]["local"][:7]
        coverage = item.get("coverage") or {}
        summary = item.get("summary") or {}
        rows.append(
            {
                **sensor,
                "month": start,
                "pm25_ugm3": item.get("value"),
                "pm25_avg_ugm3": summary.get("avg"),
                "pm25_median_ugm3": summary.get("median"),
                "coverage_percent": coverage.get("percentCoverage"),
                "observed_count": coverage.get("observedCount"),
            }
        )
    return rows


def add_anomalies(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["calendar_month"] = pd.to_datetime(out["month"]).dt.month
    out["pm25_anom_ugm3"] = out["pm25_ugm3"] - out.groupby(["city", "calendar_month"])["pm25_ugm3"].transform("mean")
    return out


def summarize_by_regime(pm: pd.DataFrame) -> pd.DataFrame:
    regimes = pd.read_csv(TABLE_DIR / "regimes" / "aerosol_regime_monthly.csv")[["month", "regime", "season"]]
    joined = add_anomalies(pm).merge(regimes, on="month", how="inner")
    joined.to_csv(TABLE_DIR / "impacts" / "openaq_pm25_regime_monthly.csv", index=False)
    return (
        joined.groupby(["city", "regime"])
        .agg(
            months=("month", "nunique"),
            mean_pm25_ugm3=("pm25_ugm3", "mean"),
            mean_pm25_anom_ugm3=("pm25_anom_ugm3", "mean"),
            median_coverage_percent=("coverage_percent", "median"),
        )
        .reset_index()
        .sort_values(["city", "mean_pm25_anom_ugm3"], ascending=[True, False])
    )


def save_pm_figure(summary: pd.DataFrame) -> None:
    pivot = summary.pivot(index="city", columns="regime", values="mean_pm25_anom_ugm3").fillna(0)
    regimes = [r for r in REGIME_COLORS if r in pivot.columns]
    x = range(len(pivot.index))
    width = 0.15
    fig, ax = plt.subplots(figsize=(7.4, 3.8), dpi=220)
    for i, regime in enumerate(regimes):
        offset = (i - (len(regimes) - 1) / 2) * width
        ax.bar([v + offset for v in x], pivot[regime], width=width, color=REGIME_COLORS[regime], label=regime)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(pivot.index)
    ax.set_ylabel("PM2.5 anomaly (ug m-3)")
    ax.set_title("OpenAQ city PM2.5 anomalies by aerosol regime")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "openaq_pm25_regime_anomalies.png")
    plt.close(fig)


def self_check() -> None:
    raw = pd.read_csv(DATA_DIR / "openaq_pm25_monthly.csv")
    summary = pd.read_csv(TABLE_DIR / "impacts" / "openaq_pm25_regime_summary.csv")
    assert raw["city"].nunique() >= 4
    assert len(raw) >= 200
    assert not summary.empty
    figure = CHART_DIR / "openaq_pm25_regime_anomalies.png"
    assert figure.exists() and figure.stat().st_size > 0


def main() -> None:
    with requests.Session() as session:
        session.headers.update({"X-API-Key": openaq_key()})
        rows: list[dict] = []
        for sensor in SENSORS:
            rows.extend(monthly_sensor_rows(session, sensor))
    raw = pd.DataFrame(rows).sort_values(["city", "sensor_id", "month"])
    raw.to_csv(DATA_DIR / "openaq_pm25_monthly.csv", index=False)

    city_month = (
        raw[raw["coverage_percent"].fillna(0) >= 50]
        .groupby(["city", "country", "month"], as_index=False)
        .agg(
            pm25_ugm3=("pm25_ugm3", "mean"),
            coverage_percent=("coverage_percent", "median"),
            sensor_count=("sensor_id", "nunique"),
        )
    )
    city_month.to_csv(TABLE_DIR / "impacts" / "openaq_pm25_city_monthly.csv", index=False)
    summary = summarize_by_regime(city_month)
    summary.to_csv(TABLE_DIR / "impacts" / "openaq_pm25_regime_summary.csv", index=False)
    save_pm_figure(summary)
    self_check()
    print(pd.read_csv(TABLE_DIR / "impacts" / "openaq_pm25_regime_summary.csv").to_string(index=False))


def write_sensor_locations() -> Path:
    """Latest reported coordinates of each PM2.5 sensor, for the study location map."""
    rows = []
    with requests.Session() as session:
        session.headers.update({"X-API-Key": openaq_key()})
        for sensor in SENSORS:
            result = get_json(session, f"https://api.openaq.org/v3/sensors/{sensor['sensor_id']}", {})["results"][0]
            coordinates = result["latest"]["coordinates"]
            rows.append({**sensor, "latitude": coordinates["latitude"], "longitude": coordinates["longitude"],
                         "retrieved_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")})
    path = DATA_DIR / "openaq_sensor_locations.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


if __name__ == "__main__":
    import sys
    if "--locations" in sys.argv:
        print(write_sensor_locations())
    else:
        main()

