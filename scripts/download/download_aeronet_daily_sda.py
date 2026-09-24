"""Download Dushanbe AERONET Version 3 SDA Level 2.0 daily averages (July 2010 to December 2022).

Uses the public AERONET web service (print_web_data_v3, SDA20=1, AVG=20); no account is needed.
The raw response is saved unmodified to Data/aeronet/SDA/daily/ and a parsed CSV is written beside it.
"""
from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).resolve().parents[2]
OUT_DIR = BASE / "Data" / "aeronet" / "SDA" / "daily"
RAW = OUT_DIR / "Dushanbe_sda20_daily_20100701_20221231.txt"
CSV = OUT_DIR / "Dushanbe_sda20_daily_20100701_20221231.csv"
URL = "https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3"
PARAMS = {"site": "Dushanbe", "year": 2010, "month": 7, "day": 1, "year2": 2022, "month2": 12, "day2": 31,
          "SDA20": 1, "AVG": 20}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r = requests.get(URL, params=PARAMS, timeout=600)
    r.raise_for_status()
    RAW.write_text(r.text, encoding="utf-8")
    lines = [l.replace("<br>", "") for l in r.text.splitlines()]
    start = next(i for i, l in enumerate(lines) if l.startswith("AERONET_Site,"))
    table = pd.read_csv(StringIO("\n".join(l for l in lines[start:] if "," in l)))
    table["date"] = pd.to_datetime(table["Date_(dd:mm:yyyy)"], format="%d:%m:%Y")
    table = table[(table.date >= "2010-07-01") & (table.date <= "2022-12-31")].drop_duplicates("date")
    table.to_csv(CSV, index=False)
    print(f"{len(table)} daily records, {table.date.min().date()} to {table.date.max().date()}")


if __name__ == "__main__":
    main()
