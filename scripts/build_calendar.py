"""Build the Korean holiday and 2026 EV discount calendar."""

import csv
import os
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/calendar/calendar.csv"
API = "https://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService/getRestDeInfo"
PERIODS = {
    "spring": ("2026-04-18", "2026-05-31"),
    "autumn": ("2026-09-05", "2026-10-31"),
}


def holidays(year: int, key: str) -> dict[str, str]:
    params = urlencode(dict(serviceKey=key, solYear=year, numOfRows=100, pageNo=1))
    try:
        with urlopen(f"{API}?{params}", timeout=25) as response:
            root = ET.fromstring(response.read())
    except Exception:
        raise RuntimeError(f"KASI request failed for {year}") from None
    items = root.findall(".//item")
    if not items or len(items) != int(root.findtext(".//totalCount", "-1")):
        raise ValueError(f"Incomplete KASI response for {year}")
    names: dict[str, list[str]] = {}
    for item in items:
        if item.findtext("isHoliday") == "Y":
            day = date.fromisoformat(item.findtext("locdate", "")).isoformat()
            names.setdefault(day, []).append(item.findtext("dateName", ""))
    return {d: " / ".join(dict.fromkeys(v)) for d, v in names.items()}


def main() -> None:
    load_dotenv(ROOT / ".env")
    names = {}
    for year in range(2024, 2027):
        names.update(holidays(year, os.environ["HOLIDAY_API_KEY"]))
    rows = []
    day = date(2024, 12, 1)
    while day <= date(2026, 11, 30):
        d = day.isoformat()
        weekend = day.weekday() >= 5
        eligible = weekend or d in names
        candidate = eligible and day.month in (3, 4, 5, 9, 10, 11)
        season = next((s for s, (a, b) in PERIODS.items() if eligible and a <= d <= b), "")
        rows.append(
            [
                d,
                day.weekday(),
                int(weekend),
                int(d in names),
                names.get(d, ""),
                int(candidate),
                int(bool(season)),
                season,
            ]
        )
        day += timedelta(days=1)
    counts = Counter(r[-1] for r in rows)
    print(counts)
    if len(rows) != 730 or counts["spring"] != 17 or counts["autumn"] != 21:
        raise ValueError("Review holiday data and policy dates before overwriting")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            "date weekday is_weekend is_holiday holiday_name is_candidate ".split()
            + ["is_discount_2026", "discount_season"]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
