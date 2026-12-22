"""전력거래소 15132422와 팀의 730일 추정표 대조. Python 3.12 표준 라이브러리만 사용."""

import csv
import hashlib
import zipfile
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
CUTOFF = "2026-06-30"
type Event = tuple[str, list[str]]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(name: str, rows: list[dict[str, str | int]]) -> None:
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_source(version: str, fuel: str) -> dict[str, Event]:
    with zipfile.ZipFile(SOURCE / f"kpx-{version}.zip", metadata_encoding="cp949") as archive:
        names = [n for n in archive.namelist() if n.startswith("육지 " + fuel)]
        assert len(names) == 1
        raw = archive.read(names[0])
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp949")
    rows = [r for r in csv.reader(text.splitlines()) if r and r[0]]
    assert rows[0][3:] == [f"{i}시" for i in range(1, 25)]
    data = {}
    for r in rows[1:]:
        day = date.fromisoformat(r[0]).isoformat()
        if day < "2024-01-01":
            continue
        flags = [c.strip() for c in r[3:]]
        assert day not in data and day <= CUTOFF
        assert len(flags) == 24 and set(flags) <= {"출력제어", "0", ""}
        assert "출력제어" in flags
        data[day] = (r[1].strip(), flags)
    return data


def codes(row: Event | None, tag: str) -> str:
    return " ".join(str(i) for i, v in enumerate(row[1], 1) if v == tag) if row else ""


def build() -> None:
    for row in read_csv(SOURCE / "sources.csv"):
        assert hashlib.sha256((SOURCE / row["file"]).read_bytes()).hexdigest() == row["sha256"]
    solar = load_source("20260930", "태양광")
    wind = load_source("20260930", "풍력")
    for v in ("20241231", "20250331", "20251231"):
        earlier = load_source(v, "태양광")
        assert {d: vals[1] for d, vals in earlier.items()} == {
            d: vals[1] for d, vals in solar.items() if d.replace("-", "") <= v
        }
    old = {r["date"]: r for r in read_csv(SOURCE / "solar_curtailment_labels.csv")}
    cal = {r["date"]: r for r in read_csv(SOURCE / "calendar.csv")}
    assert len(old) == 730 and old.keys() == cal.keys()
    days: list[dict[str, str | int]] = []
    d = date(2024, 1, 1)
    while d <= date(2026, 11, 30):
        day = d.isoformat()
        s, w = solar.get(day), wind.get(day)
        covered = day <= CUTOFF
        known = day in old
        if not covered:
            result = "pending"
        elif not known:
            result = "outside_prior_period"
        elif s and old[day]["solar_label"] == "1":
            result = "confirmed_solar"
        elif s:
            result = "missed_solar"
        elif old[day]["solar_label"] == "1":
            result = "not_in_solar"
        elif old[day]["status"] == "excluded_96mw":
            result = "exclusion_supported"
        else:
            result = "no_solar"
        # 1시를 00~01시로 해석할 경우. 일별 태양광 라벨과 분리한다.
        cells = s[1][11:14] if s else []
        window = int("출력제어" in cells) if covered else ""
        if not window and "" in cells:
            window = ""
        days.append(
            dict(
                date=day,
                solar_day=int(bool(s)) if covered else "",
                wind_day=int(bool(w)) if covered else "",
                solar_11_14_end_hour_assumption=window,
                source_coverage="through_2026H1" if covered else "pending",
                prior_status=old.get(day, {}).get("status", ""),
                comparison=result,
                discount_season=cal.get(day, {}).get("discount_season", ""),
                solar_regions=s[0] if s else "",
                wind_regions=w[0] if w else "",
                solar_hours_raw=codes(s, "출력제어"),
                wind_hours_raw=codes(w, "출력제어"),
                solar_empty_raw=codes(s, ""),
                wind_empty_raw=codes(w, ""),
            )
        )
        d += timedelta(days=1)
    team = [r for r in days if r["date"] in old]
    assert len(solar) == 120 and len(team) == 730
    assert sum(r["solar_day"] == 1 for r in team) == 95
    assert sum(r["solar_day"] == r["wind_day"] == 1 for r in team) == 76
    assert sum(r["solar_11_14_end_hour_assumption"] == 1 for r in team) == 93
    assert sum(r["comparison"] == "pending" for r in team) == 153
    assert [r["date"] for r in team if r["comparison"] == "not_in_solar"] == ["2026-05-25"]
    assert sum(r["comparison"] == "exclusion_supported" and r["wind_day"] == 1 for r in team) == 46
    assert sum(r["solar_day"] == 1 and r["discount_season"] == "spring" for r in team) == 12
    save("comparison_730.csv", team)
    save("solar_events_120.csv", [r for r in days if r["solar_day"] == 1])
    save(
        "labels_20240101_20260630.csv",
        [
            {k: r[k] for k in ("date", "solar_day", "solar_11_14_end_hour_assumption")}
            for r in days
            if r["date"] <= CUTOFF
        ],
    )


if __name__ == "__main__":
    build()
