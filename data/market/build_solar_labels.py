"""육지 출력제어 실적과 팀의 96MW 제외 목록으로 태양광 추정 라벨을 만든다."""

import csv
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_days(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    days = {row["date"]: row for row in rows}
    if len(days) != len(rows):
        raise ValueError(f"{path.name} 날짜 중복")
    return days


def write_days(name: str, rows: list[dict[str, str]]) -> None:
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    notices = read_days(HERE / "curtailment_days.csv")
    excluded = read_days(HERE / "excluded_96mw_days.csv")
    calendar = read_days(HERE.parent / "calendar" / "calendar.csv")
    start = date(2024, 12, 1)
    days = [(start + timedelta(days=i)).isoformat() for i in range(730)]
    if set(days) != calendar.keys() or not notices.keys() <= calendar.keys():
        raise ValueError("달력 또는 실적의 기간을 확인하세요.")
    if len(notices) != 172 or len(excluded) != 46:
        raise ValueError("원본 또는 제외 목록이 바뀌었습니다. 분류 기준을 재검토하세요.")
    for day, row in excluded.items():
        if notices.get(day) != row:
            raise ValueError(f"{day} 제외 목록과 원본 실적이 일치하지 않습니다.")

    solar = notices.keys() - excluded.keys()
    labels = []
    for day in days:
        status = "no_record"
        if day in solar:
            status = "estimated_solar"
        elif day in excluded:
            status = "excluded_96mw"
        labels.append({"date": day, "solar_label": str(int(day in solar)), "status": status})

    write_days("solar_curtailment_days.csv", [notices[day] for day in sorted(solar)])
    write_days("solar_curtailment_labels.csv", labels)
    weekdays = sum(
        calendar[d]["is_weekend"] == calendar[d]["is_holiday"] == "0" for d in solar
    )
    print(f"태양광 추정 {len(solar)}일 (평일 {weekdays}일), 제외 {len(excluded)}일")
    for season in ("spring", "autumn"):
        fixed = {d for d, row in calendar.items() if row["discount_season"] == season}
        print(f"{season} 할인일 일치 {len(solar & fixed)}/{len(fixed)}")


if __name__ == "__main__":
    main()
