# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["holidays==0.111", "pandas"]
# ///
"""2021-05-03 ~ 2024-03-07의 달력을 holidays 패키지로 만든다.

팀 달력(한국천문연구원 특일 정보)이 있는 기간과 공휴일이 하루라도 다르면 멈춘다.

    uv run --script scripts/build_calendar_history.py
"""

from pathlib import Path

import holidays
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CALENDAR = ROOT / "data" / "calendar"
OUT = ROOT / "data" / "extended" / "calendar_2021_2024.csv"
START, END = "2021-05-03", "2024-03-07"


def public_holidays(days: pd.DatetimeIndex) -> pd.Series:
    known = holidays.KR(years=range(days.min().year, days.max().year + 1), language="ko")
    return pd.Series([known.get(day.date(), "") for day in days], index=days)


def check_against_team() -> int:
    team = pd.concat(
        pd.read_csv(CALENDAR / name, encoding="utf-8-sig", parse_dates=["date"])
        for name in ("calendar_2024_mar_nov.csv", "calendar.csv")
    ).set_index("date")
    differs = public_holidays(team.index).ne("") != team["is_holiday"].eq(1)
    if differs.any():
        raise ValueError(f"팀 달력과 공휴일이 다릅니다: {list(team.index[differs])}")
    return len(team)


def main() -> None:
    compared = check_against_team()
    days = pd.date_range(START, END, name="date")
    names = public_holidays(days)
    frame = pd.DataFrame(
        {
            "weekday": days.day_of_week,
            "is_weekend": (days.day_of_week >= 5).astype(int),
            "is_holiday": names.ne("").astype(int),
            "holiday_name": names,
            "is_discount_2026": 0,
        },
        index=days,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, encoding="utf-8-sig", date_format="%Y-%m-%d", lineterminator="\n")
    print(f"{OUT.relative_to(ROOT)}: {len(frame)}일, 공휴일 {frame['is_holiday'].sum()}일")
    print(f"팀 달력 {compared}일과 공휴일이 모두 같음")


if __name__ == "__main__":
    main()
