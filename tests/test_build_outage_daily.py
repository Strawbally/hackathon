import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_outage_daily as outage  # noqa: E402


def plan(**changes: object) -> dict:
    row = {
        "month": "2025-10",
        "posted_at": pd.Timestamp("2025-09-25 16:55"),
        "voltage": 345,
        "region": "jeonbuk",
        "equipment": "신옥천신남원#1 T/L",
        "work": "공사",
        "start": pd.Timestamp("2025-10-10 09:00"),
        "end": pd.Timestamp("2025-10-12 18:00"),
        "kind": "연속",
        "cancelled": False,
    }
    row |= changes
    return row | {"start_text": str(row["start"]), "end_text": str(row["end"])}


def daily(*rows: dict, start: str = "2025-10-01", end: str = "2025-12-31") -> pd.DataFrame:
    return outage.build(pd.DataFrame(rows), pd.date_range(start, end, name="date"))[0]


def active_days(table: pd.DataFrame, column: str) -> list[str]:
    return table.index[table[column] > 0].strftime("%m-%d").tolist()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2024-03-07 09:00", "2024-03-07 09:00"),
        ("2024-03-07 0900", "2024-03-07 09:00"),
        ("2025-09-0718:00", "2025-09-07 18:00"),
        ("2024-09-09 8:00", "2024-09-09 08:00"),
        ("2025-3-31 18:00", "2025-03-31 18:00"),
        ("2025-07-04 24:00", "2025-07-05 00:00"),
        ("45292.375", "2024-01-01 09:00"),
    ],
)
def test_parse_time(text: str, expected: str) -> None:
    assert outage.parse_time(text) == pd.Timestamp(expected)


@pytest.mark.parametrize("text", ["2024-12-08 118:00", "취소", "", "2024-13-01 09:00"])
def test_parse_time_rejects_unreadable_values(text: str) -> None:
    assert pd.isna(outage.parse_time(text))


def test_continuous_outage_covers_every_noon() -> None:
    table = daily(
        plan(start=pd.Timestamp("2025-10-10 14:00"), end=pd.Timestamp("2025-10-12 11:00"))
    )
    assert active_days(table, "outage_honam_export_noon") == ["10-11"]


def test_daily_work_outside_noon_is_not_counted() -> None:
    evening = plan(kind="매일", start=pd.Timestamp("2025-10-10 15:00"))
    assert active_days(daily(evening), "outage_jeonbuk_noon") == []
    assert active_days(daily(plan(kind="매일")), "outage_jeonbuk_noon") == [
        "10-10",
        "10-11",
        "10-12",
    ]


def test_long_outage_continues_until_a_later_plan_cancels_it() -> None:
    first = plan(end=pd.Timestamp("2025-12-20 18:00"))
    assert active_days(daily(first), "outage_jeonbuk_noon")[-1] == "12-20"
    cancel = plan(
        month="2025-12",
        posted_at=pd.Timestamp("2025-11-21 18:04"),
        start=pd.Timestamp("2025-12-01 09:00"),
        end=pd.Timestamp("2025-12-20 18:00"),
        cancelled=True,
    )
    # 11월 21일 18시 이후 게시됐으므로 11월 22일분까지는 취소를 모른다.
    assert active_days(daily(first, cancel), "outage_jeonbuk_noon")[-1] == "11-22"


def test_plan_is_used_only_after_it_is_posted() -> None:
    late = plan(posted_at=pd.Timestamp("2025-10-10 18:01"))
    assert active_days(daily(late), "outage_jeonbuk_noon") == ["10-12"]


def test_equipment_listed_twice_is_counted_once() -> None:
    table = daily(plan(), plan(region="chungbuk"), plan(work="다른 공사"))
    row = table.loc["2025-10-10"]
    assert row["outage_honam_export_noon"] == 1
    assert row["outage_mainland_345_line_noon"] == 1
    assert row["outage_jeonbuk_noon"] == row["outage_chungbuk_noon"] == 1


def test_reversed_period_is_excluded() -> None:
    rows = pd.DataFrame([plan(), plan(end=pd.Timestamp("2025-10-09 18:00"))])
    _, excluded = outage.build(rows, pd.date_range("2025-10-01", "2025-10-31", name="date"))
    assert len(excluded) == 1


def test_saved_table_matches_model_table_dates() -> None:
    table = pd.read_csv(outage.OUT, encoding="utf-8-sig", parse_dates=["date"], index_col="date")
    model = pd.read_csv(
        ROOT / "data" / "processed" / "curtailment_daily.csv",
        encoding="utf-8-sig",
        parse_dates=["date"],
    )
    assert table.index.equals(pd.date_range(outage.FIRST_DAY, outage.LAST_DAY))
    assert model["date"].isin(table.index).all()
    assert table.notna().all(axis=None) and (table >= 0).all(axis=None)
    assert table["outage_honam_export_noon"].max() <= 2 * len(outage.HONAM_EXPORT)
    sources = pd.read_csv(ROOT / "data" / "outage" / "sources.csv", encoding="utf-8-sig")
    posted = pd.to_datetime(sources["posted_at"])
    assert (posted < pd.to_datetime(sources["month"]) - pd.Timedelta(hours=6)).all()
