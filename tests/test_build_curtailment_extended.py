import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_curtailment_extended as extended  # noqa: E402

LEADS = list(range(48, 56))


def raw_forecast(hourly: list[float]) -> pd.DataFrame:
    """1시간 값 7개를 GFS처럼 6시간마다 다시 시작하는 누적 평균으로 바꾼 원본."""
    average = [0.0]
    average += [float(np.mean(hourly[:count])) for count in range(1, 7)] + [hourly[6]]
    return pd.DataFrame(
        {
            "run_utc": pd.Timestamp("2023-04-28"),
            "lead_hour": LEADS,
            "site": "전남_나주",
            "radiation_avg": average,
            "cloud_avg": [value / 10 for value in average],
            "temp": np.arange(8.0),
            "precip_rate": [0.0, 1 / 3600, 0, 0, 0, 0, 0, 2 / 3600],
        }
    )


def test_bucket_average_is_undone_and_times_are_kst_starts() -> None:
    values = [100.0, 300, 500, 600, 550, 400, 200]
    frame = extended.to_hourly(raw_forecast(values))
    assert frame["time"].tolist() == list(pd.date_range("2023-04-30 09:00", periods=7, freq="h"))
    assert frame["radiation_d2"].tolist() == pytest.approx(values, abs=0.01)
    assert frame["cloud_d2"].tolist() == pytest.approx([v / 10 for v in values], abs=0.01)
    assert frame["temp_d2"].tolist() == list(range(7))
    assert frame["precip_d2"].tolist() == pytest.approx([1, 0, 0, 0, 0, 0, 2], abs=0.001)
    assert set(frame["sido"]) == {"전남"}


def test_missing_forecast_hour_is_rejected() -> None:
    raw = raw_forecast([1.0] * 7)
    with pytest.raises(ValueError, match="빠진 시각"):
        extended.to_hourly(raw[raw["lead_hour"] != 51])


def test_forecast_run_is_older_than_the_decision_time() -> None:
    frame = extended.to_hourly(raw_forecast([1.0] * 7))
    decision_utc = frame["time"].min().normalize() - pd.Timedelta(hours=6 + 9)
    assert pd.Timestamp("2023-04-28") + pd.Timedelta(hours=24) < decision_utc


def test_official_noon_days_before_2024() -> None:
    days = extended.official_noon_days(extended.OFFICIAL_ZIP)
    assert list(days[days < "2024"]) == [pd.Timestamp("2023-04-30"), pd.Timestamp("2023-05-01")]


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return pd.read_csv(extended.OUT, encoding="utf-8-sig", parse_dates=["date"]).set_index("date")


def test_table_is_complete(table: pd.DataFrame) -> None:
    assert table.index.equals(extended.DAYS)
    assert table.drop(columns="label_known_date").notna().all(axis=None)


def test_table_matches_team_table_except_weather(table: pd.DataFrame) -> None:
    team = pd.read_csv(extended.team.OUT, encoding="utf-8-sig", parse_dates=["date"])
    team = team.set_index("date")
    assert list(team.columns) == list(table.columns)
    weather = [*extended.team.WEATHER_COLUMNS.values()]
    same = [c for c in team.columns if c.split("_")[0] not in weather]
    assert len(team.columns) - len(same) == 6
    pd.testing.assert_frame_equal(table.loc[team.index, same], team[same], check_freq=False)
