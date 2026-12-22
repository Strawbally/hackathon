"""전처리 표의 라벨 수, 누수 방지, 시간순 분할을 확인한다."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import preprocess_curtailment as prep  # noqa: E402


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return prep.build()


def test_labels_and_calendar_rule(frame: pd.DataFrame) -> None:
    assert len(frame) == 998
    assert frame.index.equals(pd.date_range("2024-03-08", "2026-11-30"))
    assert frame["solar_label"].sum() == 148
    assert frame.drop(columns="label_known_date").notna().all().all()
    assert frame["label_known_date"].isna().equals(frame.index.to_series().gt("2026-11-28"))
    fixed = frame[frame["is_discount_2026"] == 1]
    assert fixed.groupby("split_spring")["solar_label"].sum()["test"] == 12
    assert fixed.groupby("split_autumn")["solar_label"].sum()["test"] == 7


def test_early_days_are_training_only(frame: pd.DataFrame) -> None:
    early = frame.loc[:"2024-11-30"]
    assert len(early) == 268
    assert early["solar_label"].sum() == 25
    assert early["label_source"].eq("official").all()
    assert early["is_discount_2026"].eq(0).all()
    assert early[["split_spring", "split_autumn"]].eq("train").all().all()
    assert frame.loc["2024-11-30":"2024-12-01", "day_off_run"].eq(2).all()


def test_weather_covers_every_solar_hour(frame: pd.DataFrame) -> None:
    weather = prep.read_all(prep.WEATHER_FILES, "time", ["time", "site"])
    selected = weather[weather["time"].dt.hour.isin(prep.SOLAR_HOURS)]
    assert selected[list(prep.WEATHER_COLUMNS)].notna().all().all()
    assert selected["site"].nunique() == 10
    hours = pd.date_range(frame.index.min(), frame.index.max() + pd.Timedelta(hours=23), freq="h")
    counts = selected.groupby("time")["site"].nunique()
    assert counts.index.equals(hours[hours.hour.isin(prep.SOLAR_HOURS)])
    assert counts.eq(10).all()


@pytest.mark.parametrize("day", ["2024-03-08", "2024-12-01", "2024-12-07"])
def test_demand_history_at_boundaries(frame: pd.DataFrame, day: str) -> None:
    raw = prep.read_all(prep.DEMAND_FILES, "time", ["time"]).set_index("time")
    start = pd.Timestamp(day) - pd.Timedelta(days=7)
    history = raw.loc[start : pd.Timestamp(day) - pd.Timedelta(hours=1)]
    assert len(history) == 7 * 24
    noon = history.loc[history.index.hour.isin([11, 12, 13]), "demand_forecast_mw"]
    assert frame.loc[day, "demand_noon_lag1"] == pytest.approx(noon.iloc[-3:].mean())
    assert frame.loc[day, "demand_noon_lag7"] == pytest.approx(noon.iloc[:3].mean())
    assert frame.loc[day, "demand_noon_mean7"] == pytest.approx(noon.mean())


def test_saved_daily_csv_matches_build(frame: pd.DataFrame) -> None:
    saved = pd.read_csv(prep.OUT, parse_dates=["date", "label_known_date"], index_col="date")
    expected = frame.copy()
    numeric = expected.select_dtypes("number").columns
    expected[numeric] = expected[numeric].round(4)
    pd.testing.assert_frame_equal(saved, expected)


def test_radiation_matches_direct_calculation(frame: pd.DataFrame) -> None:
    day = "2026-05-03"
    weather = prep.read_csv(prep.DATA / "weather" / "previous_runs_strict_hourly.zip", "time")
    raw = pd.read_csv(prep.DATA / "generation" / "solar_sido_weights.csv", encoding="utf-8-sig")
    share = raw.set_index("sido")["weight_year"]
    noon = weather["time"].between(f"{day} 11:00", f"{day} 13:00")
    rows = weather[noon]
    honam = rows[rows["sido"].isin(["전남", "전북"])].groupby("sido")["radiation_d2"].mean()
    jeonnam = share["전남"] + share["광주"]
    expected = (honam["전남"] * jeonnam + honam["전북"] * share["전북"]) / (jeonnam + share["전북"])
    assert frame.loc[day, "radiation_noon_honam"] == pytest.approx(expected)


def test_demand_does_not_use_target_day() -> None:
    times = pd.date_range("2026-01-01", periods=20 * 24, freq="h")
    demand = pd.DataFrame({"time": times, "demand_forecast_mw": 50000.0})
    before = prep.demand_features(demand)
    demand.loc[demand["time"] >= "2026-01-15", "demand_forecast_mw"] = 1.0
    after = prep.demand_features(demand)
    pd.testing.assert_frame_equal(before.loc[:"2026-01-15"], after.loc[:"2026-01-15"])
    assert after.loc["2026-01-16", "demand_noon_lag1"] == 1.0


@pytest.mark.parametrize("season", ["spring", "autumn"])
def test_split_uses_only_published_labels(frame: pd.DataFrame, season: str) -> None:
    dates = frame.index.to_series().groupby(frame[f"split_{season}"])
    first, last = dates.min(), dates.max()
    assert last["train"] < first["val"] <= last["val"] < first["test"]
    learned = frame[frame[f"split_{season}"].isin(["train", "val"])]
    assert (learned["label_known_date"] < first["test"]).all()


def test_overlapping_files_are_rejected() -> None:
    with pytest.raises(ValueError, match="겹치는"):
        prep.read_all(prep.CALENDAR_FILES * 2, "date", ["date"])
