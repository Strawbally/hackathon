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
    assert len(frame) == 730
    assert frame["solar_label"].sum() == 123
    fixed = frame[frame["is_discount_2026"] == 1]
    assert fixed.groupby("split_spring")["solar_label"].sum()["test"] == 12
    assert fixed.groupby("split_autumn")["solar_label"].sum()["test"] == 7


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
