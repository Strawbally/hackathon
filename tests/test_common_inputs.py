"""공용 입력(scripts/common_inputs.py)의 누수 방지와 기간 규칙 검사."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import common_inputs as ci  # noqa: E402


@pytest.fixture(scope="module")
def x() -> pd.DataFrame:
    return ci.features()


def test_daily_cut_formula() -> None:
    idx = pd.date_range("2026-04-18", periods=24, freq="h")
    ci_hourly = pd.Series(400.0, index=idx)
    ci_hourly[idx.hour.isin(ci.NOON)] = 300.0
    assert ci.daily_cut(ci_hourly).iloc[0] == pytest.approx(25.0)  # 100 × (400 − 300) / 400
    ci_hourly.iloc[12] = np.nan  # 낮 시간이 하나 빠지면 그날은 계산하지 않음
    assert ci.daily_cut(ci_hourly.dropna()).isna().all()


def test_features_use_only_day_before_forecast(x: pd.DataFrame) -> None:
    w = pd.read_csv(ci.WEATHER, parse_dates=["time"])
    noon = w[w["time"].dt.hour.isin(ci.NOON) & (w["site"] == "전남_나주")]
    expected = noon.groupby(noon["time"].dt.normalize())["radiation_d1"].mean()
    pd.testing.assert_series_equal(
        x["sun_전남_나주"], expected.reindex(x.index), check_names=False, check_freq=False
    )
    latest = noon.groupby(noon["time"].dt.normalize())["radiation_d0"].mean()
    assert not np.allclose(x["sun_전남_나주"], latest.reindex(x.index))  # d0(누수)와는 달라야 함


def test_features_cover_both_seasons(x: pd.DataFrame) -> None:
    assert x.index.min() == pd.Timestamp("2024-12-01")
    assert x.index.max() == pd.Timestamp("2026-11-30")
    assert x.notna().all().all()


def test_policy_days_in_eval_windows() -> None:
    cal = ci.calendar()["is_discount_2026"]
    assert cal.loc["2026-04-18":"2026-05-31"].sum() == 17
    assert cal.loc["2026-09-05":"2026-10-27"].sum() == 20  # 10-31은 발전량이 없어 평가에서 뺌


def test_targets_complete_in_eval_windows() -> None:
    t = ci.targets()
    assert t.loc["2026-04-18":"2026-05-31", ["all", "market"]].notna().all().all()
    autumn = t.loc["2026-09-05":"2026-10-27"]
    assert autumn["market"].notna().all() and (autumn["market_source"] == "api").all()
