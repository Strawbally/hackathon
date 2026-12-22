import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import compare_carbon as model

FACTORS = pd.Series({"가스": 490.0, "태양광(시장)": 48.0})


def test_intensity_is_weighted_by_generation() -> None:
    generation = pd.DataFrame({"가스": [3.0], "태양광(시장)": [1.0]})
    assert model.intensity(generation, FACTORS)[0] == pytest.approx((3 * 490 + 48) / 4)


def test_daily_saving_uses_only_noon_and_evening_hours() -> None:
    hours = pd.date_range("2026-05-01", periods=24, freq="h")
    values = pd.Series(999.0, index=hours)
    values.iloc[11:14] = 300.0
    values.iloc[18:22] = 450.0
    assert model.daily_saving(values)["saving"].tolist() == [150.0]


def test_autumn_split_keeps_total_and_has_no_missing_or_negative_values() -> None:
    generation = model.autumn_generation()
    assert not generation.isna().any(axis=None)
    assert (generation >= 0).all(axis=None)
    assert generation.index.max() == pd.Timestamp("2026-10-27 23:00")


def test_curtailed_solar_saving_counts_only_control_days() -> None:
    assert model.curtailed_solar_saving(0, 17, FACTORS) == 0
    assert model.curtailed_solar_saving(17, 17, FACTORS) == pytest.approx(442)


def test_spring_uses_market_generation_only() -> None:
    assert not set(model.spring_generation().columns) & set(model.OFF_MARKET)


def test_published_picks_keep_the_policy_budget() -> None:
    for season, budget in (("spring", 17), ("autumn", 21)):
        picks = model.published_picks()[season]
        assert (picks[list(model.METHODS.values())].sum() == budget).all()
