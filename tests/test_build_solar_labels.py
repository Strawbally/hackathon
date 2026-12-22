"""태양광 출력제어 정답이 공식 실적과 추정 규칙대로 만들어지는지 확인한다."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_solar_labels as labels_module  # noqa: E402

AUDIT = labels_module.ROOT / "data" / "market" / "solar_audit" / "comparison_730.csv"


@pytest.fixture(scope="module")
def built() -> tuple[pd.DataFrame, pd.DataFrame]:
    return labels_module.build()


def test_period_and_sources(built: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    labels = built[1]
    assert labels.index.min() == pd.Timestamp("2024-01-01")
    assert labels.index.max() == pd.Timestamp("2026-11-30")
    official = labels[labels["label_source"] == "official"]
    assert official.index.max() == pd.Timestamp("2026-06-30")
    assert labels.loc["2026-07-01":, "solar_label"].sum() == 30


def test_estimate_rule_agrees_with_official_record(
    built: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    hourly, labels = built
    official = labels.loc["2024-12-01":"2026-06-30", "solar_label"]
    estimate = labels_module.estimate_from_notices(hourly, official.index)
    assert set(official.index[estimate != official]) == {
        pd.Timestamp("2025-03-28"),
        pd.Timestamp("2026-05-25"),
    }


def test_flat_96mw_days_are_wind_only(built: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    hourly = built[0]
    flat = hourly.groupby("date")["control_mw"].agg(lambda values: (values == 96).all())
    audit = pd.read_csv(AUDIT, encoding="utf-8-sig", parse_dates=["date"]).set_index("date")
    days = audit.loc[flat.index[flat]]
    assert len(days) == 46
    assert days["solar_day"].eq(0).all() and days["wind_day"].eq(1).all()


def test_known_date_uses_first_later_notice() -> None:
    days = pd.date_range("2026-01-01", periods=4)
    notice_days = pd.to_datetime(["2026-01-01", "2026-01-03"])
    posted = pd.Series(pd.to_datetime(["2026-02-10", "2026-02-01"]), index=notice_days)
    known = labels_module.known_dates(days, posted)
    assert known["2026-01-01"] == pd.Timestamp("2026-02-10")
    assert known["2026-01-02"] == pd.Timestamp("2026-02-01")
    assert pd.isna(known["2026-01-04"])
