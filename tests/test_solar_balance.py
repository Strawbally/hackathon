import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import solar_balance as balance


def test_expected_demand_uses_only_earlier_days_of_the_same_type() -> None:
    times = pd.date_range("2026-01-01", periods=30 * 24, freq="h")
    days = pd.date_range("2026-01-01", periods=30)
    demand = pd.Series(np.arange(len(times), dtype=float), index=times)
    day_off = pd.Series((days.day_of_week >= 5).astype(int), index=days)
    before = balance.expected_demand(demand, day_off)
    changed = demand.copy()
    changed["2026-01-20":] = 0.0
    after = balance.expected_demand(changed, day_off)
    pd.testing.assert_series_equal(before[:"2026-01-20"], after[:"2026-01-20"])
    # 1월 17일(토)의 앞선 휴일 4일은 3, 4, 10, 11일이다.
    noon = demand[demand.index.hour == 12]
    same = ["2026-01-03", "2026-01-04", "2026-01-10", "2026-01-11"]
    expected = np.mean([noon[day].iloc[0] for day in same])
    assert before["2026-01-17"] == expected


def test_capacity_grows_by_last_year_average_after_data_ends() -> None:
    months = pd.period_range("2024-12", periods=13, freq="M")
    capacity = pd.Series(np.linspace(100, 220, 13), index=months)
    result = balance.capacity_by_month(capacity, pd.Period("2026-03", "M"))
    np.testing.assert_allclose(result.iloc[-3:], [230, 240, 250])
