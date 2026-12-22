"""scripts/carbon_strict.py: 톤 환산과 손익분기 계산."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import carbon_strict as cs  # noqa: E402


def frame() -> tuple[pd.DataFrame, pd.Series]:
    days = pd.date_range("2026-04-18", periods=4)
    w = pd.DataFrame(
        {
            "actual_pct": [10.0, 20.0, 30.0, 40.0],
            "fixed_take": [True, True, False, False],
            "mlp_take": [False, True, True, False],
        },
        index=days,
    )
    return w, pd.Series([50.0, 80.0, 100.0, 160.0], index=days)


def test_tonnes_and_break_even() -> None:
    w, g = frame()
    r = cs.carbon_row(w, g, "mlp")
    assert r["days"] == 2 and r["exchanged"] == 1
    assert r["kg_per_mwh"] == pytest.approx(90)
    assert r["t_low"] == pytest.approx(180 * cs.KWH_PER_DAY[0] / 1e6)
    assert r["break_even"] == pytest.approx(0.5)  # 빠진 50 ÷ 새로 넣은 100


def test_fixed_has_no_break_even() -> None:
    w, g = frame()
    r = cs.carbon_row(w, g, "fixed")
    assert r["exchanged"] == 0 and np.isnan(r["break_even"])
