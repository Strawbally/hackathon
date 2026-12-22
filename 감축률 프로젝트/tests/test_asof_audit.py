import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import asof_audit as audit  # noqa: E402
import asof_sensitivity as sens  # noqa: E402


@pytest.mark.parametrize("end", ["2025-08-31", "2025-12-31", "2026-08-01"])
def test_cutoff(end: str) -> None:
    y = pd.Series(np.arange(10), index=pd.date_range(end, periods=10) - pd.Timedelta(days=5))
    before = audit.ranks(y, "2025", end)
    y.loc[end:] = -10
    pd.testing.assert_series_equal(before, audit.ranks(y, "2025", end))
    assert before.loc[end:].isna().all()
    assert before.dropna().iloc[-1] == 1


def test_replay() -> None:
    ev = audit.ue.load_ev_pilot()
    rng = np.random.default_rng(42)
    h = rng.normal(size=42)
    scores = rng.normal(size=(4, 53))
    slots = np.array([0, 17, 20, 53])
    expected = [ev.allocate(h, s, n)["take"].to_numpy() for s, n in zip(scores, slots, strict=True)]
    np.testing.assert_array_equal(sens.replay(h, scores, slots), expected)


def test_threshold() -> None:
    d = pd.DataFrame(
        {"fixed": [True, True, False], "ensemble_take": [True, False, True], "g": [100, 60, 80]}
    )
    assert sens.threshold(d) == 0.75
    d["ensemble_take"] = d.fixed
    assert np.isnan(sens.threshold(d))
