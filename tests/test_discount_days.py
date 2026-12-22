import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import discount_days as model


@pytest.mark.parametrize("budget", [0, 1, 17, 44])
def test_daily_decision_uses_exact_budget(budget: int) -> None:
    rng = np.random.default_rng(0)
    for _ in range(3):
        chosen = model.decide_daily(rng.random(44), rng.random(44), budget)
        assert chosen.sum() == budget


def test_daily_decision_ignores_future_scores() -> None:
    rng = np.random.default_rng(1)
    scores, reference = rng.random(44), rng.random(44)
    changed = scores.copy()
    changed[20:] = rng.random(24)
    first = model.decide_daily(scores, reference, 17)
    second = model.decide_daily(changed, reference, 17)
    assert (first[:20] == second[:20]).all()


def test_expected_total_matches_hand_calculation() -> None:
    # 0 또는 1이 반반이고 2일 중 1일을 고르면 1 - (1/2)^2 = 0.75
    assert model.expected_total(np.array([0.0, 1.0]), 2, 1)[1] == pytest.approx(0.75)


def test_daily_decision_beats_random_on_known_scores() -> None:
    rng = np.random.default_rng(2)
    gains = []
    for _ in range(20):
        scores = rng.random(44)
        gains.append(scores[model.decide_daily(scores, rng.random(44), 17)].mean())
    assert np.mean(gains) > 0.7  # 무작위 0.5, 모두 알고 고르면 약 0.8
