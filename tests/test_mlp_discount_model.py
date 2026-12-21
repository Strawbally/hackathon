"""할인일 순차 배정 규칙 테스트: 일수가 맞는지, 미래 점수를 보지 않는지."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from mlp_discount_model import allocate  # noqa: E402


def test_exact_number_of_days() -> None:
    rng = np.random.default_rng(0)
    for slots in (0, 5, 17, 44):
        take = allocate(rng.normal(size=60), rng.normal(size=44), slots)
        assert take.sum() == slots


def test_past_decisions_ignore_future_scores() -> None:
    rng = np.random.default_rng(1)
    history, scores = rng.normal(size=60), rng.normal(size=44)
    changed = scores.copy()
    changed[30:] = rng.normal(size=14) * 10
    a, b = allocate(history, scores, 17), allocate(history, changed, 17)
    assert (a[:30] == b[:30]).all()


def test_invalid_quota() -> None:
    with pytest.raises(ValueError):
        allocate(np.ones(5), np.ones(3), 4)
