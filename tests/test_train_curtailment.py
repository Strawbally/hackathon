"""모델 입력의 누수, 하루씩 결정 규칙, 학습 재현성을 확인한다."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import train_curtailment as model  # noqa: E402

CONFIG = {"hidden": [16], "dropout": 0.3, "weight_decay": 0.1}


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return model.load_table()


def test_reserved_columns_are_not_features() -> None:
    for feature_set in model.FEATURE_SETS:
        assert not set(model.feature_names(feature_set)) & model.RESERVED


@pytest.mark.parametrize("season", model.SEASONS)
def test_training_rows_use_labels_published_before_test(frame: pd.DataFrame, season: str) -> None:
    rows = model.split_rows(frame, season, "train", "val")
    test = model.split_rows(frame, season, "test")
    assert (rows["label_known_date"] < test.index.min()).all()
    assert rows.index.max() < test.index.min()
    assert model.reference_rows(frame, season).index.max() < test.index.min()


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


def test_mlp_learns_and_is_reproducible() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(300, 4))
    y = (x[:, 0] * x[:, 1] > 0).astype(float)  # 직선으로 나눌 수 없는 문제
    config = {"hidden": [16], "dropout": 0.0, "weight_decay": 1e-3}
    first, _ = model.train_mlp(x, y, config, seed=0, epochs=60)
    second, _ = model.train_mlp(x, y, config, seed=0, epochs=60)
    probability = model.predict_mlp(first, x)
    np.testing.assert_array_equal(probability, model.predict_mlp(second, x))
    assert ((probability > 0.5) == y).mean() > 0.9
