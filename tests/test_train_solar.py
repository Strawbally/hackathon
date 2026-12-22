import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import train_solar as model


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return model.load_table()


def test_table_has_148_positive_days_and_complete_inputs(frame: pd.DataFrame) -> None:
    assert (len(frame), int(frame["solar_label"].sum())) == (998, 148)
    assert len(model.FEATURES) == 11
    assert not frame[model.FEATURES].isna().any(axis=None)


def test_only_published_labels_are_used(frame: pd.DataFrame) -> None:
    day = pd.Timestamp("2026-09-05")
    rows = model.published(frame, day)
    assert (rows["label_known_date"] < day - pd.Timedelta(days=1)).all()
    assert rows.index.max() < day - pd.Timedelta(days=1)


@pytest.mark.parametrize("name", ["logistic", "mlp"])
def test_unpublished_labels_do_not_change_predictions(frame: pd.DataFrame, name: str) -> None:
    days = pd.date_range("2026-09-05", periods=2)
    config = {"C": 1.0} if name == "logistic" else {"hidden": 8, "weight_decay": 1.0}
    changed = frame.copy()
    hidden = ~changed.index.isin(model.published(frame, days[-1]).index)
    changed.loc[hidden, "solar_label"] = 1 - changed.loc[hidden, "solar_label"]
    before = model.walk_forward(frame, days, name, config)
    after = model.walk_forward(changed, days, name, config)
    for epoch in before:
        np.testing.assert_array_equal(before[epoch], after[epoch])


def test_split_is_chronological_and_covers_a_full_year(frame: pd.DataFrame) -> None:
    known = frame.loc[model.validation_days(frame), "label_known_date"]
    assert (known < model.TEST_FROM).all()
    assert len(frame.loc[model.TEST_FROM :]) == 365


def test_splitting_the_period_does_not_change_predictions(frame: pd.DataFrame) -> None:
    days = pd.date_range("2026-04-01", periods=12)
    config = {"hidden": 8, "weight_decay": 1.0}
    whole = model.walk_forward(frame, days, "mlp", config)
    halves = [model.walk_forward(frame, part, "mlp", config) for part in (days[:5], days[5:])]
    for epoch in whole:
        joined = np.concatenate([half[epoch] for half in halves], axis=1)
        np.testing.assert_allclose(whole[epoch], joined, atol=1e-6)


def test_threshold_maximizes_f1() -> None:
    y, score = np.array([1, 0, 1, 0, 0]), np.array([0.9, 0.2, 0.6, 0.5, 0.1])
    assert model.best_threshold(y, score) == 0.6
    rng = np.random.default_rng(0)
    y, score = rng.integers(0, 2, 60), rng.integers(0, 20, 60) / 20
    slow = max(np.unique(score), key=lambda cut: (model.f1_score(y, score >= cut), cut))
    assert model.best_threshold(y, score) == slow


def test_detection_counts() -> None:
    result = model.detection(np.array([1, 1, 0, 0]), np.array([True, False, True, False]))
    assert (result["detected"], result["missed"], result["false_alarms"]) == (1, 1, 1)
    assert result["f1"] == 0.5


def test_every_day_is_scored_once_by_a_model_that_did_not_see_it(frame: pd.DataFrame) -> None:
    fold = model.fold_numbers(len(frame))
    assert set(fold) == set(range(model.FOLDS))
    assert (np.diff(fold) >= 0).all()
    here = fold == 3
    changed = frame.copy()
    changed.loc[here, "solar_label"] = 1 - changed.loc[here, "solar_label"]
    config = {"C": 1.0}
    before = model.fit_predict(frame[~here], frame[here], "logistic", config)[0]
    after = model.fit_predict(changed[~here], changed[here], "logistic", config)[0]
    np.testing.assert_array_equal(before, after)


def test_saved_model_reproduces_training_code(frame: pd.DataFrame, tmp_path: Path) -> None:
    config = {"hidden": 8, "weight_decay": 0.3}
    saved = model.fit_final(frame, config, 25, 0.3)
    model.torch.save(saved, tmp_path / "model.pt")
    loaded = model.torch.load(tmp_path / "model.pt")
    expected = model.fit_predict(frame, frame.tail(5), "mlp", config)[25].mean(axis=0)
    assert loaded["trained_days"] == 998
    np.testing.assert_allclose(model.predict(loaded, frame.tail(5)), expected, atol=1e-5)
