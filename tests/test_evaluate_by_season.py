import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import evaluate_by_season as model
import train_curtailment as base


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return base.load_table()


@pytest.mark.parametrize("season", base.SEASONS)
def test_saved_model_reproduces_published_predictions(frame: pd.DataFrame, season: str) -> None:
    published = pd.read_csv(model.OUT / f"{season}_predictions.csv", encoding="utf-8-sig")
    rows = base.split_rows(frame, season, "test")
    for name in model.MODELS:
        ours = model.predict(model.load_model(season)[name], rows)
        np.testing.assert_allclose(ours, published[f"score_{name}"], atol=1e-4)


@pytest.mark.parametrize("season", base.SEASONS)
def test_saved_model_never_saw_the_test_period(frame: pd.DataFrame, season: str) -> None:
    saved = model.load_model(season)
    rows = base.split_rows(frame, season, "train", "val")
    first_test_day = base.split_rows(frame, season, "test").index.min()
    assert saved["trained_days"] == len(rows)
    assert pd.Timestamp(saved["last_day"]) < first_test_day


def test_daily_choice_keeps_the_policy_budget(frame: pd.DataFrame) -> None:
    for season, budget in (("spring", 17), ("autumn", 21)):
        days = model.decide(frame, season)
        assert (days[["choose_radiation", "choose_logistic", "choose_mlp"]].sum() == budget).all()
