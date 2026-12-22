import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import discount_days as picker
import evaluate_solar11 as model
import train_solar as solar


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return solar.load_table()


@pytest.mark.parametrize("season", picker.SEASONS)
def test_saved_models_reproduce_the_one_year_forecast(frame: pd.DataFrame, season: str) -> None:
    published = pd.read_csv(
        solar.OUT / "forward_predictions.csv", encoding="utf-8-sig", parse_dates=["date"]
    ).set_index("date")
    days = model.windows(frame, season)[0].index
    for name in model.MODELS:
        ours = model.daily_scores(model.load_model(), frame, days, name)
        np.testing.assert_allclose(ours, published.loc[days, f"score_{name}"], atol=1e-4)


def test_each_day_uses_only_labels_published_before_it(frame: pd.DataFrame) -> None:
    saved = model.load_model()
    for season in picker.SEASONS:
        for day in model.windows(frame, season)[0].index:
            used = saved["models"][saved["model_of_day"][str(day.date())]]
            rows = solar.published(frame, day)
            assert used["trained_days"] == len(rows)
            assert pd.Timestamp(used["last_day"]) == rows.index.max() < day


def test_daily_choice_keeps_the_policy_budget(frame: pd.DataFrame) -> None:
    for season, budget in (("spring", 17), ("autumn", 21)):
        days = model.decide(frame, season)
        assert (days[["choose_radiation", "choose_logistic", "choose_mlp"]].sum() == budget).all()
