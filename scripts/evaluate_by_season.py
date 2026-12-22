"""봄·가을 출력제어 모델을 저장된 파일에서 불러와 맞힘, 놓침, 헛경보로 따로 채점한다.

모델 구조와 학습 방법은 train_curtailment.py와 같다. 저장된 모델이 있으므로 다시 배울 필요가 없다.
기준값은 시즌마다 검증 구간에서 F1이 가장 높은 값이다. 시험 구간은 보지 않는다.

실행: uv run python scripts/evaluate_by_season.py          (저장된 모델로 채점)
      uv run python scripts/evaluate_by_season.py --train  (다시 배워 저장한 뒤 채점)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import train_curtailment as base
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

OUT = base.ROOT / "results" / "main_by_season"
MODELS = ("logistic", "mlp")


def model_path(season: str) -> Path:
    return OUT / f"{season}_model.pt"


def fit_season(frame: pd.DataFrame, season: str, picks: pd.DataFrame) -> dict:
    """학습+검증 구간으로 배운 모델과 예측에 필요한 값을 모두 담아 돌려준다."""
    rows = base.split_rows(frame, season, "train", "val")
    val = base.split_rows(frame, season, "val")
    radiation_cut, _ = base.best_threshold(
        val["solar_label"].to_numpy(int), val["radiation_noon"].to_numpy()
    )
    saved: dict = {
        "season": season,
        "trained_days": len(rows),
        "last_day": str(rows.index.max().date()),
        "radiation_threshold": radiation_cut,
    }
    for _, picked in picks.iterrows():
        names, config = base.feature_names(picked["features"]), json.loads(picked["config"])
        x, y = base.to_arrays(rows, names)
        scaler = StandardScaler().fit(x)
        x = scaler.transform(x)
        entry = {
            "features": names,
            "mean": torch.tensor(scaler.mean_),
            "scale": torch.tensor(scaler.scale_),
            "config": config,
            "threshold": float(picked["threshold"]),
        }
        if picked["model"] == "logistic":
            fitted = base.fit_logistic(x, y, config)
            entry |= {
                "coef": torch.tensor(fitted.coef_[0]),
                "intercept": float(fitted.intercept_[0]),
            }
        else:
            epochs = int(picked["epochs"])
            nets = [base.train_mlp(x, y, config, seed, epochs)[0] for seed in base.SEEDS]
            entry |= {"epochs": epochs, "states": [net.state_dict() for net in nets]}
        saved[picked["model"]] = entry
    return saved


def load_model(season: str) -> dict:
    return torch.load(model_path(season), weights_only=True)


def predict(entry: dict, rows: pd.DataFrame) -> np.ndarray:
    """저장된 모델 하나로 출력제어 확률을 구한다. MLP는 시드별 확률의 평균이다."""
    x = rows[entry["features"]].to_numpy(float)
    x = (x - entry["mean"].numpy()) / entry["scale"].numpy()
    if "coef" in entry:
        return 1 / (1 + np.exp(-(x @ entry["coef"].numpy() + entry["intercept"])))
    probabilities = []
    for state in entry["states"]:
        net = base.build_mlp(x.shape[1], entry["config"])
        net.load_state_dict(state)
        probabilities.append(base.predict_mlp(net, x))
    return np.mean(probabilities, axis=0)


def decide(frame: pd.DataFrame, season: str) -> pd.DataFrame:
    """저장된 모델의 시험 구간 점수와, 정책과 같은 일수로 하루씩 고른 할인일."""
    saved = load_model(season)
    test, reference = base.split_rows(frame, season, "test"), base.reference_rows(frame, season)
    days = test[["solar_label", "label_source", "is_discount_2026"]].copy()
    days.insert(0, "season", season)
    budget = int(test["is_discount_2026"].sum())
    for model in ("radiation", *MODELS):
        scores, past = (
            rows["radiation_noon"].to_numpy()
            if model == "radiation"
            else predict(saved[model], rows)
            for rows in (test, reference)
        )
        days[f"score_{model}"] = scores
        days[f"choose_{model}"] = base.decide_daily(scores, past, budget).astype(int)
    return days


def score(y: np.ndarray, predicted: np.ndarray) -> dict:
    hits, called = int(y[predicted].sum()), int(predicted.sum())
    return {
        "predicted_days": called,
        "detected": hits,
        "missed": int(y.sum()) - hits,
        "false_alarms": called - hits,
        "f1": 2 * hits / (called + y.sum()),
    }


def evaluate(frame: pd.DataFrame, season: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    saved, days = load_model(season), decide(frame, season)
    y = days["solar_label"].to_numpy(int)
    cuts = {"radiation": saved["radiation_threshold"]}
    cuts |= {model: saved[model]["threshold"] for model in MODELS}
    predicted = {"day_off_rule": frame.loc[days.index, "is_day_off"].to_numpy(bool)}
    table = days[["season", "solar_label", "label_source"]].copy()
    rows = []
    for model in ("day_off_rule", "radiation", *MODELS):
        row = {"season": season, "model": model, "days": len(y), "positives": int(y.sum())}
        if model in cuts:
            values = days[f"score_{model}"].to_numpy()
            predicted[model] = values >= cuts[model]
            row |= {
                "threshold": cuts[model],
                "average_precision": average_precision_score(y, values),
            }
            table[f"score_{model}"] = values
        table[f"predict_{model}"] = predicted[model].astype(int)
        rows.append(row | score(y, predicted[model]))
    return pd.DataFrame(rows), table.reset_index()


def train(frame: pd.DataFrame, workers: int) -> None:
    base.OUT = OUT  # results/curtailment의 기존 결과를 덮어쓰지 않는다
    validation = base.validate(frame, workers)
    models = Parallel(n_jobs=2)(
        delayed(fit_season)(frame, season, base.best_picks(validation, season))
        for season in base.SEASONS
    )
    for saved in models:
        torch.save(saved, model_path(saved["season"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="모델을 다시 배워 저장한다")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    frame = base.load_table()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.train:
        train(frame, args.workers)
    pd.set_option("display.width", 200, "display.max_columns", 20)
    for season in base.SEASONS:
        metrics, predictions = evaluate(frame, season)
        print(metrics.round(3).to_string(index=False))
        for name, table in (("metrics", metrics), ("predictions", predictions)):
            numbers = table.select_dtypes("number").columns
            table[numbers] = table[numbers].round(4)
            table.to_csv(
                OUT / f"{season}_{name}.csv",
                index=False,
                encoding="utf-8-sig",
                lineterminator="\n",
            )


if __name__ == "__main__":
    main()
