"""대표 모델(입력 11개)을 저장된 파일에서 불러와 봄·가을 시험 구간에서 따로 채점한다.

모델과 입력은 train_solar.py와 같다. 하루씩, 전날 저녁까지 공개된 정답으로 배운 모델로 예측한다.
공개된 정답이 늘 때마다 다시 배운 모델을 모두 저장해 두었으므로 다시 배울 필요가 없다.
설정과 기준값은 2025-12-01 전에 공개된 날로만 골라 두 시험 구간을 보지 않는다.

실행: uv run python scripts/evaluate_solar11.py          (저장된 모델로 채점)
      uv run python scripts/evaluate_solar11.py --train  (다시 배워 저장한 뒤 채점)
"""

import argparse
import json
import os

import discount_days as picker
import numpy as np
import pandas as pd
import torch
import train_solar as solar
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

OUT = solar.ROOT / "results" / "solar11_by_season"
MODEL = OUT / "model.pt"
MODELS = ("logistic", "mlp")


def chosen_settings() -> dict[str, dict]:
    """train_solar.py forward가 2025-12-01 전의 날로 고른 설정과 기준값."""
    ranking = pd.read_csv(solar.OUT / "forward_validation.csv", encoding="utf-8-sig")
    metrics = pd.read_csv(solar.OUT / "forward_metrics.csv", encoding="utf-8-sig")
    cuts = metrics.set_index("model")["threshold"]
    best = ranking.sort_values("log_loss").groupby("model").first()
    return {
        name: {
            "config": json.loads(best.loc[name, "config"]),
            "epochs": int(best.loc[name, "epochs"]),
            "threshold": float(cuts[name]),
        }
        for name in MODELS
    }


def windows(frame: pd.DataFrame, season: str) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """대표 시험 구간의 표와, 점수 분포를 짐작하는 데 쓰는 전년도 같은 기간."""
    return picker.test_rows(frame, season), picker.reference_rows(frame, season).index


def fit(rows: pd.DataFrame, picks: dict[str, dict]) -> dict:
    y = rows["solar_label"].to_numpy(float)
    scaler = StandardScaler().fit(rows[solar.FEATURES].to_numpy(float))
    x = scaler.transform(rows[solar.FEATURES].to_numpy(float))
    linear = LogisticRegression(alpha=1 / picks["logistic"]["config"]["C"], max_iter=5000).fit(x, y)
    *_, (_, weights) = solar.train_mlp(x, y, picks["mlp"]["config"], picks["mlp"]["epochs"])
    return {
        "trained_days": len(rows),
        "last_day": str(rows.index.max().date()),
        "mean": torch.tensor(scaler.mean_),
        "scale": torch.tensor(scaler.scale_),
        "logistic": {
            "coef": torch.tensor(linear.coef_[0]),
            "intercept": float(linear.intercept_[0]),
        },
        "mlp": [weight.detach().clone() for weight in weights],
    }


def train(frame: pd.DataFrame, workers: int) -> None:
    """예측할 날마다 쓸 수 있던 정답으로 배운 모델과, 모든 날로 배운 최신 모델을 저장한다."""
    picks = chosen_settings()
    parts = [windows(frame, season) for season in picker.SEASONS]
    days = [day for test, past in parts for day in (*test.index, *past)]
    rows = {day: solar.published(frame, day) for day in days}
    unique = {len(part): part for part in rows.values()}
    fitted = Parallel(n_jobs=workers)(
        delayed(fit)(part, picks) for part in [*unique.values(), frame]
    )
    models = dict(zip([str(count) for count in unique], fitted, strict=False))
    saved = {
        "features": solar.FEATURES,
        "settings": picks,
        "models": models,
        "model_of_day": {str(day.date()): str(len(part)) for day, part in rows.items()},
        "latest": fitted[-1],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(saved, MODEL)


def load_model() -> dict:
    return torch.load(MODEL, weights_only=True)


def predict(entry: dict, name: str, rows: pd.DataFrame) -> np.ndarray:
    """저장된 모델 하나로 출력제어 확률을 구한다. MLP는 시드별 확률의 평균이다."""
    x = rows[solar.FEATURES].to_numpy(float)
    x = (x - entry["mean"].numpy()) / entry["scale"].numpy()
    if name == "logistic":
        linear = entry["logistic"]
        return 1 / (1 + np.exp(-(x @ linear["coef"].numpy() + linear["intercept"])))
    with torch.no_grad():
        members = torch.sigmoid(solar.forward(entry["mlp"], torch.tensor(x).float()))
    return members.numpy().astype(float).mean(axis=0)


def daily_scores(saved: dict, frame: pd.DataFrame, days: pd.DatetimeIndex, name: str) -> np.ndarray:
    """날마다 그 전날 저녁까지 공개된 정답으로 배운 모델로 예측한다."""
    used = np.array([saved["model_of_day"][str(day.date())] for day in days])
    result = np.zeros(len(days))
    for key in np.unique(used):
        here = used == key
        result[here] = predict(saved["models"][key], name, frame.loc[days[here]])
    return result


def decide(frame: pd.DataFrame, season: str) -> pd.DataFrame:
    """시험 구간의 점수와, 정책과 같은 일수로 하루씩 고른 할인일."""
    saved = load_model()
    test, past = windows(frame, season)
    days = test[["solar_label", "label_source", "is_discount_2026"]].copy()
    days.insert(0, "season", season)
    budget = int(test["is_discount_2026"].sum())
    for name in ("radiation", *MODELS):
        now, before = (
            frame.loc[part, "radiation_noon"].to_numpy()
            if name == "radiation"
            else daily_scores(saved, frame, part, name)
            for part in (test.index, past)
        )
        days[f"score_{name}"] = now
        days[f"choose_{name}"] = picker.decide_daily(now, before, budget).astype(int)
    return days


def evaluate(frame: pd.DataFrame, season: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    settings, days = load_model()["settings"], decide(frame, season)
    metrics = pd.read_csv(solar.OUT / "forward_metrics.csv", encoding="utf-8-sig")
    cuts = {"radiation": float(metrics.set_index("model").loc["radiation", "threshold"])}
    cuts |= {name: settings[name]["threshold"] for name in MODELS}
    y = days["solar_label"].to_numpy(int)
    size = {"season": season, "days": len(y), "positives": int(y.sum())}
    day_off = frame.loc[days.index, "is_day_off"].to_numpy(bool)
    rows = [{**size, "model": "day_off_rule", **solar.detection(y, day_off)}]
    for name, cut in cuts.items():
        values = days[f"score_{name}"].to_numpy()
        days[f"predict_{name}"] = (values >= cut).astype(int)
        rows.append(
            {
                **size,
                "model": name,
                **solar.detection(y, values >= cut),
                "threshold": cut,
                "average_precision": average_precision_score(y, values),
            }
        )
    return pd.DataFrame(rows), days.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="store_true", help="모델을 다시 배워 저장한다")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    frame = solar.load_table()
    if args.train:
        train(frame, args.workers)
    results = [evaluate(frame, season) for season in picker.SEASONS]
    for name, parts in zip(("metrics", "predictions"), zip(*results, strict=True), strict=True):
        table = pd.concat(parts)
        numbers = table.select_dtypes("number").columns
        table[numbers] = table[numbers].round(4)
        table.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
        if name == "metrics":
            pd.set_option("display.width", 200, "display.max_columns", 20)
            print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
