"""입력 11개(날씨 4, 달력 4, 수급 3)로 다음 날의 태양광 출력제어를 예측한다.

train   : 998일을 시간순 10묶음으로 나눠 모든 날을 한 번씩 채점하고(교차검증),
          998일 전부로 최종 MLP를 배워 results/solar/model.pt에 저장한다.
forward : 과거로만 배워 최근 1년(2025-12-01 ~ 2026-11-30)을 하루씩 예측해 채점한다.

실행: uv run python scripts/train_solar.py [train|forward]
설명과 결과 해석은 results/solar/README.md에 있다.
"""

import argparse
import json
import os
from collections.abc import Callable, Iterator
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from solar_balance import balance_features
from torch.nn import functional

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "data" / "processed" / "curtailment_daily.csv"
OUT = ROOT / "results" / "solar"

FEATURES = [
    "radiation_noon",
    "cloud_noon",
    "temp_noon",
    "precip_day",
    "is_day_off",
    "is_sunday",
    "season_sin",
    "season_cos",
    "solar_capacity_mw",
    "demand_noon_expected",
    "solar_ratio_noon",
]
FIRST_DAY, LAST_DAY = "2024-03-08", "2026-11-30"  # 998일
FOLDS = 10  # 교차검증 묶음 수
VALIDATE_FROM = pd.Timestamp("2025-01-01")  # 그 전은 학습에만 쓴다
TEST_FROM = pd.Timestamp("2025-12-01")  # 여기부터 마지막 날까지 사계절 1년을 시험한다

EPOCHS = (25, 50, 100, 200)
MLP_GRID = [{"hidden": h, "weight_decay": w} for h, w in product((8, 16), (0.01, 0.3, 1.0, 3.0))]
LOGISTIC_GRID = [{"C": c} for c in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)]
SEEDS = 10
LEARNING_RATE = 0.01
RESAMPLES = 5000
CHUNKS = 4  # 설정마다 기간을 나눠 동시에 계산한다. 결과는 나누지 않은 것과 같다.


def load_table() -> pd.DataFrame:
    dates = ["date", "label_known_date"]
    frame = pd.read_csv(TABLE, encoding="utf-8-sig", parse_dates=dates).set_index("date")
    frame = frame.loc[FIRST_DAY:LAST_DAY]
    return frame.join(balance_features(frame["radiation_noon"]), validate="one_to_one")


def published(frame: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """day의 전날 저녁까지 정답이 공개된 날. 공지 시각을 몰라 전날 올라온 것은 뺀다."""
    return frame[frame["label_known_date"] < day - pd.Timedelta(days=1)]


def forward(parameters: list[torch.Tensor], values: torch.Tensor) -> torch.Tensor:
    first, first_bias, last, last_bias = parameters
    return (functional.relu(values @ first + first_bias) @ last + last_bias).squeeze(-1)


def train_mlp(
    x: np.ndarray, y: np.ndarray, config: dict, epochs: int
) -> Iterator[tuple[int, list[torch.Tensor]]]:
    """은닉층 1개인 MLP를 시작값만 바꿔 SEEDS개 함께 배우며 에폭마다 가중치를 돌려준다."""
    torch.set_num_threads(1)
    torch.manual_seed(0)
    inputs, hidden = x.shape[1], config["hidden"]
    parameters = [
        torch.randn(SEEDS, inputs, hidden) * (2 / inputs) ** 0.5,
        torch.zeros(SEEDS, 1, hidden),
        torch.randn(SEEDS, hidden, 1) * (1 / hidden) ** 0.5,
        torch.zeros(SEEDS, 1, 1),
    ]
    for parameter in parameters:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=config["weight_decay"])
    data, target = torch.tensor(x).float(), torch.tensor(y).float().expand(SEEDS, -1)
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = functional.binary_cross_entropy_with_logits(
            forward(parameters, data), target, reduction="none"
        )
        loss.mean(dim=1).sum().backward()
        optimizer.step()
        yield epoch, parameters


def fit_mlp(x: np.ndarray, y: np.ndarray, new: np.ndarray, config: dict) -> dict[int, np.ndarray]:
    """{에폭: (시드, 날) 확률}."""
    ahead, result = torch.tensor(new).float(), {}
    for epoch, parameters in train_mlp(x, y, config, max(EPOCHS)):
        if epoch in EPOCHS:
            with torch.no_grad():
                result[epoch] = torch.sigmoid(forward(parameters, ahead)).numpy().astype(float)
    return result


def fit_predict(
    rows: pd.DataFrame, new: pd.DataFrame, model: str, config: dict
) -> dict[int, np.ndarray]:
    """rows로 배워 new를 예측한다. 표준화 기준도 rows에서만 구한다."""
    y = rows["solar_label"].to_numpy(float)
    scaler = StandardScaler().fit(rows[FEATURES].to_numpy(float))
    x, ahead = (scaler.transform(part[FEATURES].to_numpy(float)) for part in (rows, new))
    if model == "mlp":
        return fit_mlp(x, y, ahead, config)
    fitted = LogisticRegression(alpha=1 / config["C"], max_iter=5000).fit(x, y)
    return {0: fitted.predict_proba(ahead)[:, 1][None]}


def walk_forward(
    frame: pd.DataFrame, days: pd.DatetimeIndex, model: str, config: dict
) -> dict[int, np.ndarray]:
    """days를 차례로 예측한다. 공개된 정답이 늘어난 날에만 다시 배운다."""
    known = np.array([len(published(frame, day)) for day in days])
    parts = []
    for count in np.unique(known):
        block = days[known == count]
        rows = published(frame, block[0])
        parts.append(fit_predict(rows, frame.loc[block], model, config))
    return {epoch: np.concatenate([part[epoch] for part in parts], axis=1) for epoch in parts[0]}


def best_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """F1이 가장 높은 기준값. 같으면 더 높은 기준값을 고른다."""
    order = np.argsort(-score, kind="stable")
    f1 = 2 * np.cumsum(y[order]) / (np.arange(1, len(y) + 1) + y.sum())
    # 점수가 같은 날은 함께 넘으므로 묶음의 마지막 위치만 기준값이 될 수 있다.
    ends = np.flatnonzero(np.diff(score[order], append=-np.inf))
    return float(score[order][ends[np.argmax(f1[ends])]])


def detection(y: np.ndarray, predicted: np.ndarray) -> dict:
    """제어일로 예측한 날 중 맞힌 날, 놓친 날, 헛경보를 센다."""
    found, called = int(y[predicted].sum()), int(predicted.sum())
    return {
        "predicted_days": called,
        "detected": found,
        "missed": int(y.sum()) - found,
        "false_alarms": called - found,
        "recall": found / y.sum(),
        "precision": found / called if called else float("nan"),
        "f1": 2 * found / (called + y.sum()),
    }


def validation_days(frame: pd.DataFrame) -> pd.DatetimeIndex:
    """시험 시작 전에 정답이 공개된 날. 설정과 기준값은 이 날들로만 고른다."""
    rows = published(frame, TEST_FROM)
    return rows.index[rows.index >= VALIDATE_FROM]


def evaluate(frame: pd.DataFrame, settings: dict[tuple, dict[int, np.ndarray]]) -> tuple:
    """설정별 하루씩 예측(VALIDATE_FROM 이후 모든 날)에서 설정을 고르고 시험 구간을 채점한다."""
    days = frame.loc[VALIDATE_FROM:].index
    past, now = days.isin(validation_days(frame)), days >= TEST_FROM
    labels = frame.loc[days, "solar_label"].to_numpy(int)
    y_past = labels[past]
    validation = rank_settings(labels, settings, past)

    test = frame.loc[days[now]]
    y = test["solar_label"].to_numpy(int)
    base = {"days": len(y), "positives": int(y.sum())}
    day_off = test["is_day_off"].to_numpy(bool)
    results = [{"model": "day_off_rule", **base, **detection(y, day_off)}]
    predictions = test[["solar_label", "label_source"]].copy()
    scores = {"radiation": frame.loc[days, "radiation_noon"].to_numpy()[None]}
    for model, best in validation.groupby("model").first().iterrows():
        scores[model] = settings[model, best["config"]][best["epochs"]]
    for model, members in scores.items():
        mean = members.mean(axis=0)
        cut = best_threshold(y_past, mean[past])
        predicted = mean[now] >= cut
        row = {
            "model": model,
            **base,
            "threshold": cut,
            **detection(y, predicted),
            "average_precision": average_precision_score(y, mean[now]),
            "roc_auc": roc_auc_score(y, mean[now]),
        }
        if model != "radiation":
            row["log_loss"] = log_loss(y, mean[now])
            row["mean_probability"] = mean[now].mean()
        if len(members) > 1:
            f1 = [f1_score(y, one[now] >= cut) for one in members]
            row |= {"seed_f1_min": min(f1), "seed_f1_max": max(f1)}
        results.append(row)
        predictions[f"score_{model}"] = mean[now]
        predictions[f"predict_{model}"] = predicted.astype(int)
    return validation, pd.DataFrame(results), predictions.reset_index()


def f1_intervals(predictions: pd.DataFrame) -> pd.DataFrame:
    """MLP와 다른 모델의 F1 차이. 주 단위로 다시 뽑아 95% 구간을 구한다."""
    y = predictions["solar_label"].to_numpy()
    week = np.arange(len(y)) // 7
    draws = np.random.default_rng(0).integers(0, week[-1] + 1, (RESAMPLES, week[-1] + 1))

    def resampled(name: str) -> tuple[float, np.ndarray]:
        called = predictions[f"predict_{name}"].to_numpy()
        hits, total = np.bincount(week, y * called), np.bincount(week, y + called)
        return 2 * hits.sum() / total.sum(), 2 * hits[draws].sum(axis=1) / total[draws].sum(axis=1)

    ours, our_draws = resampled("mlp")
    rows = []
    for other in ("radiation", "logistic"):
        theirs, their_draws = resampled(other)
        low, high = np.percentile(our_draws - their_draws, [2.5, 97.5])
        rows.append({"compared_with": other, "f1_gain": ours - theirs, "low": low, "high": high})
    return pd.DataFrame(rows)


def save(table: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    numbers = table.select_dtypes("number").columns
    table = table.assign(**{column: table[column].round(4) for column in numbers})
    table.to_csv(OUT / name, index=False, encoding="utf-8-sig", lineterminator="\n")


JOBS = [("mlp", c) for c in MLP_GRID] + [("logistic", c) for c in LOGISTIC_GRID]


def run_jobs(
    function: Callable, pieces: list[tuple], workers: int
) -> dict[tuple, dict[int, np.ndarray]]:
    """설정마다 기간 조각을 동시에 계산해 날짜순으로 이어 붙인다."""
    parts = Parallel(n_jobs=workers)(
        delayed(function)(*piece, *job) for job in JOBS for piece in pieces
    )
    size, settings = len(pieces), {}
    for number, (model, config) in enumerate(JOBS):
        own = parts[number * size : (number + 1) * size]
        settings[model, json.dumps(config)] = {
            epoch: np.concatenate([part[epoch] for part in own], axis=1) for epoch in own[0]
        }
    return settings


def fold_numbers(days: int) -> np.ndarray:
    """시간순으로 이어진 묶음 번호. 가까운 날이 학습과 채점에 섞이는 것을 줄인다."""
    return np.arange(days) * FOLDS // days


def rank_settings(
    y: np.ndarray, settings: dict[tuple, dict[int, np.ndarray]], rows: np.ndarray
) -> pd.DataFrame:
    """rows만 보고 설정의 순위를 매긴다."""
    table = [
        {
            "model": model,
            "config": config,
            "epochs": epoch,
            "log_loss": log_loss(y[rows], members.mean(axis=0)[rows]),
            "average_precision": average_precision_score(y[rows], members.mean(axis=0)[rows]),
        }
        for (model, config), by_epoch in settings.items()
        for epoch, members in by_epoch.items()
    ]
    return pd.DataFrame(table).sort_values(["model", "log_loss"], ignore_index=True)


def cross_validate(frame: pd.DataFrame, settings: dict[tuple, dict[int, np.ndarray]]) -> tuple:
    """묶음마다 나머지 묶음의 성적으로 설정과 기준값을 골라 채점한다."""
    y, fold = frame["solar_label"].to_numpy(int), fold_numbers(len(frame))
    radiation = frame["radiation_noon"].to_numpy()
    names = ("radiation", "logistic", "mlp")
    score = {name: np.zeros(len(y)) for name in names}
    predicted = {name: np.zeros(len(y), dtype=bool) for name in names}
    for number in range(FOLDS):
        here = fold == number
        best = rank_settings(y, settings, ~here).groupby("model").first()
        for name in names:
            values = radiation
            if name != "radiation":
                pick = best.loc[name]
                values = settings[name, pick["config"]][pick["epochs"]].mean(axis=0)
            score[name][here] = values[here]
            predicted[name][here] = values[here] >= best_threshold(y[~here], values[~here])

    base = {"days": len(y), "positives": int(y.sum())}
    day_off = frame["is_day_off"].to_numpy(bool)
    results = [{"model": "day_off_rule", **base, **detection(y, day_off)}]
    predictions = frame[["solar_label", "label_source"]].copy()
    predictions.insert(0, "fold", fold + 1)
    for name in names:
        row = {
            "model": name,
            **base,
            **detection(y, predicted[name]),
            "average_precision": average_precision_score(y, score[name]),
            "roc_auc": roc_auc_score(y, score[name]),
        }
        if name != "radiation":
            row |= {"log_loss": log_loss(y, score[name]), "mean_probability": score[name].mean()}
        results.append(row)
        predictions[f"score_{name}"] = score[name]
        predictions[f"predict_{name}"] = predicted[name].astype(int)
    return pd.DataFrame(results), predictions.reset_index()


def fit_final(frame: pd.DataFrame, config: dict, epochs: int, threshold: float) -> dict:
    """모든 날로 최종 MLP를 배운다. 예측에 필요한 값을 모두 담아 돌려준다."""
    x = frame[FEATURES].to_numpy(float)
    scaler = StandardScaler().fit(x)
    y = frame["solar_label"].to_numpy(float)
    *_, (_, weights) = train_mlp(scaler.transform(x), y, config, epochs)
    return {
        "features": FEATURES,
        "mean": torch.tensor(scaler.mean_),
        "scale": torch.tensor(scaler.scale_),
        "weights": [weight.detach().clone() for weight in weights],
        "config": config,
        "epochs": epochs,
        "threshold": threshold,
        "trained_days": len(frame),
    }


def predict(saved: dict, rows: pd.DataFrame) -> np.ndarray:
    """저장한 모델로 출력제어 확률을 구한다. rows에는 FEATURES 열이 있어야 한다."""
    values = torch.tensor(rows[saved["features"]].to_numpy(float))
    values = ((values - saved["mean"]) / saved["scale"]).float()
    with torch.no_grad():
        return torch.sigmoid(forward(saved["weights"], values)).mean(dim=0).numpy()


def run_train(frame: pd.DataFrame, workers: int) -> None:
    fold = fold_numbers(len(frame))
    pieces = [(frame[fold != number], frame[fold == number]) for number in range(FOLDS)]
    settings = run_jobs(fit_predict, pieces, workers)
    results, predictions = cross_validate(frame, settings)
    y = frame["solar_label"].to_numpy(int)
    ranking = rank_settings(y, settings, np.ones(len(y), dtype=bool))
    best = ranking[ranking["model"] == "mlp"].iloc[0]
    values = settings["mlp", best["config"]][best["epochs"]].mean(axis=0)
    saved = fit_final(
        frame, json.loads(best["config"]), int(best["epochs"]), best_threshold(y, values)
    )
    save(ranking, "cv_settings.csv")
    save(results, "cv_metrics.csv")
    save(predictions, "cv_predictions.csv")
    torch.save(saved, OUT / "model.pt")
    print(ranking.groupby("model").head(2).round(3).to_string(index=False))
    print(results.round(3).to_string(index=False))
    print({key: saved[key] for key in ("trained_days", "config", "epochs", "threshold")})


def run_forward(frame: pd.DataFrame, workers: int) -> None:
    days = frame.loc[VALIDATE_FROM:].index
    chunks = [(frame, days[part]) for part in np.array_split(np.arange(len(days)), CHUNKS)]
    validation, results, predictions = evaluate(frame, run_jobs(walk_forward, chunks, workers))
    save(validation, "forward_validation.csv")
    save(results, "forward_metrics.csv")
    save(predictions, "forward_predictions.csv")
    save(f1_intervals(predictions), "forward_intervals.csv")
    print(validation.groupby("model").head(2).round(3).to_string(index=False))
    print(results.round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", nargs="?", default="train", choices=["train", "forward"])
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    pd.set_option("display.width", 220, "display.max_columns", 30)
    (run_train if args.stage == "train" else run_forward)(load_table(), args.workers)


if __name__ == "__main__":
    main()
