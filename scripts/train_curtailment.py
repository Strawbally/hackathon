"""태양광 출력제어 확률을 MLP로 예측하고, 하루씩 할인 여부를 결정해 비교한다.

1. validate: 학습 구간으로 배우고 검증 구간의 로그 손실로 설정을 고른다.
2. test: 고른 설정으로 학습+검증 구간을 다시 배우고 시험 구간을 채점한다.

실행: uv run python scripts/train_curtailment.py [validate|test|all]
설명과 결과 해석은 results/curtailment/README.md에 있다.
"""

import argparse
import json
from collections.abc import Iterator
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "data" / "processed" / "curtailment_daily.csv"
OUT = ROOT / "results" / "curtailment"

# 새 데이터를 추가하면 여기에 묶음을 하나 더 만들고 FEATURE_SETS에 넣는다.
FEATURE_GROUPS = {
    "weather": [
        "radiation_noon",
        "radiation_day",
        "radiation_noon_honam",
        "cloud_noon",
        "temp_noon",
        "precip_day",
    ],
    "calendar": [
        "is_saturday",
        "is_sunday",
        "is_holiday",
        "is_day_off",
        "day_off_run",
        "season_sin",
        "season_cos",
    ],
    "demand": ["demand_noon_lag1", "demand_noon_lag7", "demand_noon_mean7"],
}
FEATURE_SETS = {
    "weather+calendar": ("weather", "calendar"),
    "weather+calendar+demand": ("weather", "calendar", "demand"),
}
# 정답이거나 평가용이라 입력에 넣으면 안 되는 열
RESERVED = {
    "solar_label",
    "label_source",
    "label_known_date",
    "split_spring",
    "split_autumn",
    "is_discount_2026",
}

SEASONS = ("spring", "autumn")
MLP_GRID = [
    {"hidden": list(hidden), "dropout": dropout, "weight_decay": decay}
    for hidden, dropout, decay in product([(16,), (32, 16)], [0.0, 0.3], [1e-3, 1e-1])
]
LOGISTIC_GRID = [{"alpha": alpha} for alpha in (30, 10, 3, 1, 0.3, 0.1, 0.03, 0.01)]
SEEDS = tuple(range(10))
VALIDATE_SEEDS = SEEDS[:5]
BATCH_SIZE = 32
LEARNING_RATE = 0.003
MAX_EPOCHS = 150
PATIENCE = 25


# ---------- 데이터 ----------


def feature_names(feature_set: str) -> list[str]:
    return [name for group in FEATURE_SETS[feature_set] for name in FEATURE_GROUPS[group]]


def load_table() -> pd.DataFrame:
    dates = ["date", "label_known_date"]
    frame = pd.read_csv(TABLE, encoding="utf-8-sig", parse_dates=dates).set_index("date")
    known = {name for group in FEATURE_GROUPS.values() for name in group}
    if set(frame.columns) != known | RESERVED:
        raise ValueError(f"용도를 정하지 않은 열: {set(frame.columns) ^ (known | RESERVED)}")
    # 지난 수요 값이 없는 처음 7일은 모든 모델에서 똑같이 뺀다.
    return frame.dropna(subset=sorted(known))


def split_rows(frame: pd.DataFrame, season: str, *parts: str) -> pd.DataFrame:
    return frame[frame[f"split_{season}"].isin(parts)]


def to_arrays(rows: pd.DataFrame, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return rows[names].to_numpy(float), rows["solar_label"].to_numpy(float)


# ---------- 모델 ----------


def build_mlp(inputs: int, config: dict) -> nn.Sequential:
    layers: list[nn.Module] = []
    for width in config["hidden"]:
        layers += [nn.Linear(inputs, width), nn.ReLU(), nn.Dropout(config["dropout"])]
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, 1))


def train_mlp(
    x: np.ndarray,
    y: np.ndarray,
    config: dict,
    seed: int,
    epochs: int,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[nn.Sequential, int]:
    """이진 교차 엔트로피로 학습한다. 검증 자료를 주면 손실이 가장 작은 시점으로 되돌린다."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = build_mlp(x.shape[1], config)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=config["weight_decay"]
    )
    loss_fn = nn.BCEWithLogitsLoss()
    inputs = torch.tensor(x, dtype=torch.float32)
    targets = torch.tensor(y, dtype=torch.float32)
    best_loss, best_epoch, best_state = float("inf"), epochs, None

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(inputs)).split(BATCH_SIZE):
            optimizer.zero_grad()
            loss_fn(model(inputs[batch]).squeeze(1), targets[batch]).backward()
            optimizer.step()
        if validation is None:
            continue
        loss = log_loss(validation[1], predict_mlp(model, validation[0]), labels=[0, 1])
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_state = {name: value.clone() for name, value in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


def predict_mlp(model: nn.Sequential, x: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x, dtype=torch.float32)).squeeze(1)
    return torch.sigmoid(logits).numpy().astype(float)


def fit_logistic(x: np.ndarray, y: np.ndarray, config: dict) -> LogisticRegression:
    return LogisticRegression(alpha=config["alpha"], max_iter=5000).fit(x, y)


# ---------- 1단계: 검증 ----------


def validate_one(
    frame: pd.DataFrame, season: str, model: str, feature_set: str, config: dict
) -> dict:
    names = feature_names(feature_set)
    x, y = to_arrays(split_rows(frame, season, "train"), names)
    x_val, y_val = to_arrays(split_rows(frame, season, "val"), names)
    scaler = StandardScaler().fit(x)
    x, x_val = scaler.transform(x), scaler.transform(x_val)

    epochs = 0
    if model == "mlp":
        runs = [
            train_mlp(x, y, config, seed, MAX_EPOCHS, (x_val, y_val)) for seed in VALIDATE_SEEDS
        ]
        probability = np.mean([predict_mlp(net, x_val) for net, _ in runs], axis=0)
        epochs = int(np.median([epoch for _, epoch in runs]))
    else:
        probability = fit_logistic(x, y, config).predict_proba(x_val)[:, 1]
    threshold, f1 = best_threshold(y_val, probability)
    return {
        "season": season,
        "model": model,
        "features": feature_set,
        "config": json.dumps(config),
        "epochs": epochs,
        "log_loss": log_loss(y_val, probability, labels=[0, 1]),
        "average_precision": average_precision_score(y_val, probability),
        "threshold": threshold,
        "f1": f1,
    }


def best_threshold(y: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    scores = [(f1_score(y, probability >= cut), cut) for cut in np.unique(probability)]
    f1, cut = max(scores)
    return float(cut), float(f1)


def validation_jobs() -> Iterator[tuple]:
    for season, feature_set in product(SEASONS, FEATURE_SETS):
        for config in LOGISTIC_GRID:
            yield season, "logistic", feature_set, config
        for config in MLP_GRID:
            yield season, "mlp", feature_set, config


def validate(frame: pd.DataFrame, workers: int) -> pd.DataFrame:
    rows = Parallel(n_jobs=workers)(delayed(validate_one)(frame, *job) for job in validation_jobs())
    table = pd.DataFrame(rows).sort_values(["season", "model", "log_loss"])
    save(table, "validation.csv")
    return table


# ---------- 하루씩 결정 ----------


def expected_total(pool: np.ndarray, days: int, budget: int) -> np.ndarray:
    """남은 days일에서 k일을 고를 때 얻을 점수 합의 기댓값 (k = 0..budget).

    앞으로의 점수는 pool에서 하나씩 뽑힌다고 가정한다.
    """
    value = np.zeros(budget + 1)
    for remaining in range(1, days + 1):
        updated = value.copy()
        for k in range(1, min(budget, remaining) + 1):
            take = pool + value[k - 1]
            # 남은 날이 모두 필요하면 건너뛸 수 없다.
            updated[k] = take.mean() if k == remaining else np.maximum(take, value[k]).mean()
        value = updated
    return value


def decide_daily(scores: np.ndarray, reference: np.ndarray, budget: int) -> np.ndarray:
    """매일 저녁 다음 날 점수만 보고 할인 여부를 정한다. 나중 날의 점수는 쓰지 않는다.

    오늘 쓰는 것이 할인 1회를 아껴 두는 것보다 이득일 때만 고르고, 할인 일수는 정확히 채운다.
    """
    chosen = np.zeros(len(scores), dtype=bool)
    left = budget
    for day, score in enumerate(scores):
        after = len(scores) - day - 1
        if left == 0:
            break
        if left > after:
            chosen[day] = True
        else:
            pool = np.concatenate([reference, scores[: day + 1]])
            value = expected_total(pool, after, left)
            chosen[day] = score >= value[left] - value[left - 1]
        left -= int(chosen[day])
    return chosen


def choose_top(scores: np.ndarray, budget: int) -> np.ndarray:
    """시즌 전체 예보를 미리 안다고 가정한 비교용 선택."""
    chosen = np.zeros(len(scores), dtype=bool)
    chosen[np.argsort(-scores, kind="stable")[:budget]] = True
    return chosen


# ---------- 2단계: 시험 ----------


def reference_rows(frame: pd.DataFrame, season: str) -> pd.DataFrame:
    """점수 분포를 짐작하는 데 쓰는 전년도 같은 기간."""
    test = split_rows(frame, season, "test").index
    shift = pd.DateOffset(years=1)
    return frame.loc[test.min() - shift : test.max() - shift]


def final_scores(
    frame: pd.DataFrame, season: str, picked: pd.Series
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """학습+검증 구간으로 다시 배우고 (시험, 전년도 같은 기간)의 확률을 시드별로 돌려준다."""
    names, config = feature_names(picked["features"]), json.loads(picked["config"])
    x, y = to_arrays(split_rows(frame, season, "train", "val"), names)
    scaler = StandardScaler().fit(x)
    x = scaler.transform(x)
    test = split_rows(frame, season, "test")
    targets = [
        scaler.transform(r[names].to_numpy(float)) for r in (test, reference_rows(frame, season))
    ]
    if picked["model"] == "logistic":
        model = fit_logistic(x, y, config)
        return tuple([model.predict_proba(part)[:, 1]] for part in targets)
    nets = [train_mlp(x, y, config, seed, int(picked["epochs"]))[0] for seed in SEEDS]
    return tuple([predict_mlp(net, part) for net in nets] for part in targets)


def test_season(frame: pd.DataFrame, season: str, picks: pd.DataFrame) -> tuple:
    test = split_rows(frame, season, "test")
    y = test["solar_label"].to_numpy()
    fixed = test["is_discount_2026"].to_numpy(bool)
    budget = int(fixed.sum())
    decisions = test[["solar_label", "label_source", "is_discount_2026"]].copy()
    decisions.insert(0, "season", season)
    base = {"season": season, "budget": budget, "days": len(test), "positives": int(y.sum())}
    results = [
        {**base, "model": "random", "hits_daily": budget * y.mean()},
        {**base, "model": "weekend_rule", "hits_daily": int(y[fixed].sum())},
    ]

    reference = reference_rows(frame, season)["radiation_noon"].to_numpy()
    scores = {"radiation": ([test["radiation_noon"].to_numpy()], [reference])}
    for _, picked in picks.iterrows():
        scores[picked["model"]] = final_scores(frame, season, picked)

    for name, (on_test, on_reference) in scores.items():
        mean, mean_reference = np.mean(on_test, axis=0), np.mean(on_reference, axis=0)
        daily = decide_daily(mean, mean_reference, budget)
        row = {
            **base,
            "model": name,
            "hits_daily": int(y[daily].sum()),
            "hits_hindsight": int(y[choose_top(mean, budget)].sum()),
            "average_precision": average_precision_score(y, mean),
            "roc_auc": roc_auc_score(y, mean),
        }
        if name != "radiation":
            cut = picks.set_index("model").loc[name, "threshold"]
            row |= {"log_loss": log_loss(y, mean), "f1": f1_score(y, mean >= cut)}
        if len(on_test) > 1:
            hits = [
                int(y[decide_daily(s, r, budget)].sum())
                for s, r in zip(on_test, on_reference, strict=True)
            ]
            row |= {"seed_hits_min": min(hits), "seed_hits_max": max(hits)}
            row["seed_hits_mean"] = float(np.mean(hits))
        results.append(row)
        decisions[f"score_{name}"] = mean
        decisions[f"choose_{name}"] = daily.astype(int)
    return results, decisions


def best_picks(validation: pd.DataFrame, season: str) -> pd.DataFrame:
    rows = validation[validation["season"] == season]
    return rows.loc[rows.groupby("model")["log_loss"].idxmin()]


def test(frame: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    parts = Parallel(n_jobs=len(SEASONS))(
        delayed(test_season)(frame, season, best_picks(validation, season)) for season in SEASONS
    )
    table = pd.DataFrame([row for results, _ in parts for row in results])
    save(table, "test_metrics.csv")
    save(pd.concat([decisions for _, decisions in parts]).reset_index(), "test_decisions.csv")
    return table


def save(table: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    numbers = table.select_dtypes("number").columns
    table = table.assign(**{name: table[name].round(4) for name in numbers})
    table.to_csv(OUT / name, index=False, encoding="utf-8-sig", lineterminator="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", nargs="?", default="all", choices=["validate", "test", "all"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    frame = load_table()
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 70)

    if args.stage in ("validate", "all"):
        validation = validate(frame, args.workers)
        for season in SEASONS:
            print(
                f"\n[{season}] 고른 설정\n{best_picks(validation, season).to_string(index=False)}"
            )
    if args.stage in ("test", "all"):
        validation = pd.read_csv(OUT / "validation.csv", encoding="utf-8-sig")
        print(f"\n시험 결과\n{test(frame, validation).round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
