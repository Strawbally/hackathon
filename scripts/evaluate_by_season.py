"""train_curtailment.py의 봄·가을 모델을 배워 맞힘, 놓침, 헛경보로 따로 채점한다.

기준값은 시즌마다 검증 구간에서 F1이 가장 높은 값이다. 시험 구간은 보지 않는다.

실행: uv run python scripts/evaluate_by_season.py
"""

import argparse

import numpy as np
import pandas as pd
import train_curtailment as base
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score

OUT = base.ROOT / "results" / "main_by_season"


def score(y: np.ndarray, predicted: np.ndarray) -> dict:
    hits, called = int(y[predicted].sum()), int(predicted.sum())
    return {
        "predicted_days": called,
        "detected": hits,
        "missed": int(y.sum()) - hits,
        "false_alarms": called - hits,
        "f1": 2 * hits / (called + y.sum()),
    }


def evaluate(
    frame: pd.DataFrame, days: pd.DataFrame, validation: pd.DataFrame, season: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = days["solar_label"].to_numpy(int)
    val = base.split_rows(frame, season, "val")
    cuts = base.best_picks(validation, season).set_index("model")["threshold"].to_dict()
    cuts["radiation"], _ = base.best_threshold(
        val["solar_label"].to_numpy(int), val["radiation_noon"].to_numpy()
    )
    predicted = {"day_off_rule": frame.loc[days.index, "is_day_off"].to_numpy(bool)}
    table = days[["season", "solar_label", "label_source"]].copy()
    rows = []
    for model in ("day_off_rule", "radiation", "logistic", "mlp"):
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=6)
    frame = base.load_table()
    base.OUT = OUT  # results/curtailment의 기존 결과를 덮어쓰지 않는다
    validation = base.validate(frame, parser.parse_args().workers)
    parts = Parallel(n_jobs=2)(
        delayed(base.test_season)(frame, season, base.best_picks(validation, season))
        for season in base.SEASONS
    )
    pd.set_option("display.width", 200, "display.max_columns", 20)
    for season, (_, days) in zip(base.SEASONS, parts, strict=True):
        metrics, predictions = evaluate(frame, days, validation, season)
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
