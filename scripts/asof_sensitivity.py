"""시장 거래분의 평일 전환량과 7일 블록 재표집 민감도."""

import numpy as np
import pandas as pd
from asof_audit import OUT
from mlp_analysis import daily_grams


def replay(history: np.ndarray, scores: np.ndarray, slots: np.ndarray) -> np.ndarray:
    """각 행에서 팀의 42일 순차 배정을 반복한다."""
    n, k = scores.shape
    memory = np.column_stack((np.broadcast_to(history, (n, 42)), scores))
    chosen = np.zeros_like(scores, dtype=bool)
    left = slots.copy()
    for i in range(k):
        ordered = np.sort(memory[:, i : i + 42], axis=1)
        pos = (1 - left / (k - i)) * 41
        lo = pos.astype(int)
        a = ordered[np.arange(n), lo]
        b = ordered[np.arange(n), np.ceil(pos).astype(int)]
        threshold = a + (b - a) * (pos - lo)
        chosen[:, i] = (left > 0) & ((left == k - i) | (scores[:, i] >= threshold))
        left -= chosen[:, i]
    if left.any():
        raise ValueError("quota")
    return chosen


def blocks(d: pd.DataFrame, history: np.ndarray) -> np.ndarray:
    """같은 날짜의 점수·실적·고정일을 묶어 7일 단위로 복원추출한다."""
    rng = np.random.default_rng(33)
    k = len(d)
    starts = rng.integers(0, k - 6, (2000, (k + 6) // 7, 1))
    ix = (starts + np.arange(7)).reshape(2000, -1)[:, :k]
    fixed = d.fixed.to_numpy()[ix]
    n = fixed.sum(axis=1)
    picks = replay(history, d.ensemble.to_numpy()[ix], n)
    return ((picks.astype(int) - fixed) * d.actual.to_numpy()[ix]).sum(axis=1) / n


def threshold(d: pd.DataFrame) -> float:
    removed = d.fixed & ~d.ensemble_take
    added = ~d.fixed & d.ensemble_take
    gain = d.g[added].sum()
    return d.g[removed].sum() / gain if gain > 0 else np.nan


def main() -> None:
    data = pd.read_csv(OUT / "daily.csv", parse_dates=["date"])
    data["fixed"] = data.fixed.astype(bool)
    history = pd.read_csv(OUT / "history.csv")
    data["g"] = data.date.map(daily_grams()["market"])
    if data.g.isna().any():
        raise ValueError("missing grams")
    rows = []
    for (season, group), d in data.groupby(["season", "group"]):
        h = history[(history.season == season) & (history.group == group)].score.to_numpy()
        take = replay(h, d.ensemble.to_numpy()[None, :], np.array([d.fixed.sum()]))
        np.testing.assert_array_equal(take[0], d.ensemble_take)
        row = {
            "season": season,
            "group": group,
            "slots": d.fixed.sum(),
            "exchanged": (~d.fixed & d.ensemble_take).sum(),
            "break_even": threshold(d),
        }
        for col in ("fixed", "mlp_take", "cnn_take", "ensemble_take"):
            row[col + "_pct"] = d.actual[d[col]].mean()
            row[col + "_g"] = d.g[d[col]].mean()
        rows.append(row)
        row["p025"], row["p975"] = np.quantile(blocks(d, h), [0.025, 0.975])
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "sensitivity.csv", index=False, float_format="%.5f")
    print(result.round(3).to_string(index=False))
    print(result.groupby("season").mean().round(3).to_string())


if __name__ == "__main__":
    main()
