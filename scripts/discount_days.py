"""봄·가을 시험 구간을 나누고, 정책과 같은 일수로 하루씩 할인일을 고른다.

탄소 비교(compare_carbon.py)에서 기존 정책과 조건을 맞추는 데 쓴다. 예측 모델과는 관계없다.
"""

import numpy as np
import pandas as pd

SEASONS = ("spring", "autumn")


def test_rows(frame: pd.DataFrame, season: str) -> pd.DataFrame:
    return frame[frame[f"split_{season}"] == "test"]


def reference_rows(frame: pd.DataFrame, season: str) -> pd.DataFrame:
    """점수 분포를 짐작하는 데 쓰는 전년도 같은 기간."""
    test = test_rows(frame, season).index
    shift = pd.DateOffset(years=1)
    return frame.loc[test.min() - shift : test.max() - shift]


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
