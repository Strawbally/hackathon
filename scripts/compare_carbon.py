"""기존 정책(주말·공휴일)과 모델이 고른 할인일의 탄소 감축 효율을 같은 일수로 비교한다.

발전량은 전력거래소 시장 거래분만 쓰고 PPA와 자가용(BTM) 태양광은 넣지 않는다.
충전 1kWh를 그날 저녁(18~22시)에서 낮(11~14시)으로 옮겼을 때 줄어드는 배출량을 잰다.
실제로 옮겨 간 충전량은 모르므로 1kWh당 값이 기본이고, 총량은 가정을 넣은 값이다.

실행: uv run python scripts/compare_carbon.py
가정과 결과 해석은 results/carbon_comparison/README.md에 있다.
"""

import evaluate_by_season as inputs16
import evaluate_solar11 as inputs11
import numpy as np
import pandas as pd
import train_curtailment as base
import train_solar as solar

DATA = base.ROOT / "data"
OUT = base.ROOT / "results" / "carbon_comparison"
PUBLISHED = base.ROOT / "results" / "curtailment" / "test_decisions.csv"
MINUTE = DATA / "한국전력거래소_1분단위 대한민국 발전원별 발전량_20260805.zip"
HOURLY = DATA / "generation" / "generation_hourly_20260805_20261027.csv"
FACTORS = DATA / "reference" / "emission_factors.csv"

NOON, EVENING = (11, 12, 13), (18, 19, 20, 21)
OFF_MARKET = ["태양광(PPA)", "태양광(BTM)"]
# 시간별 자료의 이름을 계수표의 이름에 맞춘다.
HOURLY_NAMES = {"무연탄": "국내탄", "LNG": "가스", "유전": "유류"}
METHODS = {
    "policy": "is_discount_2026",
    "radiation": "choose_radiation",
    "logistic": "choose_logistic",
    "mlp": "choose_mlp",
}
COLUMNS = ["solar_label", "label_source", *METHODS.values()]
SHIFT_MWH_PER_DAY = 10  # 가정. 실제로 옮겨 간 충전량은 공개되지 않았다
RESAMPLES = 5000


def intensity(generation: pd.DataFrame, factors: pd.Series) -> pd.Series:
    """발전량으로 가중평균한 시간별 탄소집약도(gCO2eq/kWh)."""
    total = generation.sum(axis=1)
    return (generation * factors[generation.columns]).sum(axis=1) / total


def spring_generation() -> pd.DataFrame:
    frame = pd.read_csv(MINUTE, encoding="utf-8-sig", parse_dates=["날짜"]).set_index("날짜")
    frame = frame.loc["2026-04-18":"2026-05-31"]
    frame = frame.drop(columns=["시장수요(PPA 및 BTM 제외)", *OFF_MARKET])
    # 음수는 양수발전의 충전이나 계측 오차라 발전량으로 세지 않는다.
    return frame.clip(lower=0).resample("h").mean()


def autumn_generation() -> pd.DataFrame:
    """'신재생·기타'에서 그날 0~5시의 최솟값을 넘는 만큼을 시장 태양광으로 본다."""
    frame = pd.read_csv(HOURLY, encoding="utf-8-sig", parse_dates=["time"]).set_index("time")
    frame = frame.loc["2026-09-05":].rename(columns=HOURLY_NAMES)
    mixed = frame.pop("신재생·기타")
    night = mixed.where(mixed.index.hour <= 5).groupby(mixed.index.normalize()).transform("min")
    floor = np.minimum(night, mixed)
    return frame.assign(**{"신에너지 및 기타": floor, "태양광(시장)": mixed - floor})


def daily_saving(hourly: pd.Series) -> pd.DataFrame:
    """그날 저녁과 낮의 평균 집약도, 그 차이(음수도 그대로 둔다)."""

    def mean(hours: tuple[int, ...]) -> pd.Series:
        part = hourly[hourly.index.hour.isin(hours)]
        return part.groupby(part.index.normalize()).mean()

    frame = pd.DataFrame({"evening": mean(EVENING), "noon": mean(NOON)})
    frame["saving"] = frame["evening"] - frame["noon"]
    return frame


def bootstrap_gain(days: pd.DataFrame, column: str) -> tuple[float, float]:
    """주 단위로 다시 뽑은 '모델 - 정책' 감축량 차이의 95% 구간(gCO2eq/kWh)."""
    week = (days.index - days.index[0]).days // 7
    sums = pd.DataFrame(
        {
            "a": days["saving"] * days[column],
            "n": days[column],
            "b": days["saving"] * days["is_discount_2026"],
            "m": days["is_discount_2026"],
        }
    )
    weeks = sums.groupby(week).sum().to_numpy()
    rng = np.random.default_rng(0)
    drawn = weeks[rng.integers(0, len(weeks), (RESAMPLES, len(weeks)))].sum(axis=1)
    drawn = drawn[(drawn[:, 1] > 0) & (drawn[:, 3] > 0)]
    low, high = np.percentile(drawn[:, 0] / drawn[:, 1] - drawn[:, 2] / drawn[:, 3], [2.5, 97.5])
    return float(low), float(high)


def curtailed_solar_saving(hits: int, picked: int, factors: pd.Series) -> float:
    """한계배출 가정: 제어일 낮은 버려질 태양광, 나머지 낮과 모든 저녁은 LNG로 충전한다."""
    return (factors["가스"] - factors["태양광(시장)"]) * hits / picked


def compare(
    season: str, model: str, picks: pd.DataFrame, saving: pd.DataFrame, factors: pd.Series
) -> tuple[list[dict], pd.DataFrame]:
    days = picks.join(saving, how="left")
    known = days.dropna(subset=["saving"])
    budget = int(days["is_discount_2026"].sum())
    best = known["saving"].nlargest(budget)
    rows = [
        {"method": "all_days", "saving": known["saving"].mean(), "evening": known["evening"].mean()}
    ]
    for method, column in METHODS.items():
        chosen, used = days[days[column] == 1], known[known[column] == 1]
        hits = int(chosen["solar_label"].sum())
        row = {
            "method": method,
            "picked": len(chosen),
            "without_data": len(chosen) - len(used),
            "control_days": hits,
            "saving": used["saving"].mean(),
            "evening": used["evening"].mean(),
            "curtailed_solar_saving": curtailed_solar_saving(hits, len(chosen), factors),
        }
        if method != "policy":
            row["gain_low"], row["gain_high"] = bootstrap_gain(known, column)
        rows.append(row)
    evening = known.loc[best.index, "evening"].mean()
    rows.append({"method": "perfect", "saving": best.mean(), "evening": evening})
    policy = next(row["saving"] for row in rows if row["method"] == "policy")
    for row in rows:
        row["saving_percent"] = row["saving"] / row["evening"] * 100
        row["gain_vs_policy"] = row["saving"] - policy
        row["gain_vs_policy_percent"] = row["gain_vs_policy"] / policy * 100
        # g/kWh x MWh = kg
        row["assumed_total_kg"] = row["saving"] * SHIFT_MWH_PER_DAY * budget
    rows = [{"season": season, "model": model, **row} for row in rows]
    days.insert(0, "model", model)
    days.insert(0, "season", season)
    return rows, days.reset_index()


def published_picks() -> dict[str, pd.DataFrame]:
    """main에 저장된 선택 결과(730일 표로 학습)."""
    table = pd.read_csv(PUBLISHED, encoding="utf-8-sig", parse_dates=["date"]).set_index("date")
    return {season: table.loc[table["season"] == season, COLUMNS] for season in base.SEASONS}


def solar11_picks() -> dict[str, pd.DataFrame]:
    """대표 모델(입력 11개)의 선택. 저장된 모델을 쓰고 다시 배우지 않는다."""
    frame = solar.load_table()
    return {season: inputs11.decide(frame, season)[COLUMNS] for season in base.SEASONS}


def inputs16_picks() -> dict[str, pd.DataFrame]:
    """이전 대표 모델(입력 16개, 계절별 학습)의 선택."""
    frame = base.load_table()
    return {season: inputs16.decide(frame, season)[COLUMNS] for season in base.SEASONS}


def main() -> None:
    factors = pd.read_csv(FACTORS, encoding="utf-8-sig", index_col="source")
    factors = factors["ipcc_lifecycle_g_per_kwh"].astype(float)
    models = {
        "inputs11": solar11_picks(),
        "inputs16": inputs16_picks(),
        "published_730": published_picks(),
    }
    generation = {"spring": spring_generation(), "autumn": autumn_generation()}
    rows, days = [], []
    for model, decisions in models.items():
        for season in base.SEASONS:
            saving = daily_saving(intensity(generation[season], factors))
            result, table = compare(season, model, decisions[season], saving, factors)
            rows += result
            days.append(table)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    for name, table in (("metrics", pd.DataFrame(rows)), ("daily", pd.concat(days))):
        numbers = table.select_dtypes("number").columns
        table[numbers] = table[numbers].round(3)
        table.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
