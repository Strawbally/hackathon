"""수급 입력 3개(태양광 설비 용량, 어림 수요, 태양광 비중)를 계산한다.

공용 표 data/processed/curtailment_daily.csv는 바꾸지 않고, 학습할 때 이 값을 붙여 쓴다.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
YEAR_2024 = DATA / "market" / "solar_training" / "sources"
CALENDAR_FILES = [YEAR_2024 / "calendar_2024.csv", DATA / "calendar" / "calendar.csv"]
DEMAND_FILES = [YEAR_2024 / "demand_hourly.csv", DATA / "market" / "demand_forecast_hourly.csv"]
CAPACITY_FILE = DATA / "market" / "solar_audit" / "market_solar_capacity_2024_2025.csv"

NOON_HOURS = (11, 12, 13)  # 구간 시작 기준 11~14시
CAPACITY_LAG_MONTHS = 2  # 설비 용량이 공개되기까지 걸린다고 가정한 기간
SAME_TYPE_DAYS = 4


def read_all(paths: list[Path], key: str, columns: list[str]) -> pd.DataFrame:
    """여러 기간의 파일을 이어 붙인다. 겹치는 행은 값이 모두 같을 때만 하나로 합친다."""
    frames = [
        pd.read_csv(path, encoding="utf-8-sig", parse_dates=[key])[[key, *columns]]
        for path in paths
    ]
    frame = pd.concat(frames).drop_duplicates().set_index(key).sort_index()
    if frame.index.has_duplicates:
        raise ValueError(f"{[path.name for path in paths]}에서 겹치는 행의 값이 서로 다릅니다.")
    return frame


def capacity_by_month(capacity: pd.Series, last: pd.Period) -> pd.Series:
    """자료가 끝난 뒤의 달은 마지막 12개월의 평균 증가량으로 늘려 추정한다."""
    growth = (capacity.iloc[-1] - capacity.iloc[-13]) / 12
    months = pd.period_range(capacity.index[0], last, freq="M")
    ahead = np.maximum(np.arange(len(months)) - len(capacity) + 1, 0)
    return capacity.reindex(months).ffill() + growth * ahead


def expected_demand(demand: pd.Series, day_off: pd.Series) -> pd.Series:
    """대상일의 11~14시 수요를 같은 유형(평일/휴일)인 지난 4일의 평균으로 어림한다."""
    noon = demand[demand.index.hour.isin(NOON_HOURS)]
    noon = noon.groupby(noon.index.normalize()).mean()
    frame = pd.DataFrame({"demand": noon, "day_off": day_off}).dropna()
    return frame.groupby("day_off")["demand"].transform(
        lambda values: values.shift(1).rolling(SAME_TYPE_DAYS).mean()
    )


def balance_features(radiation: pd.Series) -> pd.DataFrame:
    """radiation(11~14시 일사량 예보)의 날짜마다 수급 입력 3개를 구한다."""
    calendar = read_all(CALENDAR_FILES, "date", ["is_weekend", "is_holiday"])
    demand = read_all(DEMAND_FILES, "time", ["demand_forecast_mw"])["demand_forecast_mw"]
    capacity = pd.read_csv(CAPACITY_FILE, encoding="utf-8-sig", index_col="month")["month_end_mw"]
    capacity.index = pd.PeriodIndex(capacity.index, freq="M")

    months = radiation.index.to_period("M") - CAPACITY_LAG_MONTHS
    solar = capacity_by_month(capacity, months.max()).reindex(months).to_numpy()
    expected = expected_demand(demand, calendar.max(axis=1)).reindex(radiation.index)
    result = pd.DataFrame(
        {
            "solar_capacity_mw": solar,
            "demand_noon_expected": expected,
            "solar_ratio_noon": solar * radiation / 1000 / expected,
        }
    )
    if result.isna().any(axis=None):
        raise ValueError("수급 입력에 결측이 있습니다.")
    return result.round(4)
