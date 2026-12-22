"""날씨 예보·달력·수요예측을 하루 한 행으로 합쳐 출력제어일 예측용 표를 만든다.

입력은 전날 18시에 이미 공개된 값만 쓴다. 설명은 data/processed/README.md에 있다.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "processed" / "curtailment_daily.csv"

DISCOUNT_HOURS = (11, 12, 13)  # 구간 시작 기준 11~14시
SOLAR_HOURS = tuple(range(9, 16))  # 9~16시

# 예보 지점이 없는 광역시는 가까운 도의 지점으로 대신한다. 제주는 제외한다.
SIDO_TO_SITE_SIDO = {
    "광주": "전남",
    "대전": "충남",
    "세종": "충남",
    "부산": "경남",
    "울산": "경남",
    "대구": "경북",
    "인천": "경기",
}
HONAM = ("전남", "전북")

WEATHER_COLUMNS = {
    "radiation_d2": "radiation",
    "cloud_d2": "cloud",
    "temp_d2": "temp",
    "precip_d2": "precip",
}

# 실적이 약 3주 뒤 공개되므로, 시험 시작일에 이미 공개된 라벨만 학습·검증에 쓴다.
LABEL_DELAY_DAYS = 21
# 시즌별 (검증 시작, 시험 시작, 시험 끝)
FOLDS = {
    "spring": ("2026-01-01", "2026-04-18", "2026-05-31"),
    "autumn": ("2026-04-18", "2026-09-05", "2026-10-31"),
}


def read_csv(path: Path, date_column: str) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", parse_dates=[date_column])


def site_weights(weights: pd.DataFrame, sites: pd.DataFrame) -> pd.Series:
    """시도별 2025년 태양광 비중을 예보 지점에 나눈다 (합 1)."""
    mainland = weights[weights["sido"] != "제주"]
    by_sido = mainland.groupby(mainland["sido"].replace(SIDO_TO_SITE_SIDO))["weight_year"].sum()
    if set(by_sido.index) != set(sites["sido"]):
        raise ValueError("시도 비중과 예보 지점의 시도가 맞지 않습니다.")
    per_sido = sites.groupby("sido")["site"].transform("count")
    result = pd.Series((sites["sido"].map(by_sido) / per_sido).to_numpy(), index=sites["site"])
    return result / result.sum()


def weighted_hourly(weather: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """지점별 예보를 시각별 가중 평균으로 줄인다."""
    selected = weather[weather["site"].isin(weights.index)]
    share = selected["site"].map(weights)
    values = (
        selected[list(WEATHER_COLUMNS)]
        .assign(precip_d2=selected["precip_d2"].clip(lower=0))
        .mul(share, axis=0)
    )
    hourly = values.groupby(selected["time"]).sum(min_count=len(weights)) / weights.sum()
    return hourly.rename(columns=WEATHER_COLUMNS)


def daily_mean(hourly: pd.DataFrame, hours: tuple[int, ...]) -> pd.DataFrame:
    selected = hourly[hourly.index.hour.isin(hours)]
    return selected.groupby(selected.index.normalize()).mean()


def weather_features(weather: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    sites = weather[["site", "sido"]].drop_duplicates()
    share = site_weights(weights, sites)
    hourly = weighted_hourly(weather, share)
    honam_sites = sites.loc[sites["sido"].isin(HONAM), "site"]
    honam = weighted_hourly(weather, share[honam_sites])

    noon = daily_mean(hourly, DISCOUNT_HOURS)
    day = daily_mean(hourly, SOLAR_HOURS)
    return pd.DataFrame(
        {
            "radiation_noon": noon["radiation"],
            "radiation_day": day["radiation"],
            "radiation_noon_honam": daily_mean(honam, DISCOUNT_HOURS)["radiation"],
            "cloud_noon": noon["cloud"],
            "temp_noon": noon["temp"],
            "precip_day": day["precip"] * len(SOLAR_HOURS),
        }
    )


def calendar_features(calendar: pd.DataFrame) -> pd.DataFrame:
    frame = calendar.set_index("date").sort_index()
    day_off = (frame["is_weekend"].eq(1) | frame["is_holiday"].eq(1)).astype(int)
    block = day_off.ne(day_off.shift()).cumsum()
    angle = 2 * np.pi * (frame.index.day_of_year.to_numpy() - 1) / 365.25
    return pd.DataFrame(
        {
            "is_saturday": frame["weekday"].eq(5).astype(int),
            "is_sunday": frame["weekday"].eq(6).astype(int),
            "is_holiday": frame["is_holiday"],
            "is_day_off": day_off,
            "day_off_run": day_off.groupby(block).transform("sum"),
            "season_sin": np.sin(angle),
            "season_cos": np.cos(angle),
        },
        index=frame.index,
    )


def demand_features(demand: pd.DataFrame) -> pd.DataFrame:
    """대상일 값은 전날 18시 공개가 확인되지 않아 쓰지 않고, 하루 이상 지난 값만 쓴다."""
    noon = daily_mean(demand.set_index("time")[["demand_forecast_mw"]], DISCOUNT_HOURS)
    series = noon["demand_forecast_mw"].asfreq("D")
    return pd.DataFrame(
        {
            "demand_noon_lag1": series.shift(1),
            "demand_noon_lag7": series.shift(7),
            "demand_noon_mean7": series.shift(1).rolling(7).mean(),
        }
    )


def split_column(dates: pd.DatetimeIndex, season: str) -> np.ndarray:
    """시간순 구분. unused는 시험 시작일에 라벨이 아직 없거나 시험 뒤인 날이다."""
    val_start, test_start, test_end = (pd.Timestamp(day) for day in FOLDS[season])
    last_known = test_start - pd.Timedelta(days=LABEL_DELAY_DAYS)
    return np.select(
        [
            dates < val_start,
            (dates >= val_start) & (dates < last_known),
            (dates >= test_start) & (dates <= test_end),
        ],
        ["train", "val", "test"],
        default="unused",
    )


def build() -> pd.DataFrame:
    labels = read_csv(DATA / "market" / "solar_curtailment_labels.csv", "date").set_index("date")
    calendar = read_csv(DATA / "calendar" / "calendar.csv", "date")
    weather = read_csv(DATA / "weather" / "previous_runs_strict_hourly.zip", "time")
    demand = read_csv(DATA / "market" / "demand_forecast_hourly.csv", "time")
    weights = pd.read_csv(DATA / "generation" / "solar_sido_weights.csv", encoding="utf-8-sig")

    if weather.duplicated(["time", "site"]).any() or demand["time"].duplicated().any():
        raise ValueError("시간별 입력에 중복이 있습니다.")

    parts = [weather_features(weather, weights), calendar_features(calendar)]
    parts.append(demand_features(demand))
    frame = labels.join(parts, how="left", validate="one_to_one")
    for season in FOLDS:
        frame[f"split_{season}"] = split_column(frame.index, season)
    fixed = calendar.set_index("date")["is_discount_2026"]
    frame["is_discount_2026"] = fixed.reindex(frame.index)

    demand_columns = [name for name in frame if name.startswith("demand_")]
    if frame.drop(columns=demand_columns).isna().any(axis=None):
        raise ValueError("날씨·달력·라벨에 결측이 있습니다.")
    if frame[demand_columns].iloc[7:].isna().any(axis=None):
        raise ValueError("수요예측에 예상하지 못한 결측이 있습니다.")
    return frame


def main() -> None:
    frame = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.round(4).to_csv(OUT, encoding="utf-8-sig", date_format="%Y-%m-%d", lineterminator="\n")
    print(f"{OUT.relative_to(ROOT)}: {len(frame)}일, {frame.shape[1]}열")
    for season in FOLDS:
        summary = frame.groupby(f"split_{season}")["solar_label"].agg(["count", "sum"])
        print(f"\n[{season}] 일수와 추정 출력제어일\n{summary}")


if __name__ == "__main__":
    main()
