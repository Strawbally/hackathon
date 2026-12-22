"""날씨 예보·달력·수요예측을 하루 한 행으로 합쳐 출력제어일 예측용 표를 만든다.

입력은 전날 18시에 이미 공개된 값만 쓴다. 설명은 docs/preprocessing-guide.md에 있다.
먼저 scripts/build_solar_labels.py로 라벨을 만들어 둬야 한다.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "processed" / "curtailment_daily.csv"

# 같은 형식의 자료로 기간을 늘릴 때는 목록에 파일을 추가한다. 겹치는 시각이 있으면 오류가 난다.
CALENDAR_FILES = [
    DATA / "calendar" / "calendar_2024_mar_nov.csv",
    DATA / "calendar" / "calendar.csv",
]
WEATHER_FILES = [
    DATA / "market" / "solar_training" / "sources" / "ecmwf_ifs025_2024.csv.zip",
    DATA / "weather" / "previous_runs_strict_hourly.zip",
]
DEMAND_FILES = [
    DATA / "market" / "demand_forecast_2024_mar_nov.csv",
    DATA / "market" / "demand_forecast_hourly.csv",
]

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

# 시즌별 (검증 시작, 시험 시작, 시험 끝)
FOLDS = {
    "spring": ("2026-01-01", "2026-04-18", "2026-05-31"),
    "autumn": ("2026-04-18", "2026-09-05", "2026-10-31"),
}


def read_csv(path: Path, date_column: str) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", parse_dates=[date_column])


def read_all(paths: list[Path], date_column: str, keys: list[str]) -> pd.DataFrame:
    """여러 기간의 파일을 이어 붙이고 겹치는 행이 없는지 확인한다."""
    frame = pd.concat([read_csv(path, date_column) for path in paths], ignore_index=True)
    if frame.duplicated(keys).any():
        raise ValueError(f"{[path.name for path in paths]}에 겹치는 {keys}가 있습니다.")
    return frame.sort_values(keys, ignore_index=True)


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


def split_column(known: pd.Series, season: str) -> np.ndarray:
    """시간순 구분. 시험 시작 전에 공개된 라벨만 train·val에 넣고 나머지는 unused로 둔다."""
    dates = known.index
    val_start, test_start, test_end = (pd.Timestamp(day) for day in FOLDS[season])
    published = (known < test_start).to_numpy()
    return np.select(
        [
            published & (dates < val_start),
            published & (dates >= val_start) & (dates < test_start),
            (dates >= test_start) & (dates <= test_end),
        ],
        ["train", "val", "test"],
        default="unused",
    )


def build() -> pd.DataFrame:
    calendar = read_all(CALENDAR_FILES, "date", ["date"])
    weather = read_all(WEATHER_FILES, "time", ["time", "site"])
    demand = read_all(DEMAND_FILES, "time", ["time"])
    weights = pd.read_csv(DATA / "generation" / "solar_sido_weights.csv", encoding="utf-8-sig")
    labels = read_csv(DATA / "curtailment" / "solar_labels.csv", "date").set_index("date")
    labels["label_known_date"] = pd.to_datetime(labels["label_known_date"])

    # 달력에 있는 날이 표의 기간이 된다.
    frame = labels.reindex(pd.DatetimeIndex(calendar["date"], name="date"))
    parts = [
        weather_features(weather, weights),
        calendar_features(calendar),
        demand_features(demand),
    ]
    # 수요의 선행 7일은 계산에만 사용하고 달력에 있는 날짜만 차례로 결합한다.
    for part in parts:
        frame = frame.join(part, how="left", validate="one_to_one")
    for season in FOLDS:
        frame[f"split_{season}"] = split_column(frame["label_known_date"], season)
    fixed = calendar.set_index("date")["is_discount_2026"]
    frame["is_discount_2026"] = fixed.reindex(frame.index)

    # 마지막 공지 뒤의 날은 라벨이 언제 확정되는지 알 수 없어 label_known_date가 비어 있다.
    if frame.drop(columns="label_known_date").isna().any(axis=None):
        raise ValueError("날씨·달력·수요예측·라벨에 결측이 있습니다.")
    return frame


def main() -> None:
    frame = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    numbers = frame.select_dtypes("number").columns
    frame[numbers] = frame[numbers].round(4)
    frame.to_csv(OUT, encoding="utf-8-sig", date_format="%Y-%m-%d", lineterminator="\n")
    print(f"{OUT.relative_to(ROOT)}: {len(frame)}일, 날짜 포함 {frame.shape[1] + 1}열")
    for season in FOLDS:
        summary = frame.groupby(f"split_{season}")["solar_label"].agg(["count", "sum"])
        print(f"\n[{season}] 일수와 추정 출력제어일\n{summary}")


if __name__ == "__main__":
    main()
