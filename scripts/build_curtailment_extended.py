"""2021-05-03부터 2026-11-30까지 GFS 예보 하나로 만든 출력제어일 학습표를 만든다.

열과 계산 방법은 scripts/preprocess_curtailment.py와 같다. 예보만 ECMWF 대신
이틀 전 00UTC에 실행한 GFS를 전 기간에 쓴다. 설명은 data/extended/README.md에 있다.

    uv run python scripts/build_curtailment_extended.py
"""

import argparse
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import preprocess_curtailment as team

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FOLDER = DATA / "extended"
RAW_WEATHER = DATA / "raw" / "gfs"
WEATHER = FOLDER / "gfs_d2_hourly.csv.zip"
OUT = FOLDER / "curtailment_daily_2021_2026.csv"
OFFICIAL_ZIP = DATA / "market" / "solar_audit" / "source" / "kpx-20260930.zip"

DAYS = pd.date_range("2021-05-03", "2026-11-30", name="date")
TEAM_LABEL_START = pd.Timestamp("2024-01-01")
# 팀 정답의 2024년 11월 이전 날짜와 같은 값. 실제 공개일은 확인하지 못했다.
ASSUMED_KNOWN_DATE = pd.Timestamp("2024-12-06")
FIRST_LEAD, LAST_LEAD = 48, 55
SITE_COUNT = 10


def hourly_from_bucket(average: pd.DataFrame) -> pd.DataFrame:
    """6시간마다 다시 시작하는 누적 평균을 1시간 평균으로 푼다. 열은 예보 시간(lead)이다."""
    result = {}
    for lead in average.columns[1:]:
        hours = (lead - 1) % 6 + 1
        total = average[lead] * hours
        result[lead] = total if hours == 1 else total - average[lead - 1] * (hours - 1)
    return pd.DataFrame(result)


def to_hourly(raw: pd.DataFrame) -> pd.DataFrame:
    """예보 원본을 팀의 시간별 예보와 같은 모양(KST, 구간 시작 기준)으로 바꾼다."""
    keys = ["run_utc", "site"]
    wide = raw.pivot(index=keys, columns="lead_hour")
    leads = list(range(FIRST_LEAD, LAST_LEAD + 1))
    if list(wide["temp"].columns) != leads or wide.isna().any(axis=None):
        raise ValueError("예보 원본에 빠진 시각이 있습니다.")
    interval = {
        "radiation_d2": hourly_from_bucket(wide["radiation_avg"]).clip(lower=0),
        "cloud_d2": hourly_from_bucket(wide["cloud_avg"]).clip(0, 100),
        "precip_d2": wide["precip_rate"][leads[1:]] * 3600,
    }
    # 구간 값은 끝나는 시각에, 기온은 그 시각에 기록돼 있어 구간 시작 시각으로 맞춘다.
    columns = {name: frame.rename(columns=lambda h: h - 1) for name, frame in interval.items()}
    columns["temp_d2"] = wide["temp"][leads[:-1]]
    frame = pd.concat({name: part.stack() for name, part in columns.items()}, axis=1).round(3)
    frame = frame.rename_axis([*keys, "lead_hour"]).reset_index()
    frame["time"] = frame["run_utc"] + pd.to_timedelta(frame["lead_hour"] + 9, unit="h")
    frame["sido"] = frame["site"].str.split("_").str[0]
    order = ["time", "site", "sido", "radiation_d2", "cloud_d2", "temp_d2", "precip_d2"]
    return frame[order].sort_values(["time", "site"], ignore_index=True)


def pack_weather() -> None:
    files = sorted(RAW_WEATHER.glob("gfs_*.csv"))
    raw = pd.concat(
        [pd.read_csv(path, encoding="utf-8-sig", parse_dates=["run_utc"]) for path in files]
    )
    to_hourly(raw).to_csv(
        WEATHER,
        index=False,
        encoding="utf-8-sig",
        date_format="%Y-%m-%d %H:%M",
        lineterminator="\n",
        compression={"method": "zip", "archive_name": WEATHER.stem},
    )
    print(f"{WEATHER.relative_to(ROOT)}: 원본 {len(files)}개월")


def official_noon_days(path: Path) -> pd.DatetimeIndex:
    """공식 실적에서 11~14시에 육지 태양광이 제어된 날. 시간 열은 끝나는 시각이다."""
    with ZipFile(path) as archive:
        names = [name for name in archive.namelist() if "육지" in name and "태양광" in name]
        if len(names) != 1:
            raise ValueError(f"육지 태양광 파일이 하나가 아닙니다: {names}")
        raw = pd.read_csv(io.BytesIO(archive.read(names[0])), encoding="cp949")
    if raw["누적 시행회차"].tolist() != list(range(1, len(raw) + 1)):
        raise ValueError("누적 시행회차가 이어지지 않습니다.")
    noon = raw[[f"{hour + 1}시" for hour in team.DISCOUNT_HOURS]].eq("출력제어").any(axis=1)
    return pd.DatetimeIndex(pd.to_datetime(raw.loc[noon, "일자"]))


def build_labels() -> pd.DataFrame:
    recent = team.read_csv(DATA / "curtailment" / "solar_labels.csv", "date").set_index("date")
    recent["label_known_date"] = pd.to_datetime(recent["label_known_date"])
    controlled = official_noon_days(OFFICIAL_ZIP)
    same = recent[recent["label_source"] == "official"]
    if not np.array_equal(same.index.isin(controlled), same["solar_label"].eq(1)):
        raise ValueError("공식 실적과 팀 정답이 다릅니다.")
    older = pd.DataFrame(index=DAYS[DAYS < TEAM_LABEL_START])
    older["solar_label"] = older.index.isin(controlled).astype(int)
    older["label_source"] = "official"
    older["label_known_date"] = ASSUMED_KNOWN_DATE
    return pd.concat([older, recent]).reindex(DAYS)


def build(weather: pd.DataFrame) -> pd.DataFrame:
    if len(weather) != len(DAYS) * len(team.SOLAR_HOURS) * SITE_COUNT:
        raise ValueError("예보 행 수가 기간과 맞지 않습니다.")
    calendar = team.read_all(
        [FOLDER / "calendar_2021_2024.csv", *team.CALENDAR_FILES], "date", ["date"]
    )
    demand = team.read_all(
        [FOLDER / "demand_forecast_2021_2024.csv", *team.DEMAND_FILES], "time", ["time"]
    )
    weights = pd.read_csv(DATA / "generation" / "solar_sido_weights.csv", encoding="utf-8-sig")
    frame = build_labels()
    for part in (
        team.weather_features(weather, weights),
        team.calendar_features(calendar),
        team.demand_features(demand),
    ):
        frame = frame.join(part, how="left", validate="one_to_one")
    for season in team.FOLDS:
        frame[f"split_{season}"] = team.split_column(frame["label_known_date"], season)
    frame["is_discount_2026"] = calendar.set_index("date")["is_discount_2026"]
    if frame.drop(columns="label_known_date").isna().any(axis=None):
        raise ValueError("예보·달력·수요예측·정답에 결측이 있습니다.")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pack-weather", action="store_true", help="data/raw/gfs를 다시 묶는다")
    if parser.parse_args().pack_weather:
        pack_weather()
    frame = build(team.read_csv(WEATHER, "time"))
    numbers = frame.select_dtypes("number").columns
    frame[numbers] = frame[numbers].round(4)
    frame.to_csv(OUT, encoding="utf-8-sig", date_format="%Y-%m-%d", lineterminator="\n")
    print(f"{OUT.relative_to(ROOT)}: {len(frame)}일, 날짜 포함 {frame.shape[1] + 1}열")
    print(frame.groupby(frame.index.year)["solar_label"].agg(["size", "sum"]).to_string())


if __name__ == "__main__":
    main()
