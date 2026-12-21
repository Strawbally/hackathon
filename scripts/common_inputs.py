"""두 파이프라인(scripts/, ev-pilot/)이 같이 쓸 공용 입력과 정답값 (#19).

결정 시각 가정: 할인일 D는 **D-1 18시**에 정한다. 그때 알 수 있는 것만 입력에 넣는다.

입력 (D-1 18시에 알 수 있는 것)
  - 날씨: data/weather/previous_runs_hourly.zip 의 `_d1`(하루 전 예보)만. `_d0`는 쓰지 않는다.
    11·12·13시(구간 시작 기준 = 11~14시) 평균. 일사량·운량은 태양광 지역 9곳, 기온은 서울.
  - 달력: data/calendar/calendar.csv (주말·공휴일). 요일·연중 날짜.
  - 실적(어제 감축률 등)은 넣지 않는다. 어제 18~22시 실적은 18시에 아직 없다.

정답값 = 낮 충전 감축률(%) = 100 × (저녁 − 낮) / 저녁 탄소집약도
  - 낮 11~14시, 저녁 18~22시 (구간 시작 11·12·13시, 18~21시)
  - 배출계수: data/reference/emission_factors.csv 의 IPCC 전과정 값 (태양광 48)
  - 범위 두 가지
      all    : 1분 자료 전체 (시장 밖 태양광 PPA·BTM 포함). 2024-12-01 ~ 2026-08-04
      market : 시장 거래분만. 2026-08-04까지는 1분 자료에서 PPA·BTM을 뺀 값,
               2026-08-05 ~ 10-27은 B의 발전원별 거래량(API)에서 계산
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MINUTE_ZIP = DATA / "한국전력거래소_1분단위 대한민국 발전원별 발전량_20260805.zip"
WEATHER = DATA / "weather" / "previous_runs_hourly.zip"
CALENDAR = DATA / "calendar" / "calendar.csv"
FACTORS = DATA / "reference" / "emission_factors.csv"
API_GEN = DATA / "generation" / "generation_hourly_20260805_20261027.csv"

NOON = [11, 12, 13]  # 11~14시 할인 시간
EVENING = [18, 19, 20, 21]  # 18~22시 충전 피크
OFF_MARKET = ["태양광(PPA)", "태양광(BTM)"]
# B의 API 발전원 8개 → 1분 자료 발전원 이름 (배출계수 찾기용). 신재생·기타는 따로 나눈다.
API_TO_MINUTE = {
    "원자력": "원자력",
    "유연탄": "유연탄",
    "무연탄": "국내탄",
    "LNG": "가스",
    "유전": "유류",
    "양수": "양수",
    "수력": "수력",
}


def emission_factors() -> pd.Series:
    """발전원 이름 → gCO2/kWh (D가 정리한 IPCC 전과정 값)."""
    ef = pd.read_csv(FACTORS, encoding="utf-8-sig")
    return ef.set_index("source")["ipcc_lifecycle_g_per_kwh"].astype(float)


def daily_cut(ci: pd.Series) -> pd.Series:
    """시간별 탄소집약도 → 날짜별 낮 충전 감축률(%). 낮·저녁 시간이 하나라도 빠지면 NaN."""
    hour = ci.index.hour
    date = ci.index.normalize()
    day = ci[np.isin(hour, NOON)].groupby(date[np.isin(hour, NOON)]).agg(["mean", "count"])
    eve = ci[np.isin(hour, EVENING)].groupby(date[np.isin(hour, EVENING)]).agg(["mean", "count"])
    day_mean = day["mean"].where(day["count"] == len(NOON))
    eve_mean = eve["mean"].where(eve["count"] == len(EVENING))
    return (100 * (eve_mean - day_mean) / eve_mean).rename("cut")


def minute_targets() -> pd.DataFrame:
    """1분 자료 → 날짜별 감축률 (all, market). 1시간에 1분 값이 57개 미만이면 그 시간은 버린다."""
    ef = emission_factors()
    cols = list(ef.index)
    df = pd.read_csv(MINUTE_ZIP, encoding="utf-8-sig", parse_dates=["날짜"])
    df = df.drop_duplicates("날짜").set_index("날짜")[cols].clip(lower=0)
    hourly = df.resample("h").mean()
    enough = df.iloc[:, 0].resample("h").count() >= 57
    hourly = hourly[enough]
    out = {}
    for case, use in (("all", cols), ("market", [c for c in cols if c not in OFF_MARKET])):
        g = hourly[use]
        out[case] = daily_cut((g * ef[use]).sum(axis=1) / g.sum(axis=1))
    return pd.DataFrame(out).loc[:"2026-08-04"]  # 08-05는 저녁 자료가 없음


def api_market_targets() -> pd.Series:
    """B의 API 거래량 → 날짜별 시장 거래분 감축률. 신재생·기타는 0~4시 평균을 기준선으로 나눈다."""
    ef = emission_factors()
    g = pd.read_csv(API_GEN, encoding="utf-8-sig", parse_dates=["time"]).set_index("time")
    renew = g["신재생·기타"]
    night = renew[renew.index.hour <= 4]
    base = night.groupby(night.index.normalize()).mean()
    base = pd.Series(renew.index.normalize().map(base), index=renew.index).clip(upper=renew)
    solar = renew - base  # 기준선보다 늘어난 만큼 = 시장 태양광 추정 (B README 제안 방식)
    co2 = sum(g[a] * ef[m] for a, m in API_TO_MINUTE.items())
    co2 = co2 + base * ef["신에너지 및 기타"] + solar * ef["태양광(시장)"]
    total = g[list(API_TO_MINUTE)].sum(axis=1) + renew
    return daily_cut(co2 / total)


def targets() -> pd.DataFrame:
    """날짜별 정답값. market은 08-04까지 1분 자료, 그 뒤는 API로 이어 붙인다."""
    t = minute_targets()
    api = api_market_targets()
    t["market_source"] = "minute"
    extra = pd.DataFrame({"market": api, "market_source": "api"})
    return pd.concat([t, extra.loc["2026-08-05":]]).rename_axis("date")


def features() -> pd.DataFrame:
    """날짜별 입력. D-1 18시에 알 수 있는 것만."""
    w = pd.read_csv(WEATHER, parse_dates=["time"])
    w = w[w["time"].dt.hour.isin(NOON)]
    w["date"] = w["time"].dt.normalize()
    solar = w[w["sido"] != "서울"]
    feats = {}
    for name, col in (("sun", "radiation_d1"), ("cloud", "cloud_d1")):
        wide = solar.groupby(["date", "site"])[col].mean().unstack()
        feats.update({f"{name}_{s}": wide[s] for s in wide.columns})
    temp = w[w["sido"] == "서울"].groupby("date")["temp_d1"].mean()
    x = pd.DataFrame(feats)
    x["temp_seoul"] = temp
    x["temp_gap19"] = (temp - 19).abs()  # 냉난방 수요의 대리값 (ev-pilot과 같음)

    cal = pd.read_csv(CALENDAR, encoding="utf-8-sig", parse_dates=["date"]).set_index("date")
    x = x.join(cal[["weekday", "is_weekend", "is_holiday"]], how="inner")
    x["rest"] = (x.pop("is_weekend") | x.pop("is_holiday")).astype(int)
    weekday = x.pop("weekday")
    x["sat"] = (weekday == 5).astype(int)
    x["sunday"] = (weekday == 6).astype(int)
    angle = 2 * np.pi * (x.index.day_of_year - 1) / 365.25
    x["doy_sin"], x["doy_cos"] = np.sin(angle), np.cos(angle)
    return x.rename_axis("date")


def sun_rule(x: pd.DataFrame) -> pd.Series:
    """비교용 단순 규칙: 태양광 지역 9곳의 낮 평균 일사량 예보."""
    return x.filter(regex="^sun_").mean(axis=1)


def calendar() -> pd.DataFrame:
    return pd.read_csv(CALENDAR, encoding="utf-8-sig", parse_dates=["date"]).set_index("date")


def curtailment_days() -> set[pd.Timestamp]:
    c = pd.read_csv(DATA / "market" / "curtailment_days.csv", encoding="utf-8-sig")
    return set(pd.to_datetime(c["date"]))
