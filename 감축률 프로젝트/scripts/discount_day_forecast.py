"""시장 밖 태양광(PPA·BTM)까지 넣은 탄소집약도로 '낮 충전 감축률'을 날마다 계산하고,
날씨 예보로 그 값을 예측해 전기차 낮 충전 할인일을 고르는 방식들을 비교한다.

입력
  - data/한국전력거래소_1분단위 대한민국 발전원별 발전량_20260805.zip (2024-12-01 ~ 2026-08-05)
  - data/open_meteo_forecast_hourly.csv (scripts/fetch_weather.py 로 받음)
출력
  - results/forecast_summary.txt : 요약
  - results/forecast_daily.csv   : 날짜별 실제 감축률과 방법별 예측값

정의
  - 탄소집약도(gCO2/kWh) = Σ(발전원별 발전량 × 배출계수) / Σ발전량, 1시간 평균
  - 낮 충전 감축률 = 1 − (11~14시 평균 탄소집약도) / (18~22시 평균 탄소집약도)
    정부의 봄·가을 낮 충전 할인 시간(11~14시)에 맞췄다. 저녁은 18~22시(18,19,20,21시 구간).
  - 배출계수: scripts/carbon_intensity.py 와 같은 IPCC 전과정 중앙값. 양수는 저장 설비라 0.
  - 시험 기간: 2026-01-01 이후. 모델은 그 전 데이터로만 학습한다.
"""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results"
MINUTE_ZIP = DATA / "한국전력거래소_1분단위 대한민국 발전원별 발전량_20260805.zip"
WEATHER = DATA / "open_meteo_forecast_hourly.csv"
TEST_START = pd.Timestamp("2026-01-01")

EF = {
    "수력": 24,
    "유류": 650,
    "유연탄": 820,
    "원자력": 12,
    "양수": 0,
    "가스": 490,
    "국내탄": 820,
    "태양광(시장)": 48,
    "풍력": 11,
    "신에너지 및 기타": 490,
    "태양광(PPA)": 48,
    "태양광(BTM)": 48,
}
MARKET = [c for c in EF if c not in ("태양광(PPA)", "태양광(BTM)")]

# 할인 기간 안팎을 가리기 위한 공휴일 (대체공휴일·임시공휴일 포함)
HOLIDAYS = pd.to_datetime(
    [
        "2024-12-25", "2025-01-01", "2025-01-27", "2025-01-28", "2025-01-29", "2025-01-30",
        "2025-03-01", "2025-03-03", "2025-05-05", "2025-05-06", "2025-06-03", "2025-06-06",
        "2025-08-15", "2025-10-03", "2025-10-05", "2025-10-06", "2025-10-07", "2025-10-08",
        "2025-10-09", "2025-12-25", "2026-01-01", "2026-02-16", "2026-02-17", "2026-02-18",
        "2026-03-01", "2026-03-02", "2026-05-05", "2026-05-24", "2026-05-25", "2026-06-03",
        "2026-06-06", "2026-08-15", "2026-08-17", "2026-09-24", "2026-09-25", "2026-09-26",
        "2026-09-28", "2026-10-03", "2026-10-05", "2026-10-09",
    ]
)  # fmt: skip
DISCOUNT_MONTHS = [3, 4, 5, 9, 10]  # 봄·가을


def hourly_generation() -> pd.DataFrame:
    with zipfile.ZipFile(MINUTE_ZIP) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), encoding="utf-8-sig", parse_dates=["날짜"])
    return df.set_index("날짜")[list(EF)].clip(lower=0).resample("h").mean()


def carbon_intensity(gen: pd.DataFrame, cols: list[str]) -> pd.Series:
    g = gen[cols]
    return (g * pd.Series(EF)[cols]).sum(axis=1) / g.sum(axis=1)


def daily_cut(ci: pd.Series) -> pd.Series:
    frame = ci.to_frame("ci")
    frame["date"] = frame.index.normalize()
    hour = frame.index.hour
    day = frame[(hour >= 11) & (hour <= 13)].groupby("date")["ci"].mean()
    evening = frame[(hour >= 18) & (hour <= 21)].groupby("date")["ci"].mean()
    return 1 - day / evening


def weather_features() -> pd.DataFrame:
    w = pd.read_csv(WEATHER, parse_dates=["time"])
    w["date"] = w["time"].dt.normalize()
    noon = w[w["time"].dt.hour.between(11, 13)]
    solar_sites = w["site"] != "서울"
    feats = pd.DataFrame(
        {
            "rad_noon": noon[noon["site"] != "서울"].groupby("date")["radiation"].mean(),
            "cloud_noon": noon[noon["site"] != "서울"].groupby("date")["cloud"].mean(),
            "rad_day": w[solar_sites].groupby("date")["radiation"].sum() / 4,
            "rad_noon_min_site": noon.groupby(["date", "site"])["radiation"].mean()
            .unstack().drop(columns="서울").min(axis=1),
            "temp_mean": w[w["site"] == "서울"].groupby("date")["temp"].mean(),
            "temp_max": w[w["site"] == "서울"].groupby("date")["temp"].max(),
        }
    )  # fmt: skip
    return feats


def build_table() -> pd.DataFrame:
    gen = hourly_generation()
    d = pd.DataFrame(
        {
            "cut": daily_cut(carbon_intensity(gen, list(EF))),
            "cut_market": daily_cut(carbon_intensity(gen, MARKET)),
        }
    )
    d = d.join(weather_features(), how="inner")
    d["month"] = d.index.month
    doy = d.index.day_of_year
    d["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    d["off"] = ((d.index.day_of_week >= 5) | d.index.isin(HOLIDAYS)).astype(int)
    d["prev_cut"] = d["cut"].shift(1)
    # 전날 날씨 대비 변화: 어제 흐렸는데 내일 맑으면 감축률이 크게 바뀐다
    d["rad_noon_change"] = d["rad_noon"] - d["rad_noon"].shift(1)
    return d.dropna()


FEATURES = [
    "rad_noon", "cloud_noon", "rad_day", "rad_noon_min_site", "temp_mean", "temp_max",
    "doy_sin", "doy_cos", "off", "prev_cut", "rad_noon_change",
]  # fmt: skip


def predict(d: pd.DataFrame) -> pd.DataFrame:
    train, test = d[d.index < TEST_START], d[d.index >= TEST_START]
    pred = pd.DataFrame(index=test.index)
    pred["actual"] = test["cut"]
    pred["monthly_mean"] = test["month"].map(train.groupby("month")["cut"].mean())
    pred["yesterday"] = test["prev_cut"]
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(train[FEATURES], train["cut"])
    pred["weather_linear"] = ridge.predict(test[FEATURES])
    gbm = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_depth=3, min_samples_leaf=15, random_state=0
    )
    gbm.fit(train[FEATURES], train["cut"])
    pred["weather_gbm"] = gbm.predict(test[FEATURES])
    pred["off"] = test["off"]
    pred["month"] = test["month"]
    return pred


def pick_days(pred: pd.DataFrame, pool: pd.Series, score: str, n: int) -> pd.DataFrame:
    return pred[pool].nlargest(n, score)


def summarize(d: pd.DataFrame, pred: pd.DataFrame) -> list[str]:
    lines = [
        "낮(11~14시) 충전 감축률 예측과 할인일 고르기 비교",
        f"학습: {d.index.min():%Y-%m-%d} ~ {TEST_START - pd.Timedelta(days=1):%Y-%m-%d} "
        f"({(d.index < TEST_START).sum()}일) | 시험: {pred.index.min():%Y-%m-%d} ~ "
        f"{pred.index.max():%Y-%m-%d} ({len(pred)}일)",
        "",
        "1) 감축률 예측 정확도 (시험 기간)",
    ]
    methods = {
        "monthly_mean": "월 평균 (AI 없음)",
        "yesterday": "어제 값 그대로 (AI 없음)",
        "weather_linear": "날씨 + 선형회귀",
        "weather_gbm": "날씨 + 부스팅 트리",
    }
    for col, name in methods.items():
        err = (pred[col] - pred["actual"]).abs().mean()
        corr = pred[[col, "actual"]].corr().iloc[0, 1]
        lines.append(f"   {name:<20} 평균 오차 {err * 100:4.1f}%p | 실제와 상관 {corr:.2f}")

    lines += ["", "2) 할인일 고르기 (같은 일수, 같은 할인율 가정. 숫자는 고른 날의 평균 감축률)"]
    season = pred["month"].isin(DISCOUNT_MONTHS)
    fixed = pred[season & (pred["off"] == 1)]
    n = len(fixed)
    lines.append(f"   시험 기간 중 고정 할인일(봄·가을 주말·공휴일): {n}일")

    def row(name: str, sel: pd.DataFrame) -> str:
        a = sel["actual"]
        return (
            f"   {name:<28} 평균 감축 {a.mean():.1%} | 10% 미만인 날 {(a < 0.1).mean():3.0%}"
            f" | 20% 이상 {(a >= 0.2).mean():3.0%}"
        )

    lines.append(row("아무 날 (시험 기간 평균)", pred))
    lines.append(row("고정 할인일 (현재 방식)", fixed))
    pools = (("같은 달 안에서", season), ("시험 기간 전체에서", pred["actual"].notna()))
    for pool_name, pool in pools:
        lines.append(f"   [{pool_name} {n}일 고르기]")
        for col in ("yesterday", "weather_linear", "weather_gbm", "actual"):
            label = "완벽 예보 (상한)" if col == "actual" else methods[col]
            lines.append(row(label, pick_days(pred, pool, col, n)))

    full = d["cut"]
    market = d["cut_market"]
    lines += [
        "",
        "3) 참고: 시장 거래분만 셀 때와 시장 밖 태양광까지 셀 때 (전체 기간 평균 감축률)",
        f"   시장 거래분만 {market.mean():.1%} | PPA·BTM 포함 {full.mean():.1%}",
    ]
    return lines


def main() -> None:
    d = build_table()
    pred = predict(d)
    lines = summarize(d, pred)
    OUT.mkdir(exist_ok=True)
    (OUT / "forecast_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pred.round(4).to_csv(OUT / "forecast_daily.csv", encoding="utf-8-sig")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
