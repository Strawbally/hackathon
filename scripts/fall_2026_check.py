"""2026년 가을 할인 기간을 오픈API 시간별 데이터로 검증한다.

1분 단위 파일은 2026-08-05까지뿐이라, 가을(9~10월)은 전력거래소 오픈API(발전원별 발전량,
scripts/fetch_kpx_generation.py)로 받은 시간별 거래량을 쓴다. 이 API에는 시장 밖 태양광(PPA·BTM)이
없으므로 '시장 거래분만' 기준으로만 비교한다.

API의 '신재생·기타'에는 태양광(배출 거의 0)과 연료전지·바이오 등(배출 있음)이 섞여 있다.
그날 새벽(0~5시) 값을 태양광이 없는 바닥값으로 보고, 그보다 늘어난 만큼을 태양광으로 나눈다.

순서
  1. 2025년 API 61일과 1분 데이터(시장 거래분만)의 날마다 감축률이 맞는지 확인
  2. 1분 데이터(2024-12 ~ 2026-08, 시장 거래분만)로 학습, API로 만든 2026년 가을 감축률로 시험
출력: results/fall_2026_summary.txt
"""

import json
from pathlib import Path

import discount_day_forecast as base
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "kpx"
OUT = ROOT / "results" / "fall_2026_summary.txt"

API_EF = {
    "원자력": 12,
    "LNG": 490,
    "유연탄": 820,
    "무연탄": 820,
    "유전": 650,
    "양수": 0,
    "수력": 24,
}
# '신재생·기타' 중 새벽 바닥값(연료전지·바이오 등). 1분 데이터의 '신에너지 및 기타'와 같은 값
RENEW_BASE_EF = 490
SOLAR_EF = 48


def load_api() -> pd.DataFrame:
    rows = []
    for path in sorted(RAW_DIR.glob("*.json")):
        rows += json.loads(path.read_text(encoding="utf-8"))
    df = pd.DataFrame(rows)
    df["amgo"] = df["amgo"].astype(float)
    hour = df["tradeNo"].astype(int) - 1  # tradeNo 01 = 00:00~01:00
    df["time"] = pd.to_datetime(df["tradeYmd"]) + pd.to_timedelta(hour, unit="h")
    return df.pivot_table(index="time", columns="fuelTpCd", values="amgo", aggfunc="sum")


def api_carbon_intensity(wide: pd.DataFrame) -> pd.Series:
    renew = wide["신재생·기타"]
    night = renew[wide.index.hour <= 5].groupby(wide.index[wide.index.hour <= 5].normalize()).min()
    floor = pd.Series(wide.index.normalize().map(night), index=wide.index).clip(upper=renew)
    solar = renew - floor
    co2 = sum(wide[f] * ef for f, ef in API_EF.items()) + floor * RENEW_BASE_EF + solar * SOLAR_EF
    total = wide[list(API_EF)].sum(axis=1) + renew
    return co2 / total


def main() -> None:
    lines = ["2026년 가을 검증 (시장 거래분만 기준)", ""]

    # 1분 데이터(시장 거래분만)로 학습 표 만들기
    d = base.build_table()
    d["cut"] = d["cut_market"]
    d["prev_cut"] = d["cut"].shift(1)

    # API 감축률
    api_cut = base.daily_cut(api_carbon_intensity(load_api()))

    # 1) 겹치는 날짜에서 두 데이터가 맞는지
    both = pd.concat([d["cut"], api_cut.rename("api")], axis=1, join="inner").dropna()
    lines += [
        f"1) 1분 데이터 vs API, 겹치는 {len(both)}일 (2025년 4월·12월)",
        f"   평균 감축률 1분 {both['cut'].mean():.1%} | API {both['api'].mean():.1%}"
        f" | 날마다 차이 평균 {(both['cut'] - both['api']).abs().mean() * 100:.1f}%p"
        f" | 상관 {both.corr().iloc[0, 1]:.2f}",
        "",
    ]

    # 2) 가을 시험 표: 날씨·달력은 1분 표와 같은 방식, 감축률은 API
    fall = api_cut[api_cut.index >= "2026-09-01"].rename("cut").to_frame()
    weather = base.weather_features()
    fall = fall.join(weather, how="inner")
    fall["month"] = fall.index.month
    doy = fall.index.day_of_year
    fall["doy_sin"] = base.np.sin(2 * base.np.pi * doy / 365.25)
    fall["doy_cos"] = base.np.cos(2 * base.np.pi * doy / 365.25)
    fall["off"] = ((fall.index.day_of_week >= 5) | fall.index.isin(base.HOLIDAYS)).astype(int)
    fall["prev_cut"] = fall["cut"].shift(1)
    fall["rad_noon_change"] = fall["rad_noon"] - weather["rad_noon"].shift(1).reindex(fall.index)
    fall = fall.dropna()

    train = d.dropna()
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(train[base.FEATURES], train["cut"])
    fall["weather_linear"] = model.predict(fall[base.FEATURES])
    fall["monthly_mean"] = fall["month"].map(train.groupby("month")["cut"].mean())
    fall["yesterday"] = fall["prev_cut"]

    lines.append(
        f"2) 가을 시험: {fall.index.min():%Y-%m-%d} ~ {fall.index.max():%Y-%m-%d} ({len(fall)}일)"
    )
    names = {
        "monthly_mean": "월 평균 (AI 없음)",
        "yesterday": "어제 값 그대로 (AI 없음)",
        "weather_linear": "날씨 + 선형회귀",
    }
    for col, name in names.items():
        err = (fall[col] - fall["cut"]).abs().mean()
        corr = fall[[col, "cut"]].corr().iloc[0, 1]
        lines.append(f"   {name:<20} 평균 오차 {err * 100:4.1f}%p | 실제와 상관 {corr:.2f}")

    fixed = fall[fall["off"] == 1]
    n = len(fixed)
    lines += ["", f"3) 할인일 고르기: 가을 주말·공휴일 {n}일과 같은 일수"]

    def row(name: str, sel: pd.DataFrame) -> str:
        a = sel["cut"]
        return f"   {name:<24} 평균 감축 {a.mean():.1%} | 10% 미만인 날 {(a < 0.1).mean():3.0%}"

    lines.append(row("아무 날 (가을 평균)", fall))
    lines.append(row("고정 할인일 (현재 방식)", fixed))
    for col in ("yesterday", "weather_linear"):
        lines.append(row(names[col], fall.nlargest(n, col)))
    lines.append(row("완벽 예보 (상한)", fall.nlargest(n, "cut")))

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
