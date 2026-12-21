"""Open-Meteo 과거 예보(Historical Forecast API)에서 태양광 주요 지역의 시간별 날씨를 받는다.

- 키 없이 쓸 수 있는 공개 API: https://open-meteo.com/en/docs/historical-forecast-api
- 관측값이 아니라 당시 기상 모델이 내놓은 예보를 이어 붙인 값이라, '전날 알 수 있었던 날씨'에
  가깝다. (실제 하루 전 예보보다는 조금 더 정확할 수 있다.)
- 지역: 태양광 설비가 많은 전남·전북·충남·경북, 수요가 큰 수도권

출력: data/open_meteo_forecast_hourly.csv (열: time, site, radiation, cloud, temp)
"""

import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "open_meteo_forecast_hourly.csv"
START, END = "2024-12-01", "2026-12-20"

SITES = {
    "전남_나주": (35.02, 126.71),
    "전북_군산": (35.97, 126.74),
    "충남_서산": (36.78, 126.45),
    "경북_안동": (36.57, 128.73),
    "서울": (37.57, 126.98),
}


def fetch_site(lat: float, lon: float) -> pd.DataFrame:
    query = urllib.parse.urlencode(
        {
            "latitude": lat,
            "longitude": lon,
            "start_date": START,
            "end_date": END,
            "hourly": "shortwave_radiation,cloud_cover,temperature_2m",
            "timezone": "Asia/Seoul",
        }
    )
    url = f"https://historical-forecast-api.open-meteo.com/v1/forecast?{query}"
    with urllib.request.urlopen(url, timeout=120) as resp:
        hourly = json.load(io.TextIOWrapper(resp, encoding="utf-8"))["hourly"]
    return pd.DataFrame(
        {
            "time": pd.to_datetime(hourly["time"]),
            "radiation": hourly["shortwave_radiation"],
            "cloud": hourly["cloud_cover"],
            "temp": hourly["temperature_2m"],
        }
    )


def main() -> None:
    frames = []
    for name, (lat, lon) in SITES.items():
        df = fetch_site(lat, lon)
        df.insert(1, "site", name)
        frames.append(df)
        print(f"{name}: {len(df)}행, 결측 {df.isna().sum().sum()}개")
    pd.concat(frames).to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"저장: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
