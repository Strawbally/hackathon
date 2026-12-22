"""Open-Meteo에서 태양광 주요 지역의 시간별 날씨 예보를 받는다.

기본: Previous Runs API (ECMWF IFS 0.25) — '전날 예보'
- https://open-meteo.com/en/docs/previous-runs-api (키 없음)
- `_previous_day1` = 유효 시각 24시간 전에 나온 예보. 할인일을 전날 고를 때 쓸 수 있는 값이다.
- 접미사 없는 값(가장 최근 예보)도 비교용으로 받는다 (`_d0`).
- 출력: data/weather/previous_runs_hourly.zip (5MB 제한 때문에 zip, pd.read_csv로 바로 읽힘)
  열: time, site, sido, radiation_d1, cloud_d1, temp_d1, precip_d1,
      radiation_d0, cloud_d0, temp_d0, precip_d0
- 시각은 한국 시간, 구간 시작 기준. 일사량·강수는 Open-Meteo에서 '그 시각까지 1시간' 값이라
  1시간 당겨 저장한다 (11:00 = 11:00~12:00). 운량·기온은 순간값이라 그대로 둔다.

옵션 --historical: 예전 Historical Forecast API 방식 (data/open_meteo_forecast_hourly.csv).
그 파일은 지금 모델이 쓰므로 이 옵션은
data/weather/historical_forecast_hourly.zip으로 따로 저장한다.

옵션 --model gfs_global: 같은 10개 지점의 GFS 전날 예보를
data/weather/previous_runs_gfs_hourly.zip으로 받는다 (ECMWF와 비교·평균용).

옵션 --strict: 48시간 전 예보(`_previous_day2`)를 받아 `*_d2` 열로 저장한다. 비어 있는 곳은
72·96시간 전 예보로 채운다. 전날 18시에 확실히 공개된 값만 쓰는 엄격한 입력용
(`_d1`의 13~14시는 다음 실행이 섞임, data/weather/README.md 1절).

실행: uv run python scripts/collect/fetch_weather.py [--historical | --model gfs_global] [--strict]
"""

import argparse
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "weather"
RAW_DIR = ROOT / "data" / "raw" / "weather"
START, END = "2024-12-01", "2026-11-30"
MODEL = "ecmwf_ifs025"  # 기본 모델. --model 로 바꿀 수 있음
OUT_NAMES = {"ecmwf_ifs025": "previous_runs_hourly", "gfs_global": "previous_runs_gfs_hourly"}

SITES = {
    "전남_나주": (35.02, 126.71),
    "전남_해남": (34.57, 126.60),
    "전북_군산": (35.97, 126.74),
    "충남_서산": (36.78, 126.45),
    "충북_청주": (36.64, 127.49),
    "경북_안동": (36.57, 128.73),
    "경남_진주": (35.18, 128.11),
    "강원_원주": (37.34, 127.92),
    "경기_수원": (37.26, 127.03),
    "서울": (37.57, 126.98),
}

# Open-Meteo 변수 → 저장 열 이름 앞부분, 1시간 당길지 여부
VARS = {
    "shortwave_radiation": ("radiation", True),
    "cloud_cover": ("cloud", False),
    "temperature_2m": ("temp", False),
    "precipitation": ("precip", True),
}


def get_json(url: str, cache: Path) -> dict:
    """URL 응답을 캐시에 저장해 두고, 있으면 캐시를 읽는다."""
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=180) as resp:
                data = json.load(io.TextIOWrapper(resp, encoding="utf-8"))
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data), encoding="utf-8")
    return data


def fetch_previous_runs(
    site: str, lat: float, lon: float, model: str = MODEL, strict: bool = False
) -> pd.DataFrame:
    # 엄격: 48시간 전 예보, 비면 72·96시간 전으로 채움. 기본: 24시간 전(d1)과 최신(d0)
    leads = ("_previous_day2", "_previous_day3", "_previous_day4") if strict else None
    hourly_vars = []
    for var in VARS:
        hourly_vars += [var + lead for lead in leads] if strict else [f"{var}_previous_day1", var]
    # 당긴 뒤 마지막 시각(11-30 23:00)을 채우려고 하루 더 받는다
    end_plus = (pd.Timestamp(END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    query = urllib.parse.urlencode(
        {
            "latitude": lat,
            "longitude": lon,
            "start_date": START,
            "end_date": end_plus,
            "hourly": ",".join(hourly_vars),
            "models": model,
            "timezone": "Asia/Seoul",
        }
    )
    url = f"https://previous-runs-api.open-meteo.com/v1/forecast?{query}"
    tag = "_strict" if strict else ""
    hourly = get_json(url, RAW_DIR / f"previous_runs_{model}{tag}_{site}.json")["hourly"]

    df = pd.DataFrame({"time": pd.to_datetime(hourly["time"])})
    if strict:
        for var, (name, shift) in VARS.items():
            s = pd.Series(hourly[var + leads[0]], dtype="float64")
            for lead in leads[1:]:
                s = s.fillna(pd.Series(hourly[var + lead], dtype="float64"))
            df[f"{name}_d2"] = s.shift(-1) if shift else s
    for suffix, api_suffix in () if strict else (("d1", "_previous_day1"), ("d0", "")):
        for var, (name, shift) in VARS.items():
            s = pd.Series(hourly[var + api_suffix], dtype="float64")
            df[f"{name}_{suffix}"] = s.shift(-1) if shift else s
    df = df[(df["time"] >= START) & (df["time"] < end_plus)]
    df.insert(1, "site", site)
    df.insert(2, "sido", site.split("_")[0])
    return df


def fetch_historical(site: str, lat: float, lon: float) -> pd.DataFrame:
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
    hourly = get_json(url, RAW_DIR / f"historical_{site}.json")["hourly"]
    return pd.DataFrame(
        {
            "time": pd.to_datetime(hourly["time"]),
            "site": site,
            "radiation": hourly["shortwave_radiation"],
            "cloud": hourly["cloud_cover"],
            "temp": hourly["temperature_2m"],
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--historical", action="store_true", help="Historical Forecast API로 받기")
    parser.add_argument(
        "--model", choices=list(OUT_NAMES), default=MODEL, help="Previous Runs 모델"
    )
    parser.add_argument("--strict", action="store_true", help="48시간 전 예보(d2)로 받기")
    args = parser.parse_args()

    name = "historical_forecast_hourly" if args.historical else OUT_NAMES[args.model]
    if args.strict:
        name = name.replace("previous_runs", "previous_runs_strict")
    frames = []
    for site, (lat, lon) in SITES.items():
        if args.historical:
            df = fetch_historical(site, lat, lon)
        else:
            df = fetch_previous_runs(site, lat, lon, args.model, args.strict)
        frames.append(df)
        print(f"{site}: {len(df)}행, 결측 {df.isna().mean().mean():.1%}")
    out = pd.concat(frames)
    out["time"] = out["time"].dt.strftime("%Y-%m-%d %H:%M")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.zip"
    out.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
        compression={"method": "zip", "archive_name": f"{name}.csv"},
    )
    print(f"저장: {path.relative_to(ROOT)} ({path.stat().st_size / 1e6:.1f}MB)")


if __name__ == "__main__":
    main()
