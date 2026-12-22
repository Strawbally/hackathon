"""17개 시도의 일평균 기온 예보(48시간 전, ECMWF)를 만든다. 전력 사용량 가중 기온 실험용.

기존 10개 지점은 data/weather/previous_runs_strict_hourly.zip의 temp_d2를 그대로 쓰고,
빠진 8개 시도만 fetch_weather.py와 같은 방식(비면 72·96시간 전 예보로 채움)으로 받는다.
좌표는 EV-Pilot-weather/sites.csv의 값과 같다.

출력: data/usage/sido_temperature_d2_daily.csv (date + 시도 17열, °C)
실행: uv run python scripts/fetch_sido_temperature.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_weather as fw  # noqa: E402

NEW_SITES = {
    "인천": (37.46, 126.71),
    "부산": (35.18, 129.08),
    "대구": (35.87, 128.60),
    "대전": (36.35, 127.38),
    "광주": (35.16, 126.85),
    "울산": (35.54, 129.31),
    "세종": (36.48, 127.29),
    "제주": (33.50, 126.53),
}


def main() -> None:
    # 기온만 받으므로, 네 변수를 모두 담은 기존 캐시와 섞이지 않게 폴더를 나눈다
    fw.VARS = {"temperature_2m": ("temp", False)}
    fw.RAW_DIR = fw.RAW_DIR / "temperature_only"
    frames = [
        fw.fetch_previous_runs(site, *xy, strict=True)[["time", "sido", "temp_d2"]]
        for site, xy in NEW_SITES.items()
    ]
    old = pd.read_csv(fw.OUT_DIR / "previous_runs_strict_hourly.zip", parse_dates=["time"])
    w = pd.concat([old[["time", "sido", "temp_d2"]], *frames])
    assert w["temp_d2"].notna().all(), "72·96시간 전 예보로도 채우지 못한 시각이 있습니다"
    daily = w.groupby([w["time"].dt.normalize().rename("date"), "sido"])["temp_d2"].mean()
    out = daily.unstack()
    path = fw.ROOT / "data" / "usage" / "sido_temperature_d2_daily.csv"
    out.to_csv(path, encoding="utf-8-sig", float_format="%.3f")
    print(f"저장: {path.name} {out.shape[0]}일 × {out.shape[1]}개 시도")
    print(out.mean().round(1).to_string())


if __name__ == "__main__":
    main()
