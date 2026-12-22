"""`_previous_day1`(전날 예보)이 어느 실행에서 왔는지 확인한다 (#19, 역할 A).

전날 18시 공지에 쓸 수 있었는지 판단하는 근거.

방법
- Single Runs API로 ECMWF IFS 0.25의 실행(00/06/12/18 UTC)을 하나씩 받아, 우리가 쓰는
  Previous Runs `_previous_day1` 값과 시각별로 대조한다. 2026-04 이후 6일, 전남_나주.
  (Single Runs는 2026-04-02 이후만 보관됨)
- '유효 시각 24시간 전 이하의 가장 최근 실행' 규칙으로 고른 실행이 맞는지 본다.
- Open-Meteo 메타데이터로 최신 실행이 시작 후 몇 시간 뒤에 공개됐는지 본다.

출력: data/weather/run_check.csv, 화면 요약
실행: uv run python scripts/check_forecast_runs.py (원본은 data/raw/weather/single_runs/에 캐시)
"""

import json
import sys
import urllib.parse
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_weather as fw  # noqa: E402

SITE = "전남_나주"
DAYS = ["2026-04-20", "2026-05-10", "2026-06-15", "2026-08-20", "2026-09-26", "2026-10-18"]
VARS = ("temperature_2m", "cloud_cover", "shortwave_radiation")
CACHE = fw.RAW_DIR / "single_runs"
META = "https://api.open-meteo.com/data/ecmwf_ifs025/static/meta.json"


def previous_day1() -> pd.DataFrame:
    """fetch_weather.py가 캐시한 Previous Runs 원본 (당기기 전, 한국 시간)."""
    raw = json.loads(
        (fw.RAW_DIR / f"previous_runs_{fw.MODEL}_{SITE}.json").read_text(encoding="utf-8")
    )["hourly"]
    return pd.DataFrame(
        {k: v for k, v in raw.items() if k != "time"}, index=pd.to_datetime(raw["time"])
    )


def single_run(init_utc: pd.Timestamp) -> pd.DataFrame:
    lat, lon = fw.SITES[SITE]
    run = init_utc.strftime("%Y-%m-%dT%H:%M")
    query = urllib.parse.urlencode(
        {
            "latitude": lat,
            "longitude": lon,
            "run": run,
            "models": fw.MODEL,
            "hourly": ",".join(VARS),
            "timezone": "Asia/Seoul",
            "forecast_days": 3,
        }
    )
    url = f"https://single-runs-api.open-meteo.com/v1/forecast?{query}"
    h = fw.get_json(url, CACHE / f"{SITE}_{run.replace(':', '')}.json")["hourly"]
    return pd.DataFrame(
        {k: v for k, v in h.items() if k != "time"}, index=pd.to_datetime(h["time"])
    )


def main() -> None:
    prev = previous_day1()
    rows = []
    for day in DAYS:
        d = pd.Timestamp(day)
        inits = [
            d - pd.Timedelta(days=b) + pd.Timedelta(hours=h) for b in (2, 1) for h in (0, 6, 12, 18)
        ]
        runs = {i: single_run(i) for i in inits if i + pd.Timedelta(hours=9) < d}
        for hour in range(9, 17):
            t = d + pd.Timedelta(hours=hour)
            t_utc = t - pd.Timedelta(hours=9)
            rule = (t_utc - pd.Timedelta(hours=24)).floor("6h")
            for var in VARS:
                target = prev.loc[t, f"{var}_previous_day1"]
                diffs = {i: abs(r.loc[t, var] - target) for i, r in runs.items() if t in r.index}
                best = min(diffs, key=diffs.get)
                rows.append(
                    {
                        "date": day,
                        "hour_kst": hour,
                        "var": var,
                        "d1": target,
                        "rule_run_utc": rule.strftime("%Y-%m-%d %HZ"),
                        "diff_rule": diffs[rule],
                        "closest_run_utc": best.strftime("%Y-%m-%d %HZ"),
                        "diff_closest": diffs[best],
                    }
                )
    df = pd.DataFrame(rows)
    out = fw.OUT_DIR / "run_check.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig", float_format="%.2f")

    tol = {"temperature_2m": 0.051, "cloud_cover": 0.51, "shortwave_radiation": 0.51}
    df["rule_exact"] = df.apply(lambda r: r.diff_rule <= tol[r["var"]], axis=1)
    df["any_exact"] = df.apply(lambda r: r.diff_closest <= tol[r["var"]], axis=1)
    print("규칙 실행과 정확히 같은 비율 (09~16시, 6일):")
    print(df.pivot_table(index="hour_kst", columns="var", values="rule_exact").round(2))
    print("\n어느 단일 실행과도 정확히 같은 비율:")
    print(df.pivot_table(index="hour_kst", columns="var", values="any_exact").round(2))

    meta = fw.get_json(META, CACHE / "meta_latest.json")  # 받은 시점의 최신 실행 한 개
    init = pd.Timestamp(meta["last_run_initialisation_time"], unit="s")
    avail = pd.Timestamp(meta["last_run_availability_time"], unit="s")
    print(
        f"\n최신 실행 {init:%Y-%m-%d %HZ}: 시작 후 "
        f"{(avail - init).total_seconds() / 3600:.1f}시간 뒤 공개 "
        f"(한국 {avail + pd.Timedelta(hours=9):%H:%M})"
    )
    print(f"저장: {out.relative_to(fw.ROOT)}")


if __name__ == "__main__":
    main()
