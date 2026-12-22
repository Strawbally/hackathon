"""한국전력거래소 '발전원별 발전량' 오픈API에서 일별·시간별 발전원별 발전량을 받는다.

- 인증키: 프로젝트 루트 .env 의 KPX_API_KEY (일반 인증키 Decoding 값)
- 한 번 호출 = 하루치. 개발계정은 하루 100회 한도라서 --limit 로 하루 호출 수를 제한한다.
- 이미 받은 날짜(data/raw/kpx/YYYYMMDD.json)는 건너뛴다.
  같은 명령을 매일 다시 실행하면 이어받는다.
- 다 받은 날짜를 모아 data/raw/kpx_generation.csv 로 합친다.
- --export 를 주면 --start ~ --end 중 받은 날짜를 시간별 표로 바꿔
  data/generation/generation_hourly_<첫날>_<마지막날>.csv 로 저장한다.
  (time 은 구간 시작 기준: tradeNo 01 = 00:00~01:00, 값은 발전원별 거래량 MWh)

사용 예 (프로젝트 루트에서):
    python scripts/collect/fetch_kpx_generation.py                      # 기본: 2025년 4월 + 12월
    python scripts/collect/fetch_kpx_generation.py --start 20250101 --end 20251231
    python scripts/collect/fetch_kpx_generation.py --start 20260805 --end 20261130 --export
"""

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "kpx"
CSV_PATH = ROOT / "data" / "raw" / "kpx_generation.csv"
BASE_URL = "https://apis.data.go.kr/B552115/PvAmountByPwrGen/getPvAmountByPwrGen"
EXPORT_DIR = ROOT / "data" / "generation"
# API가 주는 발전원 8개 (fuelTpCd). 태양광·풍력은 '신재생·기타'에 묶여 있다.
FUEL_COLUMNS = ["원자력", "유연탄", "무연탄", "LNG", "유전", "양수", "수력", "신재생·기타"]

# 기본 기간: 계절 차이를 보기 위해 봄(4월)과 겨울(12월) 한 달씩
DEFAULT_RANGES = [("20250401", "20250430"), ("20251201", "20251231")]


def load_api_key() -> str:
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line.startswith("KPX_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
                if key:
                    return key
    sys.exit(
        "인증키가 없습니다. .env 파일에 다음 한 줄을 넣어 주세요:\n"
        "KPX_API_KEY=공공데이터포털_일반인증키(Decoding)"
    )


def daterange(start: str, end: str) -> Iterator[str]:
    d = datetime.strptime(start, "%Y%m%d").date()
    last = datetime.strptime(end, "%Y%m%d").date()
    while d <= last:
        yield d.strftime("%Y%m%d")
        d += timedelta(days=1)


def call_api(key: str, ymd: str, page: int) -> dict:
    params = {
        "serviceKey": key,
        "pageNo": page,
        "numOfRows": 1000,
        "dataType": "json",
        "tradeYmd": ymd,
    }
    url = BASE_URL + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=30) as resp:
        text = resp.read().decode("utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError as err:
        # 키 오류 등은 JSON 대신 XML 로 오는 경우가 있다 (키는 출력하지 않음)
        raise RuntimeError("JSON이 아닌 응답: " + text[:300]) from err


def extract_items(data: dict) -> tuple[list, int]:
    header = data.get("response", data).get("header", {})
    body = data.get("response", data).get("body", {})
    code = str(header.get("resultCode", ""))
    if code not in ("00", "0", ""):
        raise RuntimeError(f"API 오류 {code}: {header.get('resultMsg')}")
    items = body.get("items") or {}
    items = items.get("item", []) if isinstance(items, dict) else items
    if isinstance(items, dict):
        items = [items]
    return items or [], int(body.get("totalCount") or 0)


def fetch_day(key: str, ymd: str) -> tuple[list, int]:
    """하루치 전체를 받는다. (항목 목록, 사용한 호출 수)"""
    rows, page, calls = [], 1, 0
    while True:
        data = call_api(key, ymd, page)
        calls += 1
        items, total = extract_items(data)
        rows.extend(items)
        if not items or len(rows) >= total:
            return rows, calls
        page += 1


def build_csv() -> int:
    files = sorted(RAW_DIR.glob("*.json"))
    rows = []
    for f in files:
        rows.extend(json.loads(f.read_text(encoding="utf-8")))
    if not rows:
        return 0
    fields = sorted({k for r in rows for k in r})
    with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return len(files)


def export_hourly(start: str, end: str) -> Path | None:
    """받은 날짜를 time × 발전원(MWh) 표로 바꿔 data/generation/ 에 저장한다."""
    days = [d for d in daterange(start, end) if (RAW_DIR / f"{d}.json").exists()]
    if not days:
        print("내보낼 날짜가 없습니다.")
        return None

    table: dict[str, dict[str, float]] = {}
    for ymd in days:
        for r in json.loads((RAW_DIR / f"{ymd}.json").read_text(encoding="utf-8")):
            hour = datetime.strptime(r["tradeYmd"], "%Y%m%d") + timedelta(
                hours=int(r["tradeNo"]) - 1
            )
            fuel = r["fuelTpCd"]
            if fuel not in FUEL_COLUMNS:
                sys.exit(f"모르는 발전원 '{fuel}' ({ymd}). FUEL_COLUMNS 를 확인하세요.")
            table.setdefault(hour.strftime("%Y-%m-%d %H:%M"), {})[fuel] = float(r["amgo"])

    gaps = [t for t, v in table.items() if len(v) != len(FUEL_COLUMNS)]
    missing_hours = len(days) * 24 - len(table)
    path = EXPORT_DIR / f"generation_hourly_{days[0]}_{days[-1]}.csv"
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["time", *FUEL_COLUMNS])
        for t in sorted(table):
            w.writerow([t, *(table[t].get(f, "") for f in FUEL_COLUMNS)])
    print(
        f"내보내기: {len(days)}일, {len(table)}시간 → {path.relative_to(ROOT)} "
        f"(빠진 시간 {missing_hours}개, 발전원이 빠진 시간 {len(gaps)}개)"
    )
    return path


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--start", help="시작일 YYYYMMDD")
    ap.add_argument("--end", help="종료일 YYYYMMDD")
    ap.add_argument(
        "--limit", type=int, default=95, help="이번 실행의 최대 호출 수 (개발계정 하루 100회)"
    )
    ap.add_argument(
        "--export", action="store_true", help="받은 날짜를 data/generation/ 에 시간별 표로 저장"
    )
    args = ap.parse_args()

    if bool(args.start) != bool(args.end):
        sys.exit("--start 와 --end 는 같이 지정해 주세요.")
    ranges = [(args.start, args.end)] if args.start else DEFAULT_RANGES

    key = load_api_key()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    todo = [d for s, e in ranges for d in daterange(s, e) if not (RAW_DIR / f"{d}.json").exists()]
    todo = [d for d in todo if d < date.today().strftime("%Y%m%d")]
    print(f"받을 날짜 {len(todo)}일 (이미 받은 날짜는 건너뜀), 이번 실행 호출 한도 {args.limit}회")

    calls = 0
    for i, ymd in enumerate(todo, 1):
        if calls >= args.limit:
            print(
                f"\n호출 한도에 도달했습니다. 남은 {len(todo) - i + 1}일은 "
                "내일 같은 명령으로 이어받으세요."
            )
            break
        try:
            rows, used = fetch_day(key, ymd)
        except (urllib.error.URLError, RuntimeError) as e:
            print(f"[{i}/{len(todo)}] {ymd} 실패: {e}")
            if "LIMITED" in str(e).upper() or "22" in str(e)[:12]:
                print("하루 호출 한도를 넘은 것 같습니다. 내일 다시 실행하세요.")
                break
            continue
        calls += used
        if rows:
            (RAW_DIR / f"{ymd}.json").write_text(
                json.dumps(rows, ensure_ascii=False), encoding="utf-8"
            )
        print(f"[{i}/{len(todo)}] {ymd}: {len(rows)}건")
        time.sleep(0.2)

    days = build_csv()
    print(f"\n완료: 지금까지 {days}일치 → {CSV_PATH.relative_to(ROOT)}")
    if args.export:
        if not args.start:
            sys.exit("--export 는 --start, --end 와 같이 써 주세요.")
        export_hourly(args.start, args.end)


if __name__ == "__main__":
    main()
