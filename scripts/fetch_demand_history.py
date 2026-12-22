"""전력거래소 육지 하루전 발전계획용 수요예측의 과거 주간표를 받아 시간별 CSV로 만든다.

기존 data/market/demand_forecast_2024_mar_nov.csv 앞의 기간을 채운다. 받은 화면은
data/raw/demand/에 저장해 두고 다시 받지 않는다.

    uv run python scripts/fetch_demand_history.py
"""

import csv
import re
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "raw" / "demand"
OUT = ROOT / "data" / "extended" / "demand_forecast_2021_2024.csv"
URL = "https://www.kpx.or.kr/pssInland.es?mid=a10404090100&issue_date={end}"
NEXT = ROOT / "data" / "market" / "demand_forecast_2024_mar_nov.csv"
START, END = date(2021, 4, 24), date(2024, 2, 29)
LAST_PAGE = date(2024, 3, 7)  # 기존 파일과 겹치는 한 주는 값이 같은지 확인하는 데만 쓴다.


def week_page(end: date) -> str:
    path = CACHE / f"demand-{end}.html"
    if path.exists():
        return path.read_text(encoding="utf-8")
    time.sleep(0.6)
    with urlopen(URL.format(end=end), timeout=35) as response:
        text = response.read().decode("utf-8")
    parse_week(text, end)  # 잘못된 화면은 저장하지 않는다.
    path.write_text(text, encoding="utf-8")
    return text


def parse_week(text: str, end: date) -> dict[str, int]:
    """조회일을 포함한 7일의 1h~24h를 KST 구간 시작 시각으로 바꾼다."""
    days = [end - timedelta(days=n) for n in range(6, -1, -1)]
    headers = re.findall(r'<th scope="col">(\d{2}\.\d{2})<br', text)
    if (
        f"{end:%Y년 %m월 %d일} 거래분" not in text
        or headers != [day.strftime("%m.%d") for day in days]
        or "단위 : MW" not in text
    ):
        raise ValueError(f"{end} 화면의 날짜나 단위가 다릅니다.")
    result: dict[str, int] = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", text, re.S):
        cells = re.findall(r"<td>(.*?)</td>", row, re.S)
        if not cells or not re.fullmatch(r"\d+h", cells[0]):
            continue
        hour = int(cells[0][:-1]) - 1
        for day, cell in zip(days, cells[1:], strict=True):
            value = int(cell.strip().replace(",", ""))
            stamp = f"{day} {hour:02}:00"
            if not 0 <= hour < 24 or value <= 0 or stamp in result:
                raise ValueError(f"{stamp} 값이 잘못됐거나 겹칩니다.")
            result[stamp] = value
    if len(result) != 7 * 24:
        raise ValueError(f"{end} 주간표가 비어 있습니다.")
    return result


def check_overlap(values: dict[str, int]) -> int:
    """기존 파일과 겹치는 시각의 값이 모두 같은지 확인한다."""
    with NEXT.open(encoding="utf-8-sig", newline="") as file:
        known = {row["time"]: float(row["demand_forecast_mw"]) for row in csv.DictReader(file)}
    shared = values.keys() & known.keys()
    if not shared or any(values[stamp] != known[stamp] for stamp in shared):
        raise ValueError("기존 수요예측 파일과 값이 다릅니다.")
    return len(shared)


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    values: dict[str, int] = {}
    end = LAST_PAGE
    while end >= START:
        values.update(parse_week(week_page(end), end))
        end -= timedelta(days=7)
    shared = check_overlap(values)
    first, last = START.isoformat(), END.isoformat()
    rows = sorted((k, v) for k, v in values.items() if first <= k[:10] <= last)
    if len(rows) != ((END - START).days + 1) * 24:
        raise ValueError("빠진 시각이 있습니다.")
    with OUT.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["time", "demand_forecast_mw"])
        writer.writerows(rows)
    print(f"{OUT.relative_to(ROOT)}: {len(rows)}시간, {rows[0][0]} ~ {rows[-1][0]}")
    print(f"기존 파일과 겹치는 {shared}시간의 값이 모두 같음")


if __name__ == "__main__":
    main()
