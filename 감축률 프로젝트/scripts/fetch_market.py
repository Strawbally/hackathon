"""전력거래소 육지 SMP, 하루전 발전계획용 수요예측, 비중앙 출력제어 실적 수집."""

import argparse
import csv
import html
import json
import re
import time
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/market"
CACHE = ROOT / "data/raw/market"
START, END = date(2024, 12, 1), date(2026, 11, 30)
KPX = "https://www.kpx.or.kr/"
BOARD = KPX + "board.es?mid=a10109050000&bid=0216"
API = "https://apis.data.go.kr/B552115/SmpWithForecastDemand/getSmpWithForecastDemand"
WEEK = {
    "smp": (KPX + "smpInland.es?mid=a10606080100", "원/kWh"),
    "demand": (KPX + "pssInland.es?mid=a10404090100", "MW"),
}
DAY = re.compile(r"(\d{4})년\s*(\d+)월\s*(\d+)일")
# 글 본문이 이미지인 실적 공지는 직접 판독했다. 일자와 사유만 사용한다.
IMAGE_POSTS = {
    "78671": date(2026, 11, 24),
    "78672": date(2026, 11, 26),
    "78673": date(2026, 11, 27),
    "78674": date(2026, 11, 28),
}


def page(name: str, url: str, offline: bool, refresh: bool = False) -> str:
    path = CACHE / f"{name}.html"
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    if offline:
        raise FileNotFoundError(path)
    time.sleep(0.6)
    with urlopen(url, timeout=35) as response:
        raw = response.read()
    text = raw.decode("utf-8")
    if "전력거래소" not in text or "</html>" not in text.lower():
        raise ValueError(f"{name} 조회 실패")
    path.write_bytes(raw)
    return text


def week_values(text: str, end: date, unit: str) -> dict[str, Decimal]:
    """조회일을 포함한 7일의 1h~24h를 KST 구간 시작으로 변환한다."""
    days = [end - timedelta(days=n) for n in range(6, -1, -1)]
    headers = re.findall(r'<th scope="col">(\d{2}\.\d{2})<br', text)
    if (
        f"{end:%Y년 %m월 %d일} 거래분" not in text
        or headers != [d.strftime("%m.%d") for d in days]
        or f"단위 : {unit}" not in text
    ):
        raise ValueError(f"{end} 날짜 또는 단위 불일치 ({unit})")
    result = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", text, re.S):
        cells = re.findall(r"<td>(.*?)</td>", row, re.S)
        if not cells or not re.fullmatch(r"\d+h", cells[0]):
            continue
        hour = int(cells[0][:-1]) - 1
        if not 0 <= hour < 24:
            raise ValueError(cells[0])
        for day, cell in zip(days, cells[1:], strict=True):
            stamp = f"{day} {hour:02}:00"
            value = Decimal(cell.strip().replace(",", ""))
            if not value.is_finite() or (unit == "MW" and value <= 0) or stamp in result:
                raise ValueError(f"{stamp} 중복 또는 잘못된 값")
            result[stamp] = value
    if len(result) != 168:
        raise ValueError(f"{end} 주간표 누락 ({unit})")
    return result


def hourly(offline: bool) -> dict[str, dict[str, Decimal]]:
    data = {key: {} for key in WEEK}
    end = END
    while end >= START:
        for key, (url, unit) in WEEK.items():
            text = page(f"{key}-{end}", f"{url}&issue_date={end}", offline)
            for stamp, value in week_values(text, end, unit).items():
                if stamp[:10] >= START.isoformat():
                    data[key][stamp] = value
        end -= timedelta(days=7)
    expected = ((END - START).days + 1) * 24
    if data["smp"].keys() != data["demand"].keys() or len(data["smp"]) != expected:
        raise ValueError("시간별 자료 길이 또는 날짜 불일치")
    return data


def check_api(day: date, data: dict[str, dict[str, Decimal]], offline: bool) -> None:
    """과거 날짜 한 건의 육지 가격과 수요 24쌍을 공식 주간표와 비교한다."""
    ymd = day.strftime("%Y%m%d")
    path = CACHE / f"api-{ymd}.json"
    if path.exists():
        raw = path.read_text(encoding="utf-8")
    else:
        if offline:
            raise FileNotFoundError(path)
        env = (ROOT / ".env").read_text(encoding="utf-8-sig")
        match = re.search(r"(?m)^KPX_API_KEY=([^\r\n]+)", env)
        key = match[1].strip().strip("\"'") if match else ""
        if not key:
            raise ValueError(".env에 KPX_API_KEY를 설정하세요.")
        params = urlencode(dict(serviceKey=key, pageNo=1, numOfRows=100, dataType="json", date=ymd))
        try:
            with urlopen(API + "?" + params, timeout=30) as response:
                raw = response.read().decode("utf-8-sig")
        except (URLError, TimeoutError, ValueError):
            raise RuntimeError("공공데이터포털 조회 실패. 승인과 한도를 확인하세요.") from None
        if key in raw or "servicekey" in raw.lower():
            raise ValueError("인증 정보가 포함될 수 있는 응답은 저장하지 않습니다.")
    response = json.loads(raw)["response"]
    if str(response["header"]["resultCode"]) not in {"0", "00"}:
        raise ValueError("API 오류. 인증 상태와 한도를 확인하세요.")
    items = response["body"]["items"]
    if isinstance(items, dict):
        items = items["item"]
    rows = [row for row in items if row["areaName"] == "육지"]
    if len(rows) != 24 or {int(row["hour"]) for row in rows} != set(range(1, 25)):
        raise ValueError(f"{day} 육지 24시간 조회 실패")
    for row in rows:
        stamp = f"{day} {int(row['hour']) - 1:02}:00"
        if str(row["date"]) != ymd or any(
            Decimal(str(row[field])) != data[key][stamp]
            for field, key in [("smp", "smp"), ("mlfd", "demand")]
        ):
            raise ValueError(f"{stamp} API와 주간표 불일치")
    if not path.exists():
        path.write_text(raw, encoding="utf-8")
    print(f"{day} API와 주간표 일치 (육지 24시간)")


def notice_ids(offline: bool, refresh: bool) -> dict[str, date]:
    """실적 공지 중 제목에 시행일이 있는 육지 게시물만 고른다."""
    result = {}
    number = 1
    while True:
        text = page(f"board-{number}", f"{BOARD}&nPage={number}", offline, refresh)
        posts = re.findall(r"""goView\('(\d+)'\); return false;">\s*([^<]+)""", text)
        if not posts or f"""class="active" onclick="goPage('{number}');""" not in text:
            raise ValueError(f"게시판 {number}쪽 확인 필요")
        older = False
        for post_id, title in posts:
            match = DAY.search(title)
            if not match or "육지" not in title or "실적" not in title:
                continue
            day = date(*map(int, match.groups()))
            if START <= day <= END:
                result[post_id] = day
            elif day < START:
                older = True
        if older:
            return result
        number += 1


def event_note(text: str, post_id: str, day: date) -> str | None:
    article = text.split('<article class="board_view">', 1)[1].split("</article>", 1)[0]
    content = " ".join(html.unescape(re.sub("<[^>]+>", " ", article)).split())
    dates = {date(*map(int, group)) for group in DAY.findall(content)}
    if dates != {day} or not content.startswith("육지 출력제어 실적"):
        raise ValueError(f"제목과 시행일 확인 필요 {post_id}")
    if "모두 취소" in content or "출력제어 없음" in content:
        return None
    if IMAGE_POSTS.get(post_id) == day and "<img" in article:
        return "전력망 제약 (이미지 공지)"
    if "시행하고" not in content or "시행일" not in content or "제어사유" not in content:
        raise ValueError(f"시행 여부 확인 필요 {post_id}")
    reason = content.split("제어사유")[-1].split("※")[0].replace(" ", "")
    causes = [s for s in ("전력망", "전력수급") if s + "제약" in reason]
    if not causes:
        raise ValueError(f"제어사유 확인 필요 {post_id}")
    return " 및 ".join(causes) + " 제약"


def events(offline: bool, refresh: bool) -> list[tuple[date, str, str, str]]:
    result = {}
    posts = notice_ids(offline, refresh)
    for post_id in sorted(posts, key=int):
        day = posts[post_id]
        url = f"{BOARD}&act=view&list_no={post_id}"
        note = event_note(page(f"post-{post_id}", url, offline), post_id, day)
        if note:
            if day in result and result[day][2] != note:
                raise ValueError(f"{day} 공지 간 사유 불일치")
            result[day] = (day, "육지", note, url)
    if not result:
        raise ValueError("출력제어 실적이 없습니다.")
    return sorted(result.values())


def save(filename: str, header: list[str], rows: list) -> None:
    path = OUT / filename
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    temp.replace(path)
    print(f"{filename} {len(rows):,}행")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="캐시만 사용")
    mode.add_argument("--refresh-board", action="store_true", help="게시판 목록 갱신")
    parser.add_argument(
        "--check-api", type=date.fromisoformat, help="교차 검증할 거래일 YYYY-MM-DD"
    )
    args = parser.parse_args()
    if args.check_api and not START <= args.check_api <= END:
        parser.error(f"검증 날짜 범위 {START} ~ {END}")
    CACHE.mkdir(parents=True, exist_ok=True)
    data = hourly(args.offline)
    if args.check_api:
        check_api(args.check_api, data, args.offline)
    days = events(args.offline, args.refresh_board)
    OUT.mkdir(parents=True, exist_ok=True)
    save("smp_hourly.csv", ["time", "smp_land"], sorted(data["smp"].items()))
    save(
        "demand_forecast_hourly.csv", ["time", "demand_forecast_mw"], sorted(data["demand"].items())
    )
    save("curtailment_days.csv", ["date", "region", "note", "source_url"], days)


if __name__ == "__main__":
    main()
