"""전력거래소 게시판에서 월별 송·변전설비 휴전계획 엑셀을 받는다.

받은 파일은 Git에서 제외된 data/raw/kpx/outage/에 두고, 게시 시각과 해시만 data/outage/sources.csv에
남긴다. 다음 단계는 scripts/build_outage_daily.py다.
"""

import csv
import hashlib
import html
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "kpx" / "outage"
SOURCES = ROOT / "data" / "outage" / "sources.csv"
SITE = "https://www.kpx.or.kr"
BOARD = f"{SITE}/board.es?mid=a10109030600&bid=0019"
FIRST_MONTH, LAST_MONTH = "2024-01", "2026-11"
WORKERS = 3
PAUSE_SECONDS = 0.4


def fetch(url: str) -> bytes:
    time.sleep(PAUSE_SECONDS)
    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as response:
        return response.read()


def parse_list(page: str) -> dict[str, str]:
    """목록 한 쪽에서 {계획 월: 글 번호}를 읽는다."""
    posts = {}
    for number, title in re.findall(r"(?s)list_no=(\d+)[^>]*>(.*?)</a>", page):
        month = re.search(r"(20\d\d)년\s*(\d+)월", html.unescape(title))
        if month:
            posts.setdefault(f"{month[1]}-{int(month[2]):02d}", number)
    return posts


def list_posts() -> dict[str, str]:
    posts: dict[str, str] = {}
    page = 1
    while not posts or min(posts) > FIRST_MONTH:
        found = parse_list(fetch(f"{BOARD}&nPage={page}").decode("utf-8", "replace"))
        if not found.keys() - posts.keys():
            raise ValueError(f"목록 {page}쪽에 새 글이 없습니다.")
        posts = found | posts
        page += 1
    return {month: posts[month] for month in sorted(posts) if FIRST_MONTH <= month <= LAST_MONTH}


def parse_post(page: str) -> tuple[str, str, str]:
    """(게시 시각, 엑셀 파일명, 첨부 순번). 같은 내용의 xls가 함께 있으면 xlsx를 고른다."""
    article = page.split('<article class="board_view">', 1)[1].split("</article>", 1)[0]
    plain = " ".join(re.sub("<[^>]+>", " ", article).split())
    posted = re.search(r"작성일\s*(\d{4})/(\d\d)/(\d\d)\s*(\d\d:\d\d)", plain)
    if not posted:
        raise ValueError("작성일을 찾지 못했습니다.")
    name = ""
    for token in re.findall(r"[^<>\s][^<>]*\.xlsx?(?=\s*[<(])|seq=\d+", article):
        if not token.startswith("seq="):
            name = token.strip()
        elif name.endswith(".xlsx"):
            return f"{posted[1]}-{posted[2]}-{posted[3]} {posted[4]}", name, token[4:]
    raise ValueError("xlsx 첨부를 찾지 못했습니다.")


def collect(item: tuple[str, str]) -> dict[str, str]:
    month, number = item
    page = fetch(f"{BOARD}&act=view&list_no={number}").decode("utf-8", "replace")
    posted_at, name, sequence = parse_post(page)
    path = RAW / f"{month}.xlsx"
    if not path.exists():
        raw = fetch(f"{SITE}/boardDownload.es?bid=0019&list_no={number}&seq={sequence}")
        if not raw.startswith(b"PK"):
            raise ValueError(f"{month}: 엑셀 파일이 아닙니다.")
        path.write_bytes(raw)
    return {
        "month": month,
        "posted_at": posted_at,
        "list_no": number,
        "file_name": name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    SOURCES.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(collect, list_posts().items()))
    with SOURCES.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{SOURCES.relative_to(ROOT)}: {len(rows)}개월")


if __name__ == "__main__":
    main()
