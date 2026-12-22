"""육지 출력제어 실적 공지 172건의 본문과 용량표 이미지를 받아 목록으로 정리한다.

용량표는 이미지라 값은 여기서 읽지 않는다. 받은 파일은 Git에서 제외된 data/raw/에 둔다.
"""

import csv
import html
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
DAYS = ROOT / "data" / "market" / "curtailment_days.csv"
CACHE = ROOT / "data" / "raw" / "market" / "notices"
OUT = ROOT / "data" / "curtailment" / "notices.csv"
WORKERS = 3
PAUSE_SECONDS = 0.6


def download(url: str, path: Path) -> bytes:
    """캐시가 있으면 다시 받지 않는다."""
    if path.exists():
        return path.read_bytes()
    time.sleep(PAUSE_SECONDS)
    with urlopen(url, timeout=35) as response:
        raw = response.read()
    path.write_bytes(raw)
    return raw


def parse_notice(text: str) -> dict[str, str]:
    article = text.split('<article class="board_view">', 1)[1].split("</article>", 1)[0]
    plain = " ".join(html.unescape(re.sub("<[^>]+>", " ", article)).split())
    posted = re.search(r"작성일\s*(\d{4})/(\d{2})/(\d{2})", plain)
    if not posted:
        raise ValueError("작성일을 찾지 못했습니다.")
    window = re.search(r"시행일\s*:\s*[^,※]*,\s*(.+?)\s*ㅇ", plain)
    images = re.findall(r'<img[^>]+src="([^"]+)"', article)
    return {
        "posted_date": "-".join(posted.groups()),
        "window_text": window[1] if window else "",
        "images": images,
    }


def collect(row: dict[str, str]) -> dict[str, str]:
    post_id = row["source_url"].rsplit("=", 1)[1]
    raw = download(row["source_url"], CACHE / f"{post_id}.html")
    notice = parse_notice(raw.decode("utf-8"))
    names = []
    for number, source in enumerate(notice.pop("images")):
        url = urljoin(row["source_url"], quote(source, safe="/:%?=&"))
        if urlsplit(url).hostname != "www.kpx.or.kr":
            raise ValueError(f"{post_id}: 다른 사이트의 이미지 {url}")
        suffix = Path(urlsplit(url).path).suffix.lower()
        name = f"{row['date']}_{post_id}_{number}{suffix}"
        download(url, CACHE / name)
        names.append(name)
    return {"date": row["date"], "post_id": post_id, **notice, "image_files": ";".join(names)}


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    with DAYS.open(encoding="utf-8-sig", newline="") as stream:
        days = list(csv.DictReader(stream))
    with ThreadPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(collect, days))
    with OUT.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{OUT.relative_to(ROOT)}: {len(rows)}건")


if __name__ == "__main__":
    main()
