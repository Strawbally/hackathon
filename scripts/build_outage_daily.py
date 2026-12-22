"""월별 휴전계획을 하루 한 행으로 바꾼다. 값은 11~14시에 멈출 예정인 송·변전설비 수다.

전날 18시까지 게시된 계획만 쓴다. 기준과 한계는 data/outage/README.md에 있다.
먼저 scripts/fetch_outage_plans.py로 엑셀을 받아 둬야 한다.
"""

import hashlib
import re
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "kpx" / "outage"
FOLDER = ROOT / "data" / "outage"
OUT = FOLDER / "outage_daily.csv"
EXCLUDED = FOLDER / "excluded_rows.csv"

FIRST_DAY, LAST_DAY = "2024-03-01", "2026-11-30"
NOON_START, NOON_END = pd.Timedelta(hours=11), pd.Timedelta(hours=14)
CUTOFF = pd.Timedelta(hours=18)  # 전날 18시

# 엑셀의 '1차사업소' (한전 지역본부)
REGIONS = {
    "서울": "seoul",
    "남서울": "namseoul",
    "인천": "incheon",
    "경기": "gyeonggi",
    "경기북부": "gyeonggi_north",
    "강원": "gangwon",
    "충북": "chungbuk",
    "대전세종충남": "chungnam",
    "전북": "jeonbuk",
    "광주전남": "jeonnam",
    "대구": "daegu",
    "경북": "gyeongbuk",
    "부산울산": "busan_ulsan",
    "경남": "gyeongnam",
}
HONAM = ("jeonbuk", "jeonnam")
# 호남과 다른 지역을 잇는 345kV 선로 (각 2회선)
HONAM_EXPORT = ("청양군산", "신옥천신남원", "신남원의령", "광양하동TP")
# 날마다 복구하는 작업. 나머지(연속 등)는 시작부터 끝까지 계속 멈춘다.
DAILY_KINDS = ("매일", "당일")

SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


# ---------- 엑셀 읽기 ----------


def read_sheets(path: Path) -> dict[str, list[dict[str, str]]]:
    """엑셀을 {시트 이름: [{열 글자: 값}]}으로 읽는다."""
    with ZipFile(path) as archive:
        names = archive.namelist()
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in item.iter(f"{SHEET}t")) for item in root]
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        titles = [sheet.get("name", "") for sheet in workbook.iter(f"{SHEET}sheet")]
        files = sorted(
            (name for name in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)),
            key=lambda name: int(re.findall(r"\d+", name)[-1]),
        )
        return {
            title: [read_row(row, shared) for row in parse_rows(archive.read(name))]
            for title, name in zip(titles, files, strict=True)
        }


def parse_rows(raw: bytes) -> list[ElementTree.Element]:
    return list(ElementTree.fromstring(raw).iter(f"{SHEET}row"))


def read_row(row: ElementTree.Element, shared: list[str]) -> dict[str, str]:
    values = {}
    for cell in row:
        text = "".join(t.text or "" for t in cell.iter(f"{SHEET}t"))
        value = cell.find(f"{SHEET}v")
        if value is not None and value.text:
            text = shared[int(value.text)] if cell.get("t") == "s" else value.text
        if text.strip():
            values[re.sub(r"\d", "", cell.get("r", ""))] = " ".join(text.split())
    return values


def parse_time(text: str) -> pd.Timestamp:
    """'2024-03-07 0900'처럼 콜론이 빠진 값과 24:00까지 읽는다. 읽을 수 없으면 NaT."""
    if re.fullmatch(r"\d{5}(\.\d+)?", text):  # 엑셀 날짜 숫자
        return (pd.Timestamp("1899-12-30") + pd.Timedelta(days=float(text))).round("min")
    match = re.fullmatch(r"(20\d\d)-(\d\d?)-(\d\d) ?(\d\d?):?(\d\d)", text)
    if not match or int(match[4]) > 24 or int(match[5]) > 59:
        return pd.NaT
    day = pd.to_datetime(f"{match[1]}-{int(match[2]):02d}-{match[3]}", errors="coerce")
    return day + pd.Timedelta(hours=int(match[4]), minutes=int(match[5]))


def read_plan(path: Path) -> pd.DataFrame:
    rows = []
    for title, sheet in read_sheets(path).items():
        for row in sheet:
            if not re.fullmatch(r"\d+(\.0)?", row.get("A", "")):
                continue
            adjusted = (row.get("I", ""), row.get("J", ""))
            cancelled = "취" in "".join(adjusted)
            # 취소된 건은 어느 기간이 취소됐는지 알기 위해 신청 일시를 쓴다.
            start, end = (row.get("G", ""), row.get("H", "")) if cancelled else adjusted
            rows.append(
                {
                    "voltage": int(title[:3]),
                    "region": REGIONS[row["B"]],
                    "equipment": row["D"],
                    "work": row.get("E", ""),
                    "start_text": start,
                    "end_text": end,
                    "start": parse_time(start),
                    "end": parse_time(end),
                    "kind": row.get("K", ""),
                    "cancelled": cancelled,
                }
            )
    return pd.DataFrame(rows)


def read_plans(sources: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for source in sources.itertuples():
        path = RAW / f"{source.month}.xlsx"
        if hashlib.sha256(path.read_bytes()).hexdigest() != source.sha256:
            raise ValueError(f"{path.name}: sources.csv의 해시와 다릅니다.")
        parts.append(read_plan(path).assign(month=source.month, posted_at=source.posted_at))
    return pd.concat(parts, ignore_index=True)


# ---------- 하루 한 행 ----------


def drop_later_cancelled(active: pd.DataFrame, cancelled: pd.DataFrame) -> pd.DataFrame:
    """다음 달 이후 계획에서 취소된 작업은 그 계획이 게시된 다음 날부터 멈추지 않는 것으로 본다."""
    active = active.assign(valid_until=pd.Timestamp.max)
    pairs = active.reset_index().merge(
        cancelled, on=["equipment", "work"], suffixes=("", "_cancel")
    )
    pairs = pairs[
        (pairs["month_cancel"] > pairs["month"])
        & (pairs["start_cancel"] < pairs["end"])
        & (pairs["end_cancel"] > pairs["start"])
    ]
    first = pairs.groupby("index")["posted_at_cancel"].min()
    active.loc[first.index, "valid_until"] = first
    return active


def active_at_noon(plans: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """전날 18시까지 게시된 계획에서 11~14시에 멈출 설비만 고른다."""
    known = day - pd.Timedelta(days=1) + CUTOFF
    rows = plans[(plans["posted_at"] <= known) & (plans["valid_until"] > known)]
    first, last = day + NOON_START, day + NOON_END
    overlaps = (rows["start"] < last) & (rows["end"] > first)
    start_clock = rows["start"] - rows["start"].dt.normalize()
    end_clock = rows["end"] - rows["end"].dt.normalize()
    clock = (start_clock < NOON_END) & (end_clock > NOON_START)
    return rows[overlaps & (clock | ~rows["kind"].isin(DAILY_KINDS))]


def count_equipment(rows: pd.DataFrame) -> dict[str, int]:
    """같은 설비가 여러 번 적혀 있어도 한 번만 센다."""
    line = rows["equipment"].str.contains("T/L", regex=False)
    high = rows["voltage"] >= 345
    honam = rows["region"].isin(HONAM)
    export = rows["equipment"].str.startswith(HONAM_EXPORT)
    masks = {
        "outage_honam_export_noon": line & (rows["voltage"] == 345) & export,
        "outage_honam_345_line_noon": line & high & honam,
        "outage_honam_154_line_noon": line & ~high & honam,
        "outage_mainland_345_line_noon": line & high,
        "outage_mainland_154_line_noon": line & ~high,
    }
    masks |= {f"outage_{name}_noon": rows["region"] == name for name in REGIONS.values()}
    return {name: rows.loc[mask, "equipment"].nunique() for name, mask in masks.items()}


def build(plans: pd.DataFrame, days: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(하루 한 행 표, 일시를 믿을 수 없어 뺀 행)."""
    broken = ~(plans["end"] > plans["start"])
    excluded = plans[broken & ~plans["cancelled"]]
    usable = plans[~broken]
    active = drop_later_cancelled(usable[~usable["cancelled"]], usable[usable["cancelled"]])
    counts = [count_equipment(active_at_noon(active, day)) for day in days]
    return pd.DataFrame(counts, index=days), excluded


def main() -> None:
    sources = pd.read_csv(
        FOLDER / "sources.csv", encoding="utf-8-sig", parse_dates=["posted_at"], dtype=str
    )
    plans = read_plans(sources)
    days = pd.date_range(FIRST_DAY, LAST_DAY, name="date")
    late = [
        source.month
        for source in sources.itertuples()
        if source.posted_at > pd.Timestamp(source.month) - pd.Timedelta(days=1) + CUTOFF
    ]
    missing = set(days.strftime("%Y-%m")) - set(sources["month"])
    if late or missing:
        raise ValueError(f"늦게 게시된 달 {late}, 계획이 없는 달 {sorted(missing)}")

    table, excluded = build(plans, days)
    options = {"encoding": "utf-8-sig", "lineterminator": "\n"}
    table.to_csv(OUT, date_format="%Y-%m-%d", **options)
    columns = ["month", "voltage", "region", "equipment", "work", "start_text", "end_text"]
    excluded[columns].to_csv(EXCLUDED, index=False, **options)
    print(f"계획 {len(plans)}건 (취소 {plans['cancelled'].sum()}건, 제외 {len(excluded)}건)")
    print(f"{OUT.relative_to(ROOT)}: {len(table)}일, 날짜 포함 {table.shape[1] + 1}열")


if __name__ == "__main__":
    main()
