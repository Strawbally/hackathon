"""11~14시 태양광 출력제어일 정답을 만든다.

공식 발전원별 실적이 있는 기간은 그 기록을 쓰고, 그 뒤는 공지의 제어 용량으로 추정한다.
기준과 검증 결과는 data/curtailment/README.md에 있다.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data" / "curtailment"
TRANSCRIPT = FOLDER / "capacity_transcript.txt"
OFFICIAL = ROOT / "data" / "market" / "solar_audit" / "labels_20240101_20260630.csv"

LAST_DAY = "2026-11-30"  # 공지를 수집한 마지막 날
DISCOUNT_HOURS = (11, 12, 13)  # 구간 시작 기준 11~14시
WIND_MW = 96  # 공식 기록에서 이 용량만 제어된 46일은 모두 풍력이었다


def read_transcript(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        day, start, *cells = line.split()
        for offset, cell in enumerate(cells):
            if cell != ".":
                total, _, distribution = cell.partition("/")
                rows.append((day, int(start) + offset, int(total), int(distribution or 0)))
    frame = pd.DataFrame(rows, columns=["date", "hour", "control_mw", "distribution_mw"])
    frame["date"] = pd.to_datetime(frame["date"])
    if frame.duplicated(["date", "hour"]).any():
        raise ValueError("같은 날짜와 시간이 두 번 있습니다.")
    if (frame["distribution_mw"] > frame["control_mw"]).any():
        raise ValueError("배전망 연계분이 전체 제어 용량보다 큽니다.")
    return frame


def estimate_from_notices(hourly: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    """11~14시에 풍력 96MW가 아닌 제어가 있으면 1로 추정한다."""
    noon = hourly[hourly["hour"].isin(DISCOUNT_HOURS)]
    solar_days = noon.loc[noon["control_mw"] != WIND_MW, "date"].unique()
    return pd.Series(days.isin(solar_days).astype(int), index=days)


def known_dates(days: pd.DatetimeIndex, posted: pd.Series) -> pd.Series:
    """그날의 정답을 알 수 있게 된 날. 공지가 없는 날은 더 뒤 날짜의 공지가 처음 올라온 날이다."""
    result = pd.Series(pd.NaT, index=days, dtype="datetime64[ns]")
    for day in days:
        result[day] = posted[day] if day in posted.index else posted[posted.index > day].min()
    return result


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    hourly = read_transcript(TRANSCRIPT)
    notices = pd.read_csv(
        FOLDER / "notices.csv", encoding="utf-8-sig", parse_dates=["date", "posted_date"]
    ).set_index("date")
    if set(notices.index) != set(hourly["date"]):
        raise ValueError("공지 목록과 옮겨 적은 날짜가 다릅니다.")
    official = pd.read_csv(OFFICIAL, encoding="utf-8-sig", parse_dates=["date"]).set_index("date")
    official_noon = official["solar_11_14_end_hour_assumption"]
    if official_noon.isna().any():
        raise ValueError("공식 실적에 11~14시 여부가 빈 날이 있습니다.")

    days = pd.date_range(official.index.min(), LAST_DAY, name="date")
    is_official = days.isin(official.index)
    label = estimate_from_notices(hourly, days)
    label[is_official] = official_noon.reindex(days[is_official]).astype(int)
    labels = pd.DataFrame(
        {
            "solar_label": label,
            "label_source": pd.Series(is_official, index=days).map(
                {True: "official", False: "estimated"}
            ),
            "label_known_date": known_dates(days, notices["posted_date"]),
        }
    )
    return hourly, labels


def main() -> None:
    hourly, labels = build()
    options = {"encoding": "utf-8-sig", "date_format": "%Y-%m-%d", "lineterminator": "\n"}
    hourly.to_csv(FOLDER / "hourly_capacity.csv", index=False, **options)
    labels.to_csv(FOLDER / "solar_labels.csv", **options)
    print(labels.groupby("label_source")["solar_label"].agg(["size", "sum"]).to_string())


if __name__ == "__main__":
    main()
