"""전력거래소 연료원별 자료에서 태양광 월말 설비 용량(2024~2025년)을 뽑는다.

실행: uv run python scripts/build_solar_capacity.py
"""

from pathlib import Path
from zipfile import ZipFile

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
NAME = "한국전력거래소_연료원별 시간대별 설비용량 및 전력거래량"
YEAR_2024 = DATA / f"{NAME}_20241231(신재생).csv"
YEAR_2025 = DATA / f"{NAME}_20251231.zip"
OUT = DATA / "market" / "solar_audit" / "market_solar_capacity_2024_2025.csv"
SOLAR_CODE_2025 = 13  # 2025년 자료의 태양광 연료 코드


def read_2024() -> pd.DataFrame:
    raw = pd.read_csv(YEAR_2024, encoding="cp949")
    solar = raw[raw["원료원"] == "태양광"]
    return pd.DataFrame(
        {"date": solar["거래일자"], "hour": solar["시간"], "mw": solar["설비용량(MW)"]}
    ).assign(file=YEAR_2024.name)


def read_2025() -> pd.DataFrame:
    with ZipFile(YEAR_2025, metadata_encoding="cp949") as archive:
        name = next(name for name in archive.namelist() if name.endswith(".csv"))
        with archive.open(name) as stream:
            raw = pd.read_csv(stream, encoding="utf-8-sig")
    solar = raw[raw["fuel_code"] == SOLAR_CODE_2025]
    return pd.DataFrame(
        {
            "date": solar["trade_date"],
            "hour": solar["trade_hour"],
            "mw": solar["installed_capacity"],
        }
    ).assign(file=YEAR_2025.name)


def build() -> pd.DataFrame:
    hourly = pd.concat([read_2024(), read_2025()]).sort_values(["date", "hour"])
    monthly = hourly.groupby(hourly["date"].str[:7].rename("month"))
    return monthly.agg(
        month_end_mw=("mw", "last"),
        min_mw=("mw", "min"),
        max_mw=("mw", "max"),
        hours=("mw", "size"),
        file=("file", "last"),
    ).reset_index()


def main() -> None:
    table = build()
    table.to_csv(OUT, index=False, encoding="utf-8-sig", lineterminator="\n")
    print(f"{OUT.name}: {len(table)}개월, 마지막 {table['month_end_mw'].iloc[-1]:,.0f}MW")


if __name__ == "__main__":
    main()
