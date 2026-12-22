"""2025년 시도별 시간대 태양광 전력거래량으로 지역 가중치를 만든다.

입력
  - 공공데이터포털 15160189 '한국전력거래소_전력시장 참여 태양광 발전설비 전력거래량(AI친화데이터)'
    zip을 받아 data/raw/generation/solar_sido_2025.zip 에 둔다 (data/generation/README.md 참고).
출력
  - data/generation/solar_by_sido_2025.zip : 시도별 시간별 태양광 거래량 (time, sido, solar_mwh)
  - data/generation/solar_sido_weights.csv : 시도별 비중 (연간·봄·가을·봄가을 낮)

시각은 구간 시작 기준이다. trade_hour 1 은 00:00~01:00 이므로
time = trade_date + (trade_hour - 1)시.

사용 예 (프로젝트 루트에서):
    uv run python scripts/collect/solar_sido_weights.py
    uv run python scripts/collect/solar_sido_weights.py --zip 다른/경로.zip
"""

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_ZIP = ROOT / "data" / "raw" / "generation" / "solar_sido_2025.zip"
OUT_DIR = ROOT / "data" / "generation"

# 행정표준코드(10자리) -> 시도 짧은 이름. 데이터에 들어 있는 안내서(md)의 코드표와 같다.
SIDO = {
    "1100000000": "서울",
    "2600000000": "부산",
    "2700000000": "대구",
    "2800000000": "인천",
    "2900000000": "광주",
    "3000000000": "대전",
    "3100000000": "울산",
    "3611000000": "세종",
    "4100000000": "경기",
    "5100000000": "강원",
    "4300000000": "충북",
    "4400000000": "충남",
    "5200000000": "전북",
    "4600000000": "전남",
    "4700000000": "경북",
    "4800000000": "경남",
    "5000000000": "제주",
}
SPRING = (3, 4, 5)
AUTUMN = (9, 10, 11)
NOON = range(11, 14)  # 11~14시 할인 시간 (구간 시작 11·12·13시)


def load(zip_path: Path) -> pd.DataFrame:
    """zip 안의 CSV 하나를 읽어 time·sido·solar_mwh 로 정리한다."""
    with zipfile.ZipFile(zip_path) as z:
        members = [i for i in z.infolist() if i.filename.lower().endswith(".csv")]
        if len(members) != 1:
            raise SystemExit(f"zip 안에 CSV가 {len(members)}개입니다. 1개여야 합니다.")
        text = z.read(members[0]).decode("utf-8-sig")
    raw = pd.read_csv(io.StringIO(text), dtype={"trade_hour": int, "region_code": str})

    unknown = set(raw["region_code"]) - set(SIDO)
    if unknown:
        raise SystemExit(f"코드표에 없는 지역 코드: {sorted(unknown)}")
    if set(raw["fuel_type"].astype(str)) != {"13"}:
        raise SystemExit("태양광(13) 외 연료원이 섞여 있습니다.")

    time = pd.to_datetime(raw["trade_date"]) + pd.to_timedelta(raw["trade_hour"] - 1, unit="h")
    df = pd.DataFrame(
        {"time": time, "sido": raw["region_code"].map(SIDO), "solar_mwh": raw["trade_volume"]}
    )
    return df.sort_values(["time", "sido"]).reset_index(drop=True)


def share(df: pd.DataFrame) -> pd.Series:
    total = df.groupby("sido")["solar_mwh"].sum()
    return total / total.sum()


def weights(df: pd.DataFrame) -> pd.DataFrame:
    month = df["time"].dt.month
    hour = df["time"].dt.hour
    spring, autumn = month.isin(SPRING), month.isin(AUTUMN)
    out = pd.DataFrame(
        {
            "solar_mwh_2025": df.groupby("sido")["solar_mwh"].sum(),
            "weight_year": share(df),
            "weight_spring": share(df[spring]),
            "weight_autumn": share(df[autumn]),
            "weight_noon_spring_autumn": share(df[(spring | autumn) & hour.isin(NOON)]),
        }
    )
    out = out.reindex(list(SIDO.values())).fillna(0.0)
    return out.sort_values("weight_year", ascending=False).rename_axis("sido").reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--zip", type=Path, default=RAW_ZIP, help="15160189에서 받은 zip 경로")
    args = ap.parse_args()
    if not args.zip.exists():
        raise SystemExit(
            f"{args.zip} 가 없습니다. data/generation/README.md 의 받는 방법을 보세요."
        )

    df = load(args.zip)
    w = weights(df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hourly_path = OUT_DIR / "solar_by_sido_2025.zip"
    df.assign(time=df["time"].dt.strftime("%Y-%m-%d %H:%M")).to_csv(
        hourly_path,
        index=False,
        encoding="utf-8-sig",
        compression={"method": "zip", "archive_name": "solar_by_sido_2025.csv"},
    )
    weights_path = OUT_DIR / "solar_sido_weights.csv"
    w.to_csv(weights_path, index=False, encoding="utf-8-sig", float_format="%.6f")

    print(f"{len(df):,}행, {df['time'].min()} ~ {df['time'].max()}, 시도 {df['sido'].nunique()}개")
    print(w.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"저장: {hourly_path.relative_to(ROOT)}, {weights_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
