"""원본 데이터에서 표, 모델, 성적, 그림을 순서대로 다시 만들고 저장된 결과와 비교한다.

실행: uv run python scripts/reproduce.py          (처음부터 다시 학습)
      uv run python scripts/reproduce.py --quick  (학습은 건너뛰고 저장된 모델로 채점)

CSV를 덮어쓰기 전의 값과 비교해, 달라진 칸 수와 가장 큰 차이를 보여 준다.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# (설명, 명령, 학습이 들어 있어 --quick에서 건너뛰는지)
STEPS = [
    ("공식 실적에서 정답 뽑기", ["data/market/solar_audit/compare.py"], False),
    ("태양광 설비 용량", ["scripts/build_solar_capacity.py"], False),
    ("출력제어일 정답", ["scripts/build_solar_labels.py"], False),
    ("하루 한 행 학습표", ["scripts/preprocess_curtailment.py"], False),
    ("998일 교차검증과 최종 모델", ["scripts/train_solar.py", "train"], True),
    ("최근 1년 하루씩 예측", ["scripts/train_solar.py", "forward"], True),
    ("봄·가을 모델 학습과 채점", ["scripts/evaluate_solar11.py", "--train"], True),
    ("봄·가을 채점", ["scripts/evaluate_solar11.py"], False),
    ("탄소 감축 효율", ["scripts/compare_carbon.py"], False),
    ("그림", ["scripts/plot_results.py"], False),
]
CHECKED = ("data/curtailment", "data/market/solar_audit", "data/processed", "results")
TOLERANCE = 0.001


def snapshot() -> dict[str, pd.DataFrame]:
    return {
        path.relative_to(ROOT).as_posix(): pd.read_csv(path, encoding="utf-8-sig")
        for folder in CHECKED
        for path in sorted((ROOT / folder).rglob("*.csv"))
    }


def difference(before: pd.DataFrame, after: pd.DataFrame) -> str:
    """같으면 빈 문자열, 다르면 무엇이 다른지 한 줄로 돌려준다."""
    if before.shape != after.shape or list(before) != list(after):
        return f"표의 모양이 다릅니다: {before.shape} → {after.shape}"
    changed, largest = 0, 0.0
    for name in before:
        old, new = before[name], after[name]
        if pd.api.types.is_numeric_dtype(old) and pd.api.types.is_numeric_dtype(new):
            gap = (old - new).abs()
            changed += int((gap > TOLERANCE).sum() + (old.isna() != new.isna()).sum())
            largest = max(largest, float(gap.max()) if gap.notna().any() else 0.0)
        else:
            changed += int((old.fillna("").astype(str) != new.fillna("").astype(str)).sum())
    return f"{changed}칸이 다릅니다 (숫자의 최대 차이 {largest:.4g})" if changed else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="학습을 건너뛰고 저장된 모델을 쓴다")
    args = parser.parse_args()
    before = snapshot()
    steps = [step for step in STEPS if not (args.quick and step[2])]
    for number, (title, command, _) in enumerate(steps, 1):
        print(f"[{number}/{len(steps)}] {title}", flush=True)
        start = time.perf_counter()
        subprocess.run([sys.executable, *command], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        print(f"      {time.perf_counter() - start:.0f}초", flush=True)

    after = snapshot()
    problems = {
        name: "파일이 없습니다" if name not in after else difference(table, after[name])
        for name, table in before.items()
    }
    problems = {name: text for name, text in problems.items() if text}
    for name, text in problems.items():
        print(f"다름  {name}: {text}")
    print(f"저장된 결과와 비교: CSV {len(before)}개 중 {len(before) - len(problems)}개가 같습니다.")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
