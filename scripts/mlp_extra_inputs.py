"""추가 입력 실험: 본선 MLP에 여러 도시 기온과 징검다리 휴일을 넣으면 나아지는지 본다.

본선 코드(mlp_discount_model.py)와 비교 틀(compare_final.py)은 고치지 않고 불러 쓴다.
날씨는 전날 18시에 확실히 공개된 48시간 전 예보(_d2)만 쓴다. MLP 설정은 #24 그대로 고정한다.

변형
  base        : 본선 입력 13개
  temp        : 서울 기온 대신 9개 시도 기온의 단순 평균 (18°C 차이도 이 값으로 계산, 13개)
  bridge      : base + 징검다리 휴일(앞뒤가 모두 쉬는 날인 평일) (14개)
  temp_bridge : 둘 다 (14개)

채택 여부는 2025 봄·가을 검증 격차 회수로만 판단한다. 2026 시험은 참고로만 본다.
시드에 따라 흔들리므로 시드 묶음 5개로 반복한다.

출력: results/mlp/extra_inputs/ (summary.txt, folds.csv, test.csv)
실행: uv run python scripts/mlp_extra_inputs.py
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # 프로세스를 나눠 돌리므로 각자 1스레드만 쓴다
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys  # noqa: E402
import tempfile  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_inputs as ci  # noqa: E402
import compare_final as cf  # noqa: E402
import mlp_discount_model as mm  # noqa: E402
import p3_experiments as p3  # noqa: E402
import strict_input_check as sic  # noqa: E402
import unified_eval as ue  # noqa: E402

OUT = mm.OUT / "extra_inputs"
STRICT_ZIP = sic.WEATHER / "previous_runs_strict_hourly.zip"
SEED_GROUPS = [mm.SEEDS] + [tuple(range(k, k + 5)) for k in (1, 11, 21, 31)]
VARIANTS = ("base", "temp", "bridge", "temp_bridge")


def mean_temperature() -> pd.Series:
    """시도별 일평균 기온의 단순 평균. 지점이 2곳인 전남은 먼저 하나로 합친다."""
    w = pd.read_csv(STRICT_ZIP, parse_dates=["time"])
    by_sido = w.groupby([w["time"].dt.normalize(), "sido"])["temp_d2"].mean().unstack()
    return by_sido.mean(axis=1)


def bridge_days(off: pd.Series) -> pd.Series:
    """앞뒤 날이 모두 쉬는 날인 평일이면 1. 달력은 미리 정해져 있어 누수가 아니다."""
    rest = off.astype(bool)
    around = rest.shift(1, fill_value=False) & rest.shift(-1, fill_value=False)
    return (~rest & around).astype(int)


def variant_inputs(name: str, base: pd.DataFrame, temp: pd.Series) -> tuple:
    x, cols = base.copy(), list(mm.FEATURES)
    if "temp" in name:
        x["temp_seoul"] = temp.reindex(x.index)  # 본선 코드가 읽는 열 이름을 그대로 쓴다
        x["temp_dev"] = (x["temp_seoul"] - 18).abs()
    if "bridge" in name:
        x["bridge"] = bridge_days(x["off"])
        cols.append("bridge")
    return x, cols


def run_job(job: tuple) -> tuple[list[dict], list[dict]]:
    """변형 하나 × 시드 묶음 하나의 검증과 시험."""
    name, group, x, cols, y_all = job
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    mm.FEATURES, mm.SEEDS = cols, SEED_GROUPS[group]
    ev, cal, cut = ue.load_ev_pilot(), ci.calendar(), ci.curtailment_days()
    folds, tests = [], []
    for case, seasons in (("market", ("spring", "autumn")), ("all", ("spring",))):
        y, key = y_all[case], cf.CHOSEN[case]
        cfg = {"hidden": key[0], "activation": key[1], "alpha": key[2]}
        d = cf.mlp_frame(x, y)
        i = d.index
        for fold, (tr_end, (va, vb), _) in p3.FOLDS.items():
            train = pd.Series(i < tr_end, index=i)
            val = pd.Series((i >= va) & (i <= vb), index=i)
            pred = mm.fit_predict(d, "actual_pct", train, val, cfg, (key[3],))[key]
            v = pd.DataFrame({"actual": d.loc[val, "actual_pct"], "score": pred})
            folds.append(
                {"variant": name, "group": group, "case": case, "fold": fold,
                 "gap_closed": cf.gap_closed(v, fold, cal, ev),
                 "mae": float(np.abs(v["score"] - v["actual"]).mean())}
            )  # fmt: skip
        p = cf.mlp_test(x, y, case, "B")
        for season in seasons:
            b = ue.season_board(p, season, ev, cal, cut)[0].set_index("policy")
            tests.append(
                {"variant": name, "group": group, "case": case, "season": season,
                 "fixed": b.loc["fixed", "mean_cut_pct"], "cut": b.loc["mlp", "mean_cut_pct"],
                 "oracle": b.loc["oracle", "mean_cut_pct"]}
            )  # fmt: skip
    return folds, tests


def summarize(folds: pd.DataFrame, test: pd.DataFrame, bridge: list[str]) -> str:
    lines = ["추가 입력 실험 (48시간 전 예보, 본선 MLP 설정 고정, 시드 묶음 5개 평균)", ""]
    lines.append("1) 2025 검증 격차 회수 (채택 판단 기준)")
    cells = folds.groupby(["variant", "case", "fold"])["gap_closed"].mean()
    per_group = folds.groupby(["variant", "group"])["gap_closed"].mean()
    mae = folds.groupby("variant")["mae"].mean()
    for v in VARIANTS:
        g = per_group[v]
        detail = " ".join(f"{c}·{f} {x:4.0%}" for (c, f), x in cells[v].items())
        wins = int((g > per_group["base"]).sum())
        lines.append(
            f"  {v:<12} {detail} | 평균 {g.mean():.1%} ({g.min():.1%}~{g.max():.1%}) | "
            f"base보다 높은 묶음 {wins}/5 | MAE {mae[v]:.2f}%p"
        )
    lines += ["", "2) 2026 시험 고른 날 평균 감축률 % (참고, 채택 근거로 쓰지 않음)"]
    for (case, season), g in test.groupby(["case", "season"], sort=False):
        lines.append(
            f"  {case} {season}: 고정 {g['fixed'].iloc[0]:.2f} | 상한 {g['oracle'].iloc[0]:.2f}"
        )
        for v in VARIANTS:
            s = g.loc[g["variant"] == v, "cut"]
            lines.append(f"    {v:<12} {s.mean():.2f} ({s.min():.2f}~{s.max():.2f})")
    lines += ["", f"징검다리 휴일 {len(bridge)}일: {', '.join(bridge)}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    y_all = ci.targets()
    with tempfile.TemporaryDirectory() as tmp:
        mm.WEATHER_ZIP = sic.as_d1(STRICT_ZIP, Path(tmp) / "ec.zip")
        base = mm.weather_features().join(mm.calendar_features(), how="inner")
    temp = mean_temperature()
    jobs = [
        (v, g, *variant_inputs(v, base, temp), y_all)
        for v in VARIANTS
        for g in range(len(SEED_GROUPS))
    ]
    with ProcessPoolExecutor(max_workers=max(1, min(6, (os.cpu_count() or 2) // 2))) as pool:
        results = list(pool.map(run_job, jobs))
    folds = pd.DataFrame([r for f, _ in results for r in f])
    test = pd.DataFrame([r for _, t in results for r in t])
    OUT.mkdir(parents=True, exist_ok=True)
    folds.to_csv(OUT / "folds.csv", index=False, float_format="%.4f")
    test.to_csv(OUT / "test.csv", index=False, float_format="%.4f")
    flags = bridge_days(base["off"])
    text = summarize(folds, test, [f"{d:%Y-%m-%d}" for d in flags[flags == 1].index])
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
