"""탄소량(톤)을 엄격한 입력(48시간 전 예보)과 시드 묶음 5개로 다시 계산한다 (#19).

mlp_analysis.py(#29)의 톤 수치는 전날 예보(_d1)와 시드 한 묶음으로 고른 날을 쓴다. _d1에는
결정 시각(전날 18시) 뒤에 공개된 예보가 일부 섞여 있고(#30), 그 시드 묶음은 가장 잘 나온 쪽이다.
여기서는 환산식과 이동량 가정은 #29를 그대로 불러 쓰고, 할인일을 고르는 예측만 바꾼다.

  - 입력 d1 / d2(엄격) × 시드 묶음 5개로 할인일을 다시 고른다. 가을은 2026-08-04까지 재학습.
  - 이동 전력 1MWh당 감축(kg)과 시즌 합계(t). 이동량은 봄 할인 대상 충전량 추정 ÷ 17일.
    상한 = 할인 시간 충전 전부가 저녁에서 옮겨 옴, 보수 = 늘어난 몫(8.4%)만 옮겨 옴
  - 손익분기 = 빠진 고정일의 g 합 ÷ 새로 고른 날의 g 합. 새 날의 하루 이동량이 고정일의
    이 비율을 넘어야 고정 달력보다 이득이다.

출력: results/mlp/analysis/strict/ (carbon.csv, summary.txt)
실행: uv run python scripts/carbon_strict.py (약 1분)
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # 프로세스를 나눠 돌리므로 각자 1스레드만 쓴다
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_inputs as ci  # noqa: E402
import compare_final as cf  # noqa: E402
import mlp_analysis as ma  # noqa: E402
import mlp_discount_model as mm  # noqa: E402
import strict_input_check as sic  # noqa: E402

OUT = ma.OUT / "strict"
KWH_PER_DAY = np.array(ma.SPRING_KWH) / 17


def pick_days(p: pd.DataFrame, cal: pd.DataFrame, season: str, pool: str) -> pd.DataFrame:
    """본선과 같은 규칙으로 고른 날 표시. p는 날짜별 actual(정답)과 mlp(예측)."""
    off = (cal["is_weekend"] | cal["is_holiday"]).reindex(p.index)
    d = pd.DataFrame(
        {
            "actual_pct": p["actual"], "mlp": p["mlp"], "off": off,
            "candidate": cal["is_candidate"].reindex(p.index),
            "fixed": cal["is_discount_2026"].reindex(p.index),
        }
    )  # fmt: skip
    for c in ("sun_rule", "ridge", "hgb"):  # choose_days가 요구하는 열. 여기서는 쓰지 않는다
        d[c] = d["mlp"]
    return mm.choose_days(d, season, pool)[1]


def carbon_row(w: pd.DataFrame, g: pd.Series, key: str) -> dict:
    take, fixed = w[f"{key}_take"], w["fixed_take"]
    new, dropped = g[take & ~fixed].sum(), g[fixed & ~take].sum()
    total = g[take].sum() * KWH_PER_DAY / 1e6  # g/kWh × kWh → g → t
    return {
        "policy": key, "days": int(take.sum()), "mean_pct": w.loc[take, "actual_pct"].mean(),
        "kg_per_mwh": g[take].mean(), "t_low": total[0], "t_high": total[1],
        "exchanged": int((take & ~fixed).sum()),
        "break_even": dropped / new if new else np.nan,
    }  # fmt: skip


def evaluate(job: tuple[str, pd.DataFrame, pd.DataFrame]) -> list[dict]:
    """입력 하나(d1 또는 d2)를 시드 묶음 5개로 평가한다. 별도 프로세스에서 돈다."""
    label, grams, y_all = job
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    if label == "d2":
        with tempfile.TemporaryDirectory() as tmp:
            src = sic.WEATHER / "previous_runs_strict_hourly.zip"
            mm.WEATHER_ZIP = sic.as_d1(src, Path(tmp) / "ec.zip")
            return run_seeds(label, grams, y_all)
    return run_seeds(label, grams, y_all)


def run_seeds(label: str, grams: pd.DataFrame, y_all: pd.DataFrame) -> list[dict]:
    feats = mm.weather_features().join(mm.calendar_features(), how="inner")
    cal, original, rows = ci.calendar(), mm.SEEDS, []
    try:
        for group, seeds in enumerate(ma.SEED_GROUPS):
            mm.SEEDS = seeds
            preds = {case: cf.mlp_test(feats, y_all[case], case, "B") for case in ("market", "all")}
            for case, season, pool in ma.CASES:
                w = pick_days(preds[case], cal, season, pool)
                g = grams[case].reindex(w.index)
                assert g.notna().all()
                for key in ("fixed", "mlp", "oracle"):
                    rows.append({"input": label, "group": group, "case": case, "season": season,
                                 "pool": pool, **carbon_row(w, g, key)})  # fmt: skip
            print(label, "시드 묶음", group, "끝", flush=True)
    finally:
        mm.SEEDS = original
    return rows


def summarize(df: pd.DataFrame) -> str:
    s = ma.SHIFT_SHARE
    lines = [
        "탄소량 재계산: 시드 묶음 5개 평균 (괄호는 최소~최대). d1 = 전날 예보, d2 = 48시간 전 예보",
        f"하루 이동량 상한 {KWH_PER_DAY[0] / 1e3:.0f}~{KWH_PER_DAY[1] / 1e3:.0f} MWh, "
        f"보수는 그 {s:.1%}",
    ]
    for case, season, pool in ma.CASES:
        q = df[(df["case"] == case) & (df["season"] == season) & (df["pool"] == pool)]
        fixed = q[q["policy"] == "fixed"].iloc[0]
        lines += ["", f"{ma.LABEL[case]}·{ma.LABEL[season]}·{ma.LABEL[pool]} ({fixed['days']}일)"]
        for name, r in (
            ("고정", q[q["policy"] == "fixed"]),
            ("MLP d1", q[(q["policy"] == "mlp") & (q["input"] == "d1")]),
            ("MLP d2", q[(q["policy"] == "mlp") & (q["input"] == "d2")]),
            ("상한(완벽 예보)", q[q["policy"] == "oracle"]),
        ):
            m = r[["mean_pct", "kg_per_mwh", "t_low", "t_high", "break_even"]].mean()
            text = (
                f"  {name:<10} {m['mean_pct']:.2f}% | {m['kg_per_mwh']:.1f} kg/MWh "
                f"({r['kg_per_mwh'].min():.1f}~{r['kg_per_mwh'].max():.1f}) | "
                f"상한 {m['t_low']:.0f}~{m['t_high']:.0f} t | "
                f"보수 {m['t_low'] * s:.1f}~{m['t_high'] * s:.1f} t"
            )
            if name.startswith("MLP"):
                lo, hi = m["t_low"] - fixed["t_low"], m["t_high"] - fixed["t_high"]
                text += (
                    f" | 고정보다 +{lo:.0f}~{hi:.0f} t (보수 +{lo * s:.1f}~{hi * s:.1f}), "
                    f"교체 {r['exchanged'].min()}~{r['exchanged'].max()}일, "
                    f"손익분기 {r['break_even'].min():.0%}~{r['break_even'].max():.0%}"
                )
            lines.append(text)
    return "\n".join(lines) + "\n"


def main() -> None:
    grams, y_all = ma.daily_grams(), ci.targets()
    with ProcessPoolExecutor(max_workers=2) as pool:
        parts = pool.map(evaluate, [(label, grams, y_all) for label in ("d1", "d2")])
        rows = [r for part in parts for r in part]
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "carbon.csv", index=False, float_format="%.4f")
    text = summarize(df)
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
