"""본선 MLP의 목표를 '그 달 안 순위(0~1)'로 바꾼 변형 실험 (p2의 rank, #25). 결과: 채택 안 함.

입력 13개와 MLP 구현(scripts/mlp_discount_model.py)은 그대로 두고 목표만 바꾼다.
평가는 팀 비교 틀(scripts/compare_final.py, #27)을 그대로 쓴다.
  1) 두 시즌 검증(2025 봄·가을, p3 규칙)의 격차 회수. 설정 고르는 방법 세 가지:
     60개 조합 중 선택 / 구조 고정·학습 횟수 5개 중 선택 / #24 설정 고정
  2) 2026 시험(가을은 ~2026-08-04 재학습, 규칙 B). 구조 고정, 학습 횟수는 2025 가을 검증으로 선택

출력: results/mlp/rank_experiment.csv, results/mlp/rank_experiment.txt
실행: uv run python scripts/mlp_rank_experiment.py (약 5분)
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_inputs as ci  # noqa: E402
import compare_final as cf  # noqa: E402
import mlp_discount_model as mm  # noqa: E402
import p2_experiments as p2  # noqa: E402
import p3_experiments as p3  # noqa: E402
import unified_eval as ue  # noqa: E402

OUT = mm.OUT
AUTUMN_REFIT_END = "2026-08-04"


def frame(feats: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    d = cf.mlp_frame(feats, y)
    d["rank"] = p2.month_rank(d["actual_pct"])
    return d


def validation(feats: pd.DataFrame, y_all: pd.DataFrame, cal: pd.DataFrame, ev) -> pd.DataFrame:  # noqa: ANN001
    rows = []
    for case in ("market", "all"):
        d = frame(feats, y_all[case])
        idx = d.index
        h, a, al, _ = cf.CHOSEN[case]
        for fold, (tr_end, (va, vb), _) in p3.FOLDS.items():
            train = pd.Series(idx < tr_end, index=idx)
            val = pd.Series((idx >= va) & (idx <= vb), index=idx)
            actual, rank = d.loc[val, "actual_pct"], d.loc[val, "rank"].to_numpy()
            grid = mm.fit_predict(d, "rank", train, val)
            mae = {k: float(np.abs(p - rank).mean()) for k, p in grid.items()}
            same_arch = {k: v for k, v in mae.items() if k[:3] == (h, a, al)}
            picks = {
                "rank, 60개 중 선택": min(mae, key=mae.get),
                "rank, 구조 고정·학습 횟수 5개 중 선택": min(same_arch, key=same_arch.get),
                "rank, #24 설정 고정": cf.CHOSEN[case],
            }
            for name, key in picks.items():
                v = pd.DataFrame({"actual": actual, "score": grid[key]}, index=actual.index)
                score = cf.gap_closed(v, fold, cal, ev)
                rows.append(
                    {"model": name, "case": case, "fold": fold, "gap_closed": score, "cfg": key}
                )
                print(f"{case} {fold} {name} {key}: {score:.0%}", flush=True)
    return pd.DataFrame(rows)


def test(feats: pd.DataFrame, y_all: pd.DataFrame, cal: pd.DataFrame, cut: set, ev) -> list[str]:  # noqa: ANN001
    lines = []
    for case, seasons in (("market", ("spring", "autumn")), ("all", ("spring",))):
        d = frame(feats, y_all[case])
        idx = d.index
        h, a, al, _ = cf.CHOSEN[case]
        cfg = {"hidden": h, "activation": a, "alpha": al}
        tr = pd.Series(idx <= mm.TRAIN_END, index=idx)
        va = pd.Series((idx >= mm.VAL[0]) & (idx <= mm.VAL[1]), index=idx)
        grid = mm.fit_predict(d, "rank", tr, va, cfg)
        rank = d.loc[va, "rank"].to_numpy()
        ep = min(grid, key=lambda k: np.abs(grid[k] - rank).mean())[3]

        def run(end: str, start: str, d=d, idx=idx, cfg=cfg, ep=ep, h=h, a=a, al=al) -> pd.Series:  # noqa: ANN001
            t, fu = pd.Series(idx <= end, index=idx), pd.Series(idx >= start, index=idx)
            pred = mm.fit_predict(d, "rank", t, fu, cfg, (ep,))[(h, a, al, ep)]
            return pd.Series(pred, index=idx[fu])

        pred = run(mm.VAL[1], mm.TEST[0])
        if (idx > AUTUMN_REFIT_END).any():
            late = run(AUTUMN_REFIT_END, "2026-08-05")
            pred.loc[late.index] = late
        p = pd.DataFrame({"actual": d.loc[pred.index, "actual_pct"], "mlp": pred})
        p["sun"] = p["ridge"] = p["mlp"]
        for s in seasons:
            b = ue.season_board(p, s, ev, cal, cut)[0].set_index("policy")
            lines.append(
                f"  {case:<6} {s:<6} (학습 {ep}회) 고정 {b.loc['fixed', 'mean_cut_pct']:.2f} | "
                f"rank MLP {b.loc['mlp', 'mean_cut_pct']:.2f} ({b.loc['mlp', 'gap_closed']:.0%}) | "
                f"상한 {b.loc['oracle', 'mean_cut_pct']:.2f} | "
                f"출력제어 {int(b.loc['mlp', 'curtailed_days'])}일"
            )
    return lines


def main() -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    ev = ue.load_ev_pilot()
    y_all, cal, cut = ci.targets(), ci.calendar(), ci.curtailment_days()
    feats = mm.weather_features().join(mm.calendar_features(), how="inner")
    folds = validation(feats, y_all, cal, ev)
    folds.to_csv(OUT / "rank_experiment.csv", index=False, float_format="%.4f")
    wide = folds.pivot_table(index="model", columns=["case", "fold"], values="gap_closed")
    lines = ["본선 MLP rank 목표 변형: 두 시즌 검증 격차 회수 (p3 규칙)", ""]
    for name, r in wide.iterrows():
        cells = " ".join(f"{c[0]}·{c[1]} {r[c]:4.0%}" for c in wide.columns)
        lines.append(f"{name:<26} {cells} | 평균 {r.mean():.0%}")
    lines += ["", "2026 시험 (규칙 B, 고른 날 평균 감축률 %, 괄호는 격차 회수)"]
    lines += test(feats, y_all, cal, cut, ev)
    text = "\n".join(lines) + "\n"
    (OUT / "rank_experiment.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
