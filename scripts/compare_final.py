"""본선 후보 비교 (#19): 팀원 본선 MLP(#24)와 CNN+출력제어(#26)를 같은 검증·같은 시험 규칙으로.

- 본선 MLP: scripts/mlp_discount_model.py를 고치지 않고 불러 씀 (입력 13개, sklearn MLP,
  구조·활성함수·L2·학습 횟수 60개 조합 중 검증 MAE로 선택, 감축률 값 학습)
- CNN+출력제어: scripts/p3_experiments.py (시간별 곡선, 순위 학습, 학습 횟수 5개 중 선택)

1) 두 시즌 검증 (p3와 같은 규칙): 2025 봄·가을 × 시장 거래분·PPA 포함, 격차 회수
   - 본선 MLP는 각 검증마다 60개 조합에서 다시 고르는 경우(원래 방식)와,
     #24가 고른 설정을 고정하는 경우를 함께 본다.
   주의: 검증 MAE로 고른 뒤 같은 검증 구간에서 점수를 매기므로, 고를 조합이 많을수록
   (60개 > 5개) 점수가 낙관적으로 나온다.
2) 2026 시험: 가을 재학습 범위를 두 규칙으로 맞춰 본다.
   - A: 봄·가을 모두 ~2025-12-30으로 학습 (통일 평가 규칙)
   - B: 가을은 ~2026-08-04까지 다시 학습 (#24 규칙)

출력: results/unified/final/ (summary.txt, folds.csv, test.csv)
실행: uv run python scripts/compare_final.py (약 5분)
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_inputs as ci  # noqa: E402
import mlp_discount_model as mm  # noqa: E402
import p2_experiments as p2  # noqa: E402
import p3_experiments as p3  # noqa: E402
import unified_eval as ue  # noqa: E402

OUT = ci.ROOT / "results" / "unified" / "final"
AUTUMN_REFIT_END = "2026-08-04"  # #24 규칙 B
CHOSEN = {  # #24가 2025 가을 검증으로 고른 설정 (results/mlp/summary.txt)
    "market": ((32, 16), "tanh", 1e-4, 50),
    "all": ((16, 8), "tanh", 1e-1, 100),
}


def gap_closed(v: pd.DataFrame, fold: str, cal: pd.DataFrame, ev) -> float:  # noqa: ANN001
    """검증 예측(v: actual, score)으로 가상 할인 기간을 하루씩 배정한 격차 회수. p3와 같은 규칙."""
    sa, sb = p3.FOLDS[fold][2]
    s = v.loc[sa:sb]
    rest = (cal["is_weekend"] | cal["is_holiday"]).reindex(s.index).astype(bool)
    n = int(rest.sum())
    hist = v.loc[: pd.Timestamp(sa) - pd.Timedelta(days=1), "score"].to_numpy()
    take = ev.allocate(hist, s["score"].to_numpy(), n)["take"].to_numpy()
    fixed, top = s.loc[rest, "actual"].mean(), s["actual"].nlargest(n).mean()
    return (s.loc[take, "actual"].mean() - fixed) / (top - fixed)


def mlp_frame(feats: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    return feats.join(y.dropna().rename("actual_pct"), how="inner").dropna(subset=mm.FEATURES)


def mlp_folds(feats: pd.DataFrame, y: pd.Series, case: str, fold: str) -> dict[str, pd.DataFrame]:
    """본선 MLP의 검증 예측: 60개 조합에서 다시 고른 것과, #24 설정을 고정한 것."""
    tr_end, (va, vb), _ = p3.FOLDS[fold]
    d = mlp_frame(feats, y)
    idx = d.index
    train = pd.Series(idx < tr_end, index=idx)
    val = pd.Series((idx >= va) & (idx <= vb), index=idx)
    grid = mm.fit_predict(d, "actual_pct", train, val)
    actual = d.loc[val, "actual_pct"]
    mae = {k: float(np.abs(p - actual.to_numpy()).mean()) for k, p in grid.items()}
    best = min(mae, key=mae.get)
    return {
        "본선 MLP (검증마다 60개 중 선택)": pd.DataFrame(
            {"actual": actual, "score": grid[best]}, index=actual.index
        ),
        "본선 MLP (#24 설정 고정)": pd.DataFrame(
            {"actual": actual, "score": grid[CHOSEN[case]]}, index=actual.index
        ),
    }


def cnn_fold(model: p3.Model, y: pd.Series, fold: str) -> pd.DataFrame:
    tr_end, (va, vb), _ = p3.FOLDS[fold]
    t = model.x.index
    yv, yf = y.reindex(t), p2.month_rank(y.dropna()).reindex(t)
    ok, ys = yf.notna().to_numpy(), yf.to_numpy(dtype=float)
    train, val = (t < tr_end) & ok, (t >= va) & (t <= vb) & ok
    grid = model.estimates(ys, train, val, ue.EPOCHS)
    best = min(grid, key=lambda e: np.abs(grid[e] - ys[val]).mean())
    return pd.DataFrame({"actual": yv[val], "score": grid[best]}, index=t[val])


def cnn_test(model: p3.Model, y: pd.Series, autumn_rule: str) -> pd.DataFrame:
    """CNN 2026 예측. 규칙 B면 8/5 이후를 ~2026-08-04 데이터로 다시 학습해 예측한다."""
    p = p3.test_predictions(model, y, p2.month_rank(y.dropna()))
    if autumn_rule == "A":
        return p
    t = model.x.index
    yf = p2.month_rank(y.dropna()).reindex(t)
    ok, ys = yf.notna().to_numpy(), yf.to_numpy(dtype=float)
    sp = ue.SPLIT
    train, val = (t < sp["train_end"]) & ok, (t >= sp["val"][0]) & (t <= sp["val"][1]) & ok
    grid = model.estimates(ys, train, val, ue.EPOCHS)
    best = min(grid, key=lambda e: np.abs(grid[e] - ys[val]).mean())
    refit, later = (t <= AUTUMN_REFIT_END) & ok, t > AUTUMN_REFIT_END
    if y.loc[AUTUMN_REFIT_END:].dropna().empty:  # PPA 포함은 8/4 이후 정답이 없음
        return p
    late = model.estimates(ys, refit, later, (best,))[best]
    p.loc[t[later], "mlp"] = late
    return p


def mlp_test(feats: pd.DataFrame, y: pd.Series, case: str, autumn_rule: str) -> pd.DataFrame:
    """본선 MLP 2026 예측 (#24 설정). 규칙 A면 가을도 ~2025-12-30 학습 모델로 예측한다."""
    d = mlp_frame(feats, y)
    idx = d.index
    hidden, act, alpha, epoch = CHOSEN[case]
    cfg = {"hidden": hidden, "activation": act, "alpha": alpha}

    def run(train_end: str, start: str) -> pd.Series:
        train = pd.Series(idx <= train_end, index=idx)
        future = pd.Series(idx >= start, index=idx)
        pred = mm.fit_predict(d, "actual_pct", train, future, cfg, (epoch,))[CHOSEN[case]]
        return pd.Series(pred, index=idx[future])

    pred = run(mm.VAL[1], mm.TEST[0])
    if autumn_rule == "B" and (idx > AUTUMN_REFIT_END).any():  # PPA 포함은 8/4 이후 정답이 없음
        late = run(AUTUMN_REFIT_END, "2026-08-05")
        pred.loc[late.index] = late
    p = pd.DataFrame({"actual": d.loc[pred.index, "actual_pct"], "mlp": pred})
    p["sun"], p["ridge"] = p["mlp"], p["mlp"]
    return p


def main() -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    ev = ue.load_ev_pilot()
    y_all, cal, cut_days = ci.targets(), ci.calendar(), ci.curtailment_days()
    feats = mm.weather_features().join(mm.calendar_features(), how="inner")
    idx = ci.features().index
    cur = pd.Series(idx.isin(cut_days).astype(float), index=idx)
    cnn = p3.build(ev, "cnn_multi_rank", cur)
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for case in ("market", "all"):
        y = y_all[case]
        for fold in p3.FOLDS:
            preds = mlp_folds(feats, y, case, fold)
            preds["CNN + 출력제어 (#26)"] = cnn_fold(cnn, y, fold)
            for name, v in preds.items():
                score = gap_closed(v, fold, cal, ev)
                rows.append({"model": name, "case": case, "fold": fold, "gap_closed": score})
                print(f"{case} {fold} {name}: {score:.0%}", flush=True)
    folds = pd.DataFrame(rows)
    folds.to_csv(OUT / "folds.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    wide = folds.pivot_table(index="model", columns=["case", "fold"], values="gap_closed")
    mean = wide.mean(axis=1)

    tests = []
    for rule in ("A", "B"):
        for case, seasons in (("market", ("spring", "autumn")), ("all", ("spring",))):
            y = y_all[case]
            for name, p in (
                ("본선 MLP (#24)", mlp_test(feats, y, case, rule)),
                ("CNN + 출력제어 (#26)", cnn_test(cnn, y, rule)),
            ):
                for season in seasons:
                    if rule == "B" and season == "spring":
                        continue  # 봄은 두 규칙이 같음
                    board, _ = ue.season_board(p, season, ev, cal, cut_days)
                    g = board.set_index("policy")
                    tests.append(
                        {"rule": rule, "case": case, "season": season, "model": name}
                        | {"fixed": g.loc["fixed", "mean_cut_pct"]}
                        | {"model_cut": g.loc["mlp", "mean_cut_pct"]}
                        | {"oracle": g.loc["oracle", "mean_cut_pct"]}
                        | {"gap_closed": g.loc["mlp", "gap_closed"]}
                        | {"curtailed": int(g.loc["mlp", "curtailed_days"])}
                    )
    test = pd.DataFrame(tests)
    test.to_csv(OUT / "test.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    lines = ["본선 후보 비교: 두 시즌 검증 격차 회수", ""]
    for name, r in wide.iterrows():
        cells = " ".join(f"{c[0]}·{c[1]} {r[c]:4.0%}" for c in wide.columns)
        lines.append(f"{name:<28} {cells} | 평균 {mean[name]:.0%}")
    lines += ["", "2026 시험 (고른 날 평균 감축률 %, 괄호는 격차 회수)"]
    for r in test.itertuples():
        lines.append(
            f"  규칙 {r.rule} {r.case:<6} {r.season:<6} {r.model:<22} 고정 {r.fixed:.2f} | "
            f"모델 {r.model_cut:.2f} ({r.gap_closed:.0%}) | 상한 {r.oracle:.2f} | "
            f"출력제어 {r.curtailed}일"
        )
    lines += ["", "규칙 A: 가을도 ~2025-12-30 학습. 규칙 B: 가을은 ~2026-08-04까지 재학습(#24)."]
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
