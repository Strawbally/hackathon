"""본선 MLP(#24)와 CNN+출력제어(#26)의 앙상블을 팀 비교 틀(#27)과 같은 규칙으로 평가한다.

두 모델은 점수의 단위가 다르다. MLP는 감축률(%)을, CNN은 그 달 안 순위(0~1)를 예측한다.
그래서 각 점수를 표준화(z)해서 평균한다. 표준화 기준은 할인 기간 시작 전까지의 예측값이다.
결정 시점에 이미 알 수 있는 값만 쓰는 셈이다.
  앙상블 점수 = w × z(MLP) + (1 − w) × z(CNN), 기본 w = 0.5 (0.25·0.75는 민감도로만 본다)

평가 (scripts/compare_final.py의 함수를 그대로 쓴다. MLP는 #24 설정 고정)
  1) 두 시즌 검증 격차 회수: 2025 봄·가을 × 시장 거래분·PPA 포함
  2) 2026 시험: 규칙 A(가을도 ~2025-12-30 학습), 규칙 B(가을은 ~2026-08-04 재학습)
  3) 시드: 두 모델의 시드 묶음을 함께 바꿔 2026 시험을 다섯 번 반복 (규칙 B)

엄격 입력(--strict): 전날 예보(_d1) 대신 48시간 전 예보(_d2)를 넣는다 (#30).
  _d1의 13~14시 값에는 전날 23시 30분쯤 공개되는 실행이 섞여 18시 결정 기준 일부 누수다.
  읽는 날씨 파일 경로만 바꾼다 (scripts/strict_input_check.py와 같은 방식).

출력: results/mlp/ensemble/ (summary.txt, folds.csv, test.csv, seeds.csv)
      --strict면 results/mlp/ensemble/strict/
실행: uv run python scripts/mlp_cnn_ensemble.py [--strict] (각 약 15분)
"""

import sys
import tempfile
import warnings
from pathlib import Path

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_inputs as ci  # noqa: E402
import compare_final as cf  # noqa: E402
import mlp_discount_model as mm  # noqa: E402
import p2_experiments as p2  # noqa: E402
import p3_experiments as p3  # noqa: E402
import strict_input_check as sic  # noqa: E402
import unified_eval as ue  # noqa: E402

OUT = mm.OUT / "ensemble"
WEIGHTS = (0.5, 0.25, 0.75)
SEED_GROUPS = [mm.SEEDS] + [tuple(range(k, k + 5)) for k in (1, 11, 21, 31)]
SEASON_START = {"spring": ue.SEASONS["spring"][0], "autumn": ue.SEASONS["autumn"][0]}


def zscore(s: pd.Series, start: str) -> pd.Series:
    """할인 기간 시작 전까지의 예측값 평균·표준편차로 표준화한다."""
    hist = s.loc[: pd.Timestamp(start) - pd.Timedelta(days=1)]
    return (s - hist.mean()) / hist.std()


def combine(mlp: pd.Series, cnn: pd.Series, start: str, w: float) -> pd.Series:
    return w * zscore(mlp, start) + (1 - w) * zscore(cnn, start)


def validation(feats: pd.DataFrame, y_all: pd.DataFrame, cnn: p3.Model, cal: pd.DataFrame, ev):  # noqa: ANN001, ANN201
    rows = []
    for case in ("market", "all"):
        y = y_all[case]
        for fold in p3.FOLDS:
            start = p3.FOLDS[fold][2][0]
            m = cf.mlp_folds(feats, y, case, fold)["본선 MLP (#24 설정 고정)"]
            c = cf.cnn_fold(cnn, y, fold).reindex(m.index)
            scores = {"본선 MLP": m["score"], "CNN + 출력제어": c["score"]}
            for w in WEIGHTS:
                scores[f"앙상블 w={w}"] = combine(m["score"], c["score"], start, w)
            for name, sc in scores.items():
                v = pd.DataFrame({"actual": m["actual"], "score": sc})
                g = cf.gap_closed(v, fold, cal, ev)
                rows.append({"model": name, "case": case, "fold": fold, "gap_closed": g})
                print(f"{case} {fold} {name}: {g:.0%}", flush=True)
    return pd.DataFrame(rows)


def test_boards(feats, y_all, cnn, cal, cut, ev, rules=("A", "B"), weights=WEIGHTS):  # noqa: ANN001, ANN201
    rows = []
    for rule in rules:
        for case, seasons in (("market", ("spring", "autumn")), ("all", ("spring",))):
            y = y_all[case]
            m = cf.mlp_test(feats, y, case, rule)
            c = cf.cnn_test(cnn, y, rule).reindex(m.index)
            for season in seasons:
                if rule == "B" and season == "spring":
                    continue  # 봄은 두 규칙이 같다
                start = SEASON_START[season]
                scores = {"본선 MLP": m["mlp"], "CNN + 출력제어": c["mlp"]}
                for w in weights:
                    scores[f"앙상블 w={w}"] = combine(m["mlp"], c["mlp"], start, w)
                for name, sc in scores.items():
                    p = pd.DataFrame({"actual": m["actual"], "mlp": sc})
                    p["sun"] = p["ridge"] = p["mlp"]
                    b = ue.season_board(p, season, ev, cal, cut)[0].set_index("policy")
                    rows.append(
                        {"rule": rule, "case": case, "season": season, "model": name,
                         "fixed": b.loc["fixed", "mean_cut_pct"],
                         "model_cut": b.loc["mlp", "mean_cut_pct"],
                         "oracle": b.loc["oracle", "mean_cut_pct"],
                         "gap_closed": b.loc["mlp", "gap_closed"],
                         "under10": int(b.loc["mlp", "under10"]),
                         "curtailed": int(b.loc["mlp", "curtailed_days"])}
                    )  # fmt: skip
    return pd.DataFrame(rows)


def seed_runs(feats, y_all, cnn, cal, cut, ev) -> pd.DataFrame:  # noqa: ANN001
    rows = []
    orig = (mm.SEEDS, p3.SEEDS)
    try:
        for g, seeds in enumerate(SEED_GROUPS):
            mm.SEEDS = p3.SEEDS = seeds
            t = test_boards(feats, y_all, cnn, cal, cut, ev, rules=("A", "B"), weights=(0.5,))
            t = t[(t["rule"] == "B") | (t["season"] == "spring")]
            rows.append(t.assign(group=g, seeds=str(seeds)))
            print(f"시드 묶음 {g} {seeds} 완료", flush=True)
    finally:
        mm.SEEDS, p3.SEEDS = orig
    return pd.concat(rows)


def main() -> None:
    if "--strict" not in sys.argv:
        run(OUT, "전날 예보 _d1")
        return
    with tempfile.TemporaryDirectory() as tmp:
        ec = sic.as_d1(sic.WEATHER / "previous_runs_strict_hourly.zip", Path(tmp) / "ec.zip")
        gfs = sic.as_d1(sic.WEATHER / "previous_runs_strict_gfs_hourly.zip", Path(tmp) / "gfs.zip")
        ci.WEATHER, p2.GFS, mm.WEATHER_ZIP = ec, gfs, ec
        run(OUT / "strict", "48시간 전 예보 _d2 (엄격)")


def run(out: Path, label: str) -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    out.mkdir(parents=True, exist_ok=True)
    ev = ue.load_ev_pilot()
    y_all, cal, cut = ci.targets(), ci.calendar(), ci.curtailment_days()
    feats = mm.weather_features().join(mm.calendar_features(), how="inner")
    idx = ci.features().index
    cur = pd.Series(idx.isin(cut).astype(float), index=idx)
    cnn = p3.build(ev, "cnn_multi_rank", cur)

    folds = validation(feats, y_all, cnn, cal, ev)
    folds.to_csv(out / "folds.csv", index=False, float_format="%.4f")
    test = test_boards(feats, y_all, cnn, cal, cut, ev)
    test.to_csv(out / "test.csv", index=False, float_format="%.4f")
    seeds = seed_runs(feats, y_all, cnn, cal, cut, ev)
    seeds.to_csv(out / "seeds.csv", index=False, float_format="%.4f")

    wide = folds.pivot_table(
        index="model", columns=["case", "fold"], values="gap_closed", sort=False
    )
    L = [f"MLP·CNN 앙상블 [입력: {label}]", "두 시즌 검증 격차 회수 (MLP는 #24 설정 고정)", ""]
    for name, r in wide.iterrows():
        cells = " ".join(f"{c[0]}·{c[1]} {r[c]:4.0%}" for c in wide.columns)
        L.append(f"  {name:<16} {cells} | 평균 {r.mean():.0%} | 최저 {r.min():.0%}")
    L += ["", "2026 시험 (고른 날 평균 감축률 %, 괄호는 격차 회수)"]
    for r in test.itertuples():
        L.append(
            f"  규칙 {r.rule} {r.case:<6} {r.season:<6} {r.model:<16} 고정 {r.fixed:.2f} | "
            f"모델 {r.model_cut:.2f} ({r.gap_closed:.0%}) | 상한 {r.oracle:.2f} | "
            f"10% 미만 {r.under10}일 | 출력제어 {r.curtailed}일"
        )
    L += ["", f"시드 묶음 {len(SEED_GROUPS)}개 (2026 시험, 가을은 규칙 B): 최소 ~ 최대 (평균)"]
    for (case, season, model), g in seeds.groupby(["case", "season", "model"], sort=False):
        s = g["model_cut"]
        L.append(
            f"  {case:<6} {season:<6} {model:<16} {s.min():.2f} ~ {s.max():.2f} "
            f"(평균 {s.mean():.2f}, 범위 {s.max() - s.min():.2f}%p)"
        )
    L += ["", "규칙 A: 가을도 ~2025-12-30 학습. 규칙 B: 가을은 ~2026-08-04까지 재학습."]
    text = "\n".join(L) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
