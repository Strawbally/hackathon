"""통일된 평가 틀 (#19): 같은 입력·같은 기간·같은 배정 방식으로 할인일 고르기 방법을 비교한다.

- 입력·정답값: scripts/common_inputs.py (D-1 18시에 알 수 있는 정보만, 누수 없음)
- 모델: Ridge, MLP (ev-pilot/ev-pilot/run.py 의 구현을 그대로 불러 씀: 은닉 16·8, tanh, Adam,
  시드 5개 평균, 검증 MAE로 학습 횟수 선택)
- 학습 ~2025-08-30 / 검증 2025-09-01 ~ 12-30 (학습 횟수 선택) / 재학습 ~2025-12-30 / 시험 2026년
- 할인일 배정: 매일 그날 예측과 남은 할인 일수만 보고 결정 (ev-pilot allocate, 미래를 보지 않음)
  - 봄 2026-04-18 ~ 05-31 (44일 중 17일)
  - 가을 2026-09-05 ~ 10-27 (53일 중 20일. 10-31은 발전량 자료가 없어 뺌)
  - AI 후보에는 평일도 들어간다 (할인 일수는 실제 정책과 같음)
- 비교: 고정(실제 정책) · 일사량 규칙 · Ridge · MLP · 완벽 예보(상한)
- 범위: market(시장 거래분, 봄·가을 공통) / all(PPA·BTM 포함, 봄만)

출력: results/unified/ (summary.txt, comparison.csv, metrics.csv, decisions.csv)
실행: uv run python scripts/unified_eval.py
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_inputs as ci  # noqa: E402

ROOT = ci.ROOT
OUT = ROOT / "results" / "unified"
EPOCHS = (10, 20, 40, 80, 120)
SEASONS = {
    "spring": ("2026-04-18", "2026-05-31", 17),
    "autumn": ("2026-09-05", "2026-10-27", 20),
}
SPLIT = {
    "train_end": "2025-08-31",  # 이 날 전까지 학습 (경계 하루는 비움)
    "val": ("2025-09-01", "2025-12-30"),
    "refit_end": "2025-12-31",
    "test_start": "2026-01-01",
}


def load_ev_pilot():  # noqa: ANN201 (외부 모듈)
    """ev-pilot의 MLP·배정 코드를 고치지 않고 그대로 불러온다."""
    path = ROOT / "ev-pilot" / "ev-pilot" / "run.py"
    spec = importlib.util.spec_from_file_location("ev_pilot_run", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def predict(x: pd.DataFrame, y: pd.Series, ev) -> tuple[pd.DataFrame, dict[int, float]]:  # noqa: ANN001
    """2026년 모든 날짜에 대해 Ridge·MLP 예측. 정답이 없는 날(가을 이후)도 예측은 한다."""
    t = x.index
    y = y.reindex(t)
    has_y = y.notna().to_numpy()
    xs, ys = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
    train = (t < SPLIT["train_end"]) & has_y
    val = (t >= SPLIT["val"][0]) & (t <= SPLIT["val"][1]) & has_y
    refit = (t < SPLIT["refit_end"]) & has_y
    test = t >= SPLIT["test_start"]
    grid, _ = ev.estimates(xs, ys, train, val, EPOCHS)
    losses = {e: float(np.abs(p - ys[val]).mean()) for e, p in grid.items()}
    best = min(losses, key=losses.get)
    mlp, ridge = ev.estimates(xs, ys, refit, test, (best,))
    pred = pd.DataFrame(index=t[test])
    pred["actual"] = y[test]
    pred["monthly"] = pred.index.month.map(y[refit].groupby(t[refit].month).mean())
    pred["ridge"], pred["mlp"] = ridge, mlp[best]
    pred["sun"] = ci.sun_rule(x).reindex(t[test])
    return pred, losses


def metrics(pred: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    p = pred.loc[start:end].dropna(subset=["actual"])
    rows = []
    for m in ("monthly", "ridge", "mlp"):
        err = p[m] - p["actual"]
        rows.append((m, len(p), err.abs().mean(), np.sqrt((err**2).mean()), p[m].corr(p["actual"])))
    return pd.DataFrame(rows, columns=["model", "days", "mae", "rmse", "r"])


def season_board(pred: pd.DataFrame, season: str, ev, cal: pd.DataFrame, cut_days: set):  # noqa: ANN001, ANN201
    start, end, slots = SEASONS[season]
    s = pred.loc[start:end].copy()
    s["fixed"] = cal["is_discount_2026"].reindex(s.index).astype(bool)
    if s["fixed"].sum() != slots or s["actual"].isna().any():
        raise ValueError(
            f"{season}: 고정 할인일 {s['fixed'].sum()}일, 정답 결측 {s.actual.isna().sum()}"
        )
    history = pred.loc[: pd.Timestamp(start) - pd.Timedelta(days=1)]
    for m in ("sun", "ridge", "mlp"):
        s[f"{m}_take"] = ev.allocate(history[m].to_numpy(), s[m].to_numpy(), slots)[
            "take"
        ].to_numpy()
    s["oracle"] = s.index.isin(s["actual"].nlargest(slots).index)
    s["curtailed"] = s.index.isin(cut_days)
    rows = []
    for key in ("fixed", "sun_take", "ridge_take", "mlp_take", "oracle"):
        pick = s[s[key].astype(bool)]
        rows.append(
            {
                "policy": key.removesuffix("_take"),
                "days": len(pick),
                "mean_cut_pct": pick["actual"].mean(),
                "under10": int((pick["actual"] < 10).sum()),
                "weekday_days": int((~pick.index.isin(s.index[s["fixed"]])).sum()),
                "curtailed_days": int(pick["curtailed"].sum()),
            }
        )
    board = pd.DataFrame(rows)
    gap = board.set_index("policy")["mean_cut_pct"]
    board["gap_closed"] = ((gap - gap["fixed"]) / (gap["oracle"] - gap["fixed"])).to_numpy()
    return board, s


def main() -> None:
    ev = load_ev_pilot()
    x, y_all, cal, cut_days = ci.features(), ci.targets(), ci.calendar(), ci.curtailment_days()
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "통일 평가 (#19): 입력은 D-1 18시에 알 수 있는 정보만 (전날 예보 _d1, 달력)",
        f"입력 {x.shape[1]}개: {', '.join(x.columns)}",
        "",
    ]
    boards, mets, decisions = [], [], []
    for case, seasons in (("market", ("spring", "autumn")), ("all", ("spring",))):
        pred, losses = predict(x, y_all[case], ev)
        best = min(losses, key=losses.get)
        lines.append(
            f"[{case}] 검증 MAE(학습 횟수별) "
            f"{', '.join(f'{k}:{v:.2f}' for k, v in losses.items())} -> {best}회"
        )
        for label, (a, b) in {
            "2026 상반기": ("2026-01-01", "2026-08-04"),
            "2026 가을": ("2026-08-05", "2026-10-27"),
        }.items():
            m = metrics(pred, a, b)
            if m["days"].iloc[0] == 0:
                continue
            m.insert(0, "period", label)
            m.insert(0, "case", case)
            mets.append(m)
            lines.append(
                f"  예측 {label} ({m['days'].iloc[0]}일): "
                + " | ".join(f"{r.model} MAE {r.mae:.2f}%p r {r.r:.2f}" for r in m.itertuples())
            )
        for season in seasons:
            board, s = season_board(pred, season, ev, cal, cut_days)
            board.insert(0, "season", season)
            board.insert(0, "case", case)
            boards.append(board)
            decisions.append(s.assign(case=case, season=season))
            start, end, slots = SEASONS[season]
            lines.append(
                f"  {season} {start} ~ {end} ({len(s)}일 중 {slots}일, "
                f"출력제어 확인일 {int(s.curtailed.sum())}일)"
            )
            for r in board.itertuples():
                lines.append(
                    f"    {r.policy:<7} 평균 감축 {r.mean_cut_pct:5.2f}% | "
                    f"10% 미만 {r.under10}일 | 평일 {r.weekday_days}일 | "
                    f"출력제어 {r.curtailed_days}일 | 격차 회수 {r.gap_closed:4.0%}"
                )
        lines.append("")
    lines += [
        "격차 회수 = (방법 - 고정) / (완벽 예보 - 고정). 0%면 고정과 같고 100%면 상한.",
        "가을 정답값은 API 시장 거래량(송전단)으로 계산해 1분 자료(봄)와 기준이 조금 다르다.",
    ]
    pd.concat(boards).to_csv(
        OUT / "comparison.csv", index=False, encoding="utf-8-sig", float_format="%.4f"
    )
    pd.concat(mets).to_csv(
        OUT / "metrics.csv", index=False, encoding="utf-8-sig", float_format="%.4f"
    )
    pd.concat(decisions).to_csv(OUT / "decisions.csv", encoding="utf-8-sig", float_format="%.4f")
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
