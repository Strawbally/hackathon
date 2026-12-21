"""2순위 실험 (#19): 통일 평가(unified_eval.py) 위에서 입력·목표를 바꿔 본다.

변형
  base        : 1순위 통일 평가와 같은 입력 (9개 지점 일사량·운량 각각)
  weighted    : 지점별 값 대신 B의 시도별 태양광 비중(봄가을 낮)으로 가중 평균한 일사량·운량
  weighted_gfs: weighted + GFS 전날 예보 가중 평균 + 두 모델의 일사량 차이(불확실성)
  rank        : 입력은 weighted_gfs, 목표를 '그 달 안에서의 순위(0~1)'로 바꿔 학습 (값보다 순서)
  demand      : weighted_gfs + 하루 전 수요예측 (공개 시각 미확인 → 참고용, 채택 대상 아님)

고르는 기준 (시험 성적을 보지 않음)
  검증 구간 2025-09-20 ~ 10-31에서 쉬는 날 수만큼 하루씩 배정했을 때 고른 날의 평균 감축률.
  모델은 학습 구간(~2025-08-30)으로만 학습한 것. 학습 횟수는 검증 MAE로 고른다(통일 평가와 같음).

출력: results/unified/p2/ (summary.txt, validation.csv, comparison.csv)
실행: uv run python scripts/p2_experiments.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_inputs as ci  # noqa: E402
import unified_eval as ue  # noqa: E402

OUT = ci.ROOT / "results" / "unified" / "p2"
GFS = ci.DATA / "weather" / "previous_runs_gfs_hourly.zip"
WEIGHTS = ci.DATA / "generation" / "solar_sido_weights.csv"
DEMAND = ci.DATA / "market" / "demand_forecast_hourly.csv"
VAL_SEASON = ("2025-09-20", "2025-10-31")  # 검증용 '가상 가을 할인 기간'


def weighted_noon(path: Path, col: str) -> pd.Series:
    """시도별 태양광 비중으로 가중한 낮(11~14시) 평균.

    지점이 없는 시도(제주 등)는 빼고 남은 비중으로 다시 나눈다.
    """
    w = pd.read_csv(path, parse_dates=["time"])
    w = w[w["time"].dt.hour.isin(ci.NOON) & (w["sido"] != "서울")]
    by_sido = w.groupby([w["time"].dt.normalize(), "sido"])[col].mean().unstack()
    weights = pd.read_csv(WEIGHTS, encoding="utf-8-sig").set_index("sido")[
        "weight_noon_spring_autumn"
    ]
    weights = weights.reindex(by_sido.columns)
    return (by_sido * weights).sum(axis=1) / weights.sum()


def variant(name: str, base: pd.DataFrame) -> pd.DataFrame:
    if name == "base":
        return base
    x = base.drop(columns=[c for c in base if c.startswith(("sun_", "cloud_"))])
    x["sun_w"] = weighted_noon(ci.WEATHER, "radiation_d1")
    x["cloud_w"] = weighted_noon(ci.WEATHER, "cloud_d1")
    if name == "weighted":
        return x
    x["sun_w_gfs"] = weighted_noon(GFS, "radiation_d1")
    x["cloud_w_gfs"] = weighted_noon(GFS, "cloud_d1")
    x["sun_spread"] = (x["sun_w"] - x["sun_w_gfs"]).abs()  # 두 모델이 엇갈리면 흐림이 불확실한 날
    if name in ("weighted_gfs", "rank"):
        return x
    d = pd.read_csv(DEMAND, encoding="utf-8-sig", parse_dates=["time"])
    hour, date = d["time"].dt.hour, d["time"].dt.normalize()
    x["demand_noon"] = d[hour.isin(ci.NOON)].groupby(date)["demand_forecast_mw"].mean() / 1e3
    x["demand_evening"] = d[hour.isin(ci.EVENING)].groupby(date)["demand_forecast_mw"].mean() / 1e3
    return x


def rule_score(x: pd.DataFrame) -> pd.Series:
    return x["sun_w"] if "sun_w" in x else ci.sun_rule(x)


def month_rank(y: pd.Series) -> pd.Series:
    """같은 연·월 안에서의 백분위 순위 (0 = 그 달 최저, 1 = 최고)."""
    return y.groupby([y.index.year, y.index.month]).rank(pct=True)


def run(x: pd.DataFrame, y: pd.Series, y_fit: pd.Series, ev) -> tuple:  # noqa: ANN001
    t = x.index
    y, y_fit = y.reindex(t), y_fit.reindex(t)
    xs, ys = x.to_numpy(dtype=float), y_fit.to_numpy(dtype=float)
    ok = y_fit.notna().to_numpy()
    train = (t < ue.SPLIT["train_end"]) & ok
    val = (t >= ue.SPLIT["val"][0]) & (t <= ue.SPLIT["val"][1]) & ok
    refit = (t < ue.SPLIT["refit_end"]) & ok
    test = t >= ue.SPLIT["test_start"]
    grid, ridge_val = ev.estimates(xs, ys, train, val, ue.EPOCHS)
    losses = {e: float(np.abs(p - ys[val]).mean()) for e, p in grid.items()}
    best = min(losses, key=losses.get)
    v = pd.DataFrame({"actual": y[val], "mlp": grid[best], "ridge": ridge_val}, index=t[val])
    v["sun"] = rule_score(x).reindex(t[val])
    mlp, ridge = ev.estimates(xs, ys, refit, test, (best,))
    p = pd.DataFrame({"actual": y[test], "mlp": mlp[best], "ridge": ridge}, index=t[test])
    p["sun"] = rule_score(x).reindex(t[test])
    return v, p, best


def validation_policy(v: pd.DataFrame, cal: pd.DataFrame, ev) -> dict[str, float]:  # noqa: ANN001
    """검증 구간 가상 할인 기간에서 하루씩 배정했을 때 고른 날 평균 감축률."""
    a, b = VAL_SEASON
    s = v.loc[a:b]
    rest = (cal["is_weekend"] | cal["is_holiday"]).reindex(s.index).astype(bool)
    slots = int(rest.sum())
    history = v.loc[: pd.Timestamp(a) - pd.Timedelta(days=1)]
    out = {"fixed": s.loc[rest, "actual"].mean(), "oracle": s["actual"].nlargest(slots).mean()}
    for m in ("sun", "ridge", "mlp"):
        take = ev.allocate(history[m].to_numpy(), s[m].to_numpy(), slots)["take"].to_numpy()
        out[m] = s.loc[take, "actual"].mean()
    return out


def main() -> None:
    ev = ue.load_ev_pilot()
    base, y_all, cal, cut_days = ci.features(), ci.targets(), ci.calendar(), ci.curtailment_days()
    OUT.mkdir(parents=True, exist_ok=True)
    vals, boards = [], []
    lines = [
        "2순위 실험: 채택은 검증 구간(2025-09-20 ~ 10-31) 하루씩 배정 성적으로만 판단",
        "",
    ]
    for name in ("base", "weighted", "weighted_gfs", "rank", "demand"):
        x = variant(name, base)
        for case, seasons in (("market", ("spring", "autumn")), ("all", ("spring",))):
            y = y_all[case]
            y_fit = month_rank(y.dropna()) if name == "rank" else y
            v, p, best = run(x, y, y_fit, ev)
            pol = validation_policy(v, cal, ev)
            vals.append({"variant": name, "case": case, "epochs": best, **pol})
            row = f"[{name:<12} {case:<6}] 입력 {x.shape[1]}개, 학습 {best}회 | 검증 고른 날 평균 "
            row += " / ".join(
                f"{k} {pol[k]:.2f}" for k in ("fixed", "sun", "ridge", "mlp", "oracle")
            )
            lines.append(row)
            for season in seasons:
                board, _ = ue.season_board(p, season, ev, cal, cut_days)
                board.insert(0, "season", season)
                board.insert(0, "case", case)
                board.insert(0, "variant", name)
                boards.append(board)
                g = board.set_index("policy")["mean_cut_pct"]
                lines.append(
                    f"    시험 {season:<6} 고정 {g['fixed']:.2f} | 규칙 {g['sun']:.2f} | "
                    f"Ridge {g['ridge']:.2f} | MLP {g['mlp']:.2f} | 상한 {g['oracle']:.2f}"
                )
    val_df = pd.DataFrame(vals)
    board_df = pd.concat(boards)
    val_df.to_csv(OUT / "validation.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    board_df.to_csv(OUT / "comparison.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    adoptable = val_df[val_df["variant"] != "demand"]
    mean_val = adoptable.groupby("variant")["mlp"].mean().sort_values(ascending=False)
    pick = mean_val.index[0]
    lines += [
        "",
        "검증 MLP 고른 날 평균 (market·all 평균, demand 제외): "
        + ", ".join(f"{k} {v:.2f}" for k, v in mean_val.items()),
        f"-> 검증 기준 채택: {pick}",
    ]
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
