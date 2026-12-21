"""3순위 실험 (#19): 수요 입력 개선 + 시간별 곡선을 읽는 1D-CNN + 출력제어 동시 예측.

1) 검증을 두 번으로 늘림 (2순위는 한 번뿐이라 차이가 우연인지 알 수 없었음)
   - 2025 봄: 학습 ~2025-02-27, 학습 횟수 선택 2025-03~06, 가상 할인 기간 4/12~5/31
   - 2025 가을: 학습 ~2025-08-30, 학습 횟수 선택 2025-09~12, 가상 할인 기간 9/20~10/31
   점수 = 격차 회수 (모델 − 고정) ÷ (완벽 예보 − 고정), 두 시즌 × 두 범위 평균.

2) 수요 입력 고치기. 2순위에서 수요예측(MW 그대로)이 나빴던 이유는 낮 수요가 해마다 내려가서
   (2024 64 → 2026 58GW, 자가 태양광 증가) 학습 때와 값 범위가 어긋났기 때문이다.
   → 수준 대신 '지난 28일 같은 시각 평균보다 몇 % 낮은가'(이상치)로 바꾼다.
   - demand_anom   : 할인일 D의 하루 전 수요예측 이상치. 공개 시각(23시경) 미확인 → 참고용
   - demand_anom_lag: D-1의 수요예측 이상치. 18시에 확실히 공개된 값 → 채택 가능

3) 1D-CNN: 하루 평균 몇 개 대신 06~19시 시간별 곡선(ECMWF·GFS 일사량·운량, 시도 가중)을 읽는다.
   합성곱(3시간 창, 8필터, tanh) → 펼침 + 달력 입력 → 은닉 16 → 출력. NumPy로 직접 구현
   (ev-pilot과 같이 외부 딥러닝 라이브러리 없이, 시드 5개 평균, Adam).
4) 동시 예측: 같은 CNN에 출력 하나를 더 두어 출력제어 확인일(D의 data/market)을 함께 배운다.

출력: results/unified/p3/ (summary.txt, folds.csv, comparison.csv)
실행: uv run python scripts/p3_experiments.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_inputs as ci  # noqa: E402
import p2_experiments as p2  # noqa: E402
import unified_eval as ue  # noqa: E402

OUT = ci.ROOT / "results" / "unified" / "p3"
HOURS = list(range(6, 20))  # 곡선으로 읽는 시각 (06~19시 시작)
SEEDS = (7, 19, 42, 73, 101)
FOLDS = {
    "2025봄": ("2025-02-28", ("2025-03-01", "2025-06-30"), ("2025-04-12", "2025-05-31")),
    "2025가을": ("2025-08-31", ("2025-09-01", "2025-12-30"), ("2025-09-20", "2025-10-31")),
}


# ---------- 입력 ----------
def demand_anomaly() -> pd.DataFrame:
    """낮(11~14시) 수요예측이 지난 28일 같은 시간대 평균보다 몇 % 다른가 (과거 값만 사용)."""
    d = pd.read_csv(p2.DEMAND, encoding="utf-8-sig", parse_dates=["time"])
    noon = d[d["time"].dt.hour.isin(ci.NOON)].groupby(d["time"].dt.normalize())
    noon = noon["demand_forecast_mw"].mean()
    anom = (noon / noon.shift(1).rolling(28, min_periods=7).mean() - 1).fillna(0)
    return pd.DataFrame({"demand_anom": anom, "demand_anom_lag": anom.shift(1).fillna(0)})


def daily_inputs(name: str) -> pd.DataFrame:
    x = p2.variant("rank", ci.features())  # 시도 가중 ECMWF·GFS + 달력 (12개)
    dem = demand_anomaly().reindex(x.index)
    if name == "demand_anom":
        return x.assign(demand_anom=dem["demand_anom"])
    if name == "demand_anom_lag":
        return x.assign(demand_anom_lag=dem["demand_anom_lag"])
    return x


def weighted_hourly(path: Path, col: str) -> pd.DataFrame:
    """시도별 태양광 비중으로 가중한 시간별 값 (날짜 × HOURS)."""
    w = pd.read_csv(path, parse_dates=["time"])
    w = w[w["time"].dt.hour.isin(HOURS) & (w["sido"] != "서울")]
    by = w.groupby([w["time"].dt.normalize(), w["time"].dt.hour, "sido"])[col].mean().unstack()
    weights = pd.read_csv(p2.WEIGHTS, encoding="utf-8-sig").set_index("sido")
    weights = weights["weight_noon_spring_autumn"].reindex(by.columns)
    return ((by * weights).sum(axis=1) / weights.sum()).unstack()


def curves(index: pd.DatetimeIndex) -> np.ndarray:
    """(날짜, 채널 4, 시각 14): ECMWF·GFS 일사량과 운량의 시간별 곡선."""
    chans = [
        weighted_hourly(src, col).reindex(index)
        for src in (ci.WEATHER, p2.GFS)
        for col in ("radiation_d1", "cloud_d1")
    ]
    return np.stack([c.to_numpy(dtype=float) for c in chans], axis=1)


# ---------- 1D-CNN (NumPy) ----------
def im2col(x: np.ndarray, k: int) -> np.ndarray:
    """(N, C, T) → (N, T−k+1, C·k): 3시간 창마다 펼친다."""
    n, c, t = x.shape
    idx = np.arange(t - k + 1)[:, None] + np.arange(k)[None, :]
    return x[:, :, idx].transpose(0, 2, 1, 3).reshape(n, t - k + 1, c * k)


class CurveNet:
    """합성곱(k=3, F필터, tanh) → 펼침 + 정적 입력 → 은닉 16(tanh) → 출력.

    출력은 감축 하나, 또는 감축과 출력제어 로짓 두 개.
    """

    def __init__(self, c: int, t: int, s: int, heads: int, seed: int, f: int = 8, k: int = 3):
        rng = np.random.default_rng(seed)
        self.k, self.heads = k, heads
        tp = t - k + 1
        dims = [(c * k, f), (tp * f + s, 16), (16, heads)]
        self.p = []
        for a, b in dims:
            self.p += [rng.normal(0, np.sqrt(2 / (a + b)), (a, b)), np.zeros(b)]

    def forward(self, x: np.ndarray, s: np.ndarray) -> tuple:
        wc, bc, w2, b2, w3, b3 = self.p
        patches = im2col(x, self.k)
        h1 = np.tanh(patches @ wc + bc)  # (N, T', F)
        a = np.concatenate([h1.reshape(len(x), -1), s], axis=1)
        h2 = np.tanh(a @ w2 + b2)
        return h2 @ w3 + b3, (patches, h1, a, h2)

    def grads(self, x: np.ndarray, s: np.ndarray, e: np.ndarray, cache: tuple) -> list:
        wc, bc, w2, b2, w3, b3 = self.p
        patches, h1, a, h2 = cache
        dz2 = (e @ w3.T) * (1 - h2 * h2)
        da = dz2 @ w2.T
        flat = h1.shape[1] * h1.shape[2]
        dz1 = da[:, :flat].reshape(h1.shape) * (1 - h1 * h1)
        pc = patches.reshape(-1, patches.shape[2])
        return [
            pc.T @ dz1.reshape(-1, dz1.shape[2]),
            dz1.sum((0, 1)),
            a.T @ dz2,
            dz2.sum(0),
            h2.T @ e,
            e.sum(0),
        ]


def output_error(out: np.ndarray, y: np.ndarray, c: np.ndarray | None, lam: float) -> np.ndarray:
    """손실 미분: 감축은 MSE, 출력제어는 로지스틱 손실(가중 lam)."""
    e = np.zeros_like(out)
    e[:, 0] = 2 * (out[:, 0] - y) / len(y)
    if c is not None:
        e[:, 1] = lam * (1 / (1 + np.exp(-out[:, 1])) - c) / len(y)
    return e


def fit_cnn(data: tuple, future: tuple, seed: int, epochs: tuple, lam: float) -> dict:
    xc, xs, y, cur = data
    net = CurveNet(xc.shape[1], xc.shape[2], xs.shape[1], 1 if cur is None else 2, seed)
    rng = np.random.default_rng(seed)
    m = [np.zeros_like(p) for p in net.p]
    v = [np.zeros_like(p) for p in net.p]
    pred, step = {}, 0
    for epoch in range(1, max(epochs) + 1):
        order = rng.permutation(len(y))
        for i in range(0, len(y), 32):
            ids = order[i : i + 32]
            out, cache = net.forward(xc[ids], xs[ids])
            e = output_error(out, y[ids], None if cur is None else cur[ids], lam)
            step += 1
            for j, g in enumerate(net.grads(xc[ids], xs[ids], e, cache)):
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                net.p[j] -= (
                    0.003 * (m[j] / (1 - 0.9**step)) / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-8)
                )
        if epoch in epochs:
            pred[epoch] = net.forward(*future)[0]
    return pred


def cnn_estimates(
    xc: np.ndarray,
    xs: np.ndarray,
    y: np.ndarray,
    cur: np.ndarray | None,
    train: np.ndarray,
    evaluate: np.ndarray,
    epochs: tuple,
    lam: float = 0.5,
) -> dict:
    """ev-pilot estimates와 같은 규칙: 학습 구간으로 표준화, 시드 5개 평균. 감축 예측만 돌려준다."""
    mc = xc[train].mean((0, 2), keepdims=True)
    sc = np.maximum(xc[train].std((0, 2), keepdims=True), 1e-8)
    ms, ss = xs[train].mean(0), np.maximum(xs[train].std(0), 1e-8)
    yb, ysd = y[train].mean(), y[train].std()
    data = ((xc[train] - mc) / sc, (xs[train] - ms) / ss, (y[train] - yb) / ysd,
            None if cur is None else cur[train])  # fmt: skip
    future = ((xc[evaluate] - mc) / sc, (xs[evaluate] - ms) / ss)
    runs = [fit_cnn(data, future, seed, epochs, lam) for seed in SEEDS]
    return {e: np.mean([r[e][:, 0] for r in runs], axis=0) * ysd + yb for e in epochs}


# ---------- 평가 ----------
STATIC = ["temp_seoul", "temp_gap19", "rest", "sat", "sunday", "doy_sin", "doy_cos"]


class Model:
    """일평균 MLP(ev-pilot) 또는 곡선 CNN을 같은 모양으로 감싼다."""

    def __init__(self, ev, kind: str, x: pd.DataFrame, cur: pd.Series | None = None):  # noqa: ANN001
        self.ev, self.kind, self.x = ev, kind, x
        self.xc = curves(x.index) if kind != "mlp" else None
        self.cur = None if cur is None else cur.reindex(x.index).to_numpy(dtype=float)

    def estimates(self, y: np.ndarray, train: np.ndarray, evaluate: np.ndarray, epochs: tuple):
        if self.kind == "mlp":
            return self.ev.estimates(self.x.to_numpy(dtype=float), y, train, evaluate, epochs)[0]
        xs = self.x[STATIC + [c for c in self.x if c.startswith("demand")]].to_numpy(dtype=float)
        cur = self.cur if self.kind == "cnn_multi" else None
        return cnn_estimates(self.xc, xs, y, cur, train, evaluate, epochs)


def fold_score(model: Model, y: pd.Series, y_fit: pd.Series, fold: str, cal: pd.DataFrame) -> float:
    tr_end, (va, vb), (sa, sb) = FOLDS[fold]
    t = model.x.index
    yv, yf = y.reindex(t), y_fit.reindex(t)
    ok = yf.notna().to_numpy()
    ys = yf.to_numpy(dtype=float)
    train, val = (t < tr_end) & ok, (t >= va) & (t <= vb) & ok
    grid = model.estimates(ys, train, val, ue.EPOCHS)
    best = min(grid, key=lambda e: np.abs(grid[e] - ys[val]).mean())
    v = pd.DataFrame({"actual": yv[val], "score": grid[best]}, index=t[val])
    s = v.loc[sa:sb]
    rest = (cal["is_weekend"] | cal["is_holiday"]).reindex(s.index).astype(bool)
    n = int(rest.sum())
    hist = v.loc[: pd.Timestamp(sa) - pd.Timedelta(days=1), "score"].to_numpy()
    take = model.ev.allocate(hist, s["score"].to_numpy(), n)["take"].to_numpy()
    fixed, top = s.loc[rest, "actual"].mean(), s["actual"].nlargest(n).mean()
    return (s.loc[take, "actual"].mean() - fixed) / (top - fixed)


def test_predictions(model: Model, y: pd.Series, y_fit: pd.Series) -> pd.DataFrame:
    """통일 평가와 같은 분할: 학습 횟수는 2025 가을 검증으로, 재학습 ~2025-12-30, 2026년 예측."""
    t = model.x.index
    yf = y_fit.reindex(t)
    ok, ys = yf.notna().to_numpy(), yf.to_numpy(dtype=float)
    sp = ue.SPLIT
    train, val = (t < sp["train_end"]) & ok, (t >= sp["val"][0]) & (t <= sp["val"][1]) & ok
    grid = model.estimates(ys, train, val, ue.EPOCHS)
    best = min(grid, key=lambda e: np.abs(grid[e] - ys[val]).mean())
    refit, test = (t < sp["refit_end"]) & ok, t >= sp["test_start"]
    pred = model.estimates(ys, refit, test, (best,))[best]
    out = pd.DataFrame({"actual": y.reindex(t[test]), "mlp": pred}, index=t[test])
    out["sun"], out["ridge"] = out["mlp"], out["mlp"]  # season_board 형식 맞춤 (보고에는 mlp만 씀)
    return out


CANDIDATES = {  # 이름: (모델 종류, 입력, 목표, 채택 가능 여부)
    "base_value": ("mlp", "base", "value", True),
    "rank": ("mlp", "rank", "rank", True),
    "rank+demand_lag": ("mlp", "demand_anom_lag", "rank", True),
    "rank+demand(참고)": ("mlp", "demand_anom", "rank", False),
    "cnn_rank": ("cnn", "rank", "rank", True),
    "cnn_multi_rank": ("cnn_multi", "rank", "rank", True),
    "cnn_multi_rank+demand_lag": ("cnn_multi", "demand_anom_lag", "rank", True),
}


def build(ev, name: str, cur: pd.Series) -> Model:  # noqa: ANN001
    kind, inputs, _, _ = CANDIDATES[name]
    x = ci.features() if inputs == "base" else daily_inputs(inputs)
    return Model(ev, kind, x, cur if kind == "cnn_multi" else None)


def main() -> None:
    ev = ue.load_ev_pilot()
    y_all, cal, cut_days = ci.targets(), ci.calendar(), ci.curtailment_days()
    idx = ci.features().index
    cur = pd.Series(idx.isin(cut_days).astype(float), index=idx)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, lines = [], ["3순위 실험: 두 시즌 검증(2025 봄·가을)의 격차 회수 평균으로 고름", ""]
    for name, (_, _, target, adoptable) in CANDIDATES.items():
        model = build(ev, name, cur)
        scores = {}
        for case in ("market", "all"):
            y = y_all[case]
            y_fit = p2.month_rank(y.dropna()) if target == "rank" else y
            for fold in FOLDS:
                scores[f"{case}_{fold}"] = fold_score(model, y, y_fit, fold, cal)
        mean = float(np.mean(list(scores.values())))
        rows.append({"candidate": name, "adoptable": adoptable, **scores, "mean": mean})
        lines.append(
            f"{name:<28} "
            + " ".join(f"{k} {v:5.0%}" for k, v in scores.items())
            + f" | 평균 {mean:.0%}"
        )
        print(lines[-1], flush=True)
    folds = pd.DataFrame(rows)
    folds.to_csv(OUT / "folds.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    ok = folds[folds["adoptable"]].sort_values("mean", ascending=False)
    pick = ok["candidate"].iloc[0]
    lines += [
        "",
        f"-> 검증 기준 채택: {pick} (참고용 제외)",
        "",
        "2026년 시험 (고른 날 평균 감축률 %)",
    ]

    boards = []
    for name in dict.fromkeys(["base_value", "rank", pick]):
        model = build(ev, name, cur)
        target = CANDIDATES[name][2]
        for case, seasons in (("market", ("spring", "autumn")), ("all", ("spring",))):
            y = y_all[case]
            y_fit = p2.month_rank(y.dropna()) if target == "rank" else y
            p = test_predictions(model, y, y_fit)
            for season in seasons:
                board, _ = ue.season_board(p, season, ev, cal, cut_days)
                g = board.set_index("policy")
                m = g.loc["mlp"]
                boards.append(
                    {"candidate": name, "case": case, "season": season}
                    | {"fixed": g.loc["fixed", "mean_cut_pct"], "model": m["mean_cut_pct"]}
                    | {"oracle": g.loc["oracle", "mean_cut_pct"], "gap_closed": m["gap_closed"]}
                    | {"under10": m["under10"], "curtailed": m["curtailed_days"]}
                )
                b = boards[-1]
                lines.append(
                    f"  {name:<26} {case:<6} {season:<6} 고정 {b['fixed']:.2f} | "
                    f"모델 {b['model']:.2f} ({b['gap_closed']:.0%}) | 상한 {b['oracle']:.2f} | "
                    f"출력제어 {int(b['curtailed'])}일"
                )
    pd.DataFrame(boards).to_csv(
        OUT / "comparison.csv", index=False, encoding="utf-8-sig", float_format="%.4f"
    )
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[len(rows) + 2 :]))


if __name__ == "__main__":
    main()
