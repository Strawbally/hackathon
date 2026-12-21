"""본선 모델: 전날 날씨 예보로 '낮 충전 감축률'을 MLP로 예측하고 할인일을 고른다.

대회 기준상 딥러닝(MLP)이 핵심 모델이고, 선형회귀·부스팅 트리·단순 규칙은 비교 기준으로만 쓴다.
방법은 ev-pilot/(wooo-siiik)의 설계(전날 예보만 입력, 시간순 분리, 시드 평균, 하루씩 순차 배정)를
따르고, 팀이 새로 모은 데이터에 연결했다.

입력 데이터
  - 목표(2024-12 ~ 2026-08-04): data/ 1분 발전량 zip을 1시간 평균 (scripts/discount_day_forecast.py)
  - 목표(2026-08-05 ~ 10-27): data/generation/generation_hourly_20260805_20261027.csv (오픈API)
    시장 밖 태양광(PPA·BTM)이 없으므로 가을은 '시장 거래분' 기준만 쓴다 (scripts/fall_2026_check.py)
  - 날씨: data/weather/previous_runs_hourly.zip (ECMWF 하루 전 예보 10개 지점, *_d1 열만)
  - 지점 가중치: data/generation/solar_sido_weights.csv (봄·가을 정오 태양광 비중)
  - 달력: data/calendar/calendar.csv (주말·공휴일, 실제 2026 할인일)

정의
  - 낮 충전 감축률(%) = 100 × (1 − 11~14시 평균 탄소집약도 / 18~22시 평균 탄소집약도)
  - 입력은 전날 저녁에 알 수 있는 값만 쓴다. 어제 감축률(전날 18~22시 필요)은 넣지 않는다.

출력: results/mlp/ (summary.txt, metrics.csv, comparison.csv, validation.csv, predictions.csv,
      decisions_*.csv)
실행: uv run python scripts/mlp_discount_model.py
"""

import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import discount_day_forecast as base  # noqa: E402
import fall_2026_check as fall_api  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results" / "mlp"
WEATHER_ZIP = DATA / "weather" / "previous_runs_hourly.zip"
WEIGHTS = DATA / "generation" / "solar_sido_weights.csv"
CALENDAR = DATA / "calendar" / "calendar.csv"
API_CSV = DATA / "generation" / "generation_hourly_20260805_20261027.csv"

# 시간순 분리. 경계 전날은 저녁 값이 확정되기 전이라 뺀다(ev-pilot과 같음)
TRAIN_END = "2025-08-30"
VAL = ("2025-09-01", "2025-12-30")
TEST = ("2026-01-01", "2026-08-04")
SEASONS = {  # 정부 할인 기간 (가을은 발전량이 있는 10-27까지)
    "spring": ("2026-04-18", "2026-05-31", "2026-03-01"),
    "autumn": ("2026-09-05", "2026-10-27", "2026-09-01"),
}  # (시작, 끝, 주말·공휴일만 고를 때 후보 시작일)

SEEDS = (7, 19, 42, 73, 101)
EPOCHS = (25, 50, 100, 200, 400)
GRID = {
    "hidden": [(16, 8), (32, 16)],
    "activation": ["tanh", "relu"],
    "alpha": [1e-4, 1e-2, 1e-1],
}
FEATURES = [
    "rad_noon_w", "cloud_noon_w", "rad_day_w", "precip_w", "rad_noon_min", "rad_noon_std",
    "temp_seoul", "temp_dev", "doy_sin", "doy_cos", "off", "sat", "sun",
]  # fmt: skip


# ---------- 데이터 ----------


def weather_features() -> pd.DataFrame:
    """지점별 하루 전 예보를 하루 값으로 요약한다. 시각은 구간 시작 기준(11:00 = 11~12시)."""
    w = pd.read_csv(WEATHER_ZIP, parse_dates=["time"])
    w["date"] = w["time"].dt.normalize()
    weights = pd.read_csv(WEIGHTS).set_index("sido")["weight_noon_spring_autumn"]
    sites = w.drop_duplicates("site").set_index("site")["sido"]
    site_w = sites.map(weights) / sites.map(sites.value_counts())  # 같은 시도 지점은 나눠 갖는다
    site_w /= site_w.sum()

    noon = w[w["time"].dt.hour.between(11, 13)]
    rad = noon.pivot_table(index="date", columns="site", values="radiation_d1")
    cloud = noon.pivot_table(index="date", columns="site", values="cloud_d1")
    rad_day = w.pivot_table(index="date", columns="site", values="radiation_d1", aggfunc="sum")
    precip = w.pivot_table(index="date", columns="site", values="precip_d1", aggfunc="sum")
    seoul = w[w["site"] == "서울"].groupby("date")["temp_d1"].mean()
    f = pd.DataFrame(
        {
            "rad_noon_w": rad @ site_w[rad.columns],
            "cloud_noon_w": cloud @ site_w[cloud.columns],
            "rad_day_w": rad_day @ site_w[rad_day.columns] / 1000,  # kWh/m²
            "precip_w": precip @ site_w[precip.columns],
            "rad_noon_min": rad.min(axis=1),
            "rad_noon_std": rad.std(axis=1),
            "temp_seoul": seoul,
            "temp_dev": (seoul - 18).abs(),  # 냉난방 수요
        }
    )
    return f


def calendar_features() -> pd.DataFrame:
    c = pd.read_csv(CALENDAR, parse_dates=["date"]).set_index("date")
    doy = c.index.day_of_year
    return pd.DataFrame(
        {
            "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25),
            "off": ((c["is_weekend"] == 1) | (c["is_holiday"] == 1)).astype(int),
            "sat": (c.index.day_of_week == 5).astype(int),
            "sun": (c.index.day_of_week == 6).astype(int),
            "candidate": c["is_candidate"],
            "fixed": c["is_discount_2026"],
        },
        index=c.index,
    )


def daily_targets(ci: pd.Series) -> pd.DataFrame:
    hour = ci.index.hour
    day = ci[(hour >= 11) & (hour <= 13)].groupby(ci.index[(hour >= 11) & (hour <= 13)].date)
    eve = ci[(hour >= 18) & (hour <= 21)].groupby(ci.index[(hour >= 18) & (hour <= 21)].date)
    d, e = day.mean(), eve.mean()
    out = pd.DataFrame({"pct": 100 * (1 - d / e), "grams": e - d})
    out.index = pd.to_datetime(out.index)
    return out


def targets() -> dict[str, pd.DataFrame]:
    """case별 날짜×(pct, grams). market은 1분 자료 뒤에 오픈API 가을 자료를 잇는다."""
    gen = base.hourly_generation()
    allc = daily_targets(base.carbon_intensity(gen, list(base.EF))).loc[: TEST[1]]
    market = daily_targets(base.carbon_intensity(gen, base.MARKET)).loc[: TEST[1]]
    api = pd.read_csv(API_CSV, parse_dates=["time"]).set_index("time")
    autumn = daily_targets(fall_api.api_carbon_intensity(api))
    return {"market": pd.concat([market, autumn]), "all": allc}


# ---------- 모델 ----------


def mlp_checkpoints(
    x: np.ndarray, y: np.ndarray, future: np.ndarray, cfg: dict, epochs: tuple[int, ...]
) -> dict[int, np.ndarray]:
    """시드 5개로 학습하고, 지정한 학습 횟수(epoch)마다 예측을 평균한다. 입력·목표는 표준화된 값."""
    preds = {e: [] for e in epochs}
    for seed in SEEDS:
        net = MLPRegressor(
            hidden_layer_sizes=cfg["hidden"],
            activation=cfg["activation"],
            alpha=cfg["alpha"],
            batch_size=32,
            learning_rate_init=0.003,
            random_state=seed,
        )
        for epoch in range(1, max(epochs) + 1):
            net.partial_fit(x, y)  # 한 번 호출 = 한 epoch(섞어서 미니배치 32)
            if epoch in epochs:
                preds[epoch].append(net.predict(future))
    return {e: np.mean(p, axis=0) for e, p in preds.items()}


def fit_predict(
    d: pd.DataFrame,
    target: str,
    train: pd.Series,
    future: pd.Series,
    cfg: dict | None = None,
    epochs: tuple[int, ...] = EPOCHS,
) -> dict:
    """표준화는 학습 구간 안에서만 한다. cfg가 없으면 GRID 전체의 epoch별 예측을 돌려준다."""
    a, b = d.loc[train, FEATURES].to_numpy(float), d.loc[train, target].to_numpy(float)
    fut = d.loc[future, FEATURES].to_numpy(float)
    sx = StandardScaler().fit(a)
    mu, sd = b.mean(), b.std()
    xa, xf, yb = sx.transform(a), sx.transform(fut), (b - mu) / sd
    configs = (
        [cfg]
        if cfg
        else [dict(zip(GRID, v, strict=True)) for v in itertools.product(*GRID.values())]
    )
    out = {}
    for c in configs:
        for e, p in mlp_checkpoints(xa, yb, xf, c, epochs).items():
            out[(c["hidden"], c["activation"], c["alpha"], e)] = p * sd + mu
    return out


def baselines(d: pd.DataFrame, target: str, train: pd.Series, future: pd.Series) -> pd.DataFrame:
    a, b = d.loc[train, FEATURES], d.loc[train, target]
    fut = d.loc[future]
    sx = StandardScaler().fit(a)
    ridge = Ridge(alpha=1.0).fit(sx.transform(a), b)
    hgb = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_depth=3, min_samples_leaf=15, random_state=0
    ).fit(a, b)
    monthly = b.groupby(b.index.month).mean()
    return pd.DataFrame(
        {
            "monthly": fut.index.month.map(monthly).to_numpy(),
            "lag2": d[target].shift(2).loc[future].to_numpy(),  # 전날 저녁에 확정된 가장 최근 값
            "ridge": ridge.predict(sx.transform(fut[FEATURES])),
            "hgb": hgb.predict(fut[FEATURES]),
            "sun_rule": fut["rad_noon_w"].to_numpy(),  # 예측값이 아니라 순위용 점수
        },
        index=fut.index,
    )


# ---------- 할인일 배정 ----------


def allocate(history: np.ndarray, scores: np.ndarray, slots: int) -> np.ndarray:
    """하루씩 결정한다. 직전 42개 예측값 분포의 (1 − 남은 할인일/남은 후보일) 분위수 이상이면 할인.

    그날까지의 예측과 달력만 쓰므로 미래 날씨를 보지 않는다(ev-pilot/run.py의 allocate와 같은 규칙).
    """
    memory = list(history)
    if not memory or not 0 <= slots <= len(scores):
        raise ValueError("history가 비었거나 할인일 수가 맞지 않습니다")
    take = np.zeros(len(scores), dtype=bool)
    for i, score in enumerate(scores):
        left = len(scores) - i
        threshold = np.quantile(memory[-42:], 1 - slots / left)
        take[i] = bool(slots and (slots == left or score >= threshold))
        slots -= int(take[i])
        memory.append(score)
    assert slots == 0
    return take


POLICIES = {
    "fixed": "고정 할인일 (정부 달력)",
    "sun_rule": "규칙: 가중 일사량 순",
    "ridge": "선형회귀 (기준)",
    "hgb": "부스팅 트리 (기준)",
    "mlp": "MLP (본선)",
    "oracle": "완벽 예보 (상한)",
}


def choose_days(p: pd.DataFrame, season: str, pool: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """pool='any': 할인 기간의 모든 날 중에서, pool='offday': 계절 주말·공휴일 중에서 고른다."""
    start, end, cand_start = SEASONS[season]
    slots = int(p.loc[start:end, "fixed"].sum())
    if pool == "any":
        mask = (p.index >= start) & (p.index <= end)
        hist_mask = p.index < start
    else:
        mask = (p.index >= cand_start) & (p.index <= end) & (p["candidate"] == 1)
        hist_mask = (p.index < cand_start) & (p["off"] == 1)
    window = p[mask].copy()
    for col in ("sun_rule", "ridge", "hgb", "mlp"):
        window[col + "_take"] = allocate(
            p.loc[hist_mask, col].to_numpy(), window[col].to_numpy(), slots
        )
    window["fixed_take"] = window["fixed"] == 1
    window["oracle_take"] = window.index.isin(window["actual_pct"].nlargest(slots).index)
    rows = []
    for key, name in POLICIES.items():
        s = window[window[key + "_take"]]
        rows.append(
            {
                "season": season, "pool": pool, "policy": key, "name": name, "days": len(s),
                "mean_pct": s["actual_pct"].mean(), "mean_g_per_kwh": s["actual_grams"].mean(),
                "under10": int((s["actual_pct"] < 10).sum()),
                "new_days": int((s["fixed"] == 0).sum()),
            }
        )  # fmt: skip
    return pd.DataFrame(rows), window


# ---------- 실행 ----------


def metrics(p: pd.DataFrame, period: str, case: str) -> list[dict]:
    rows = []
    for m in ("monthly", "lag2", "ridge", "hgb", "mlp"):
        err = (p[m] - p["actual_pct"]).dropna()
        rows.append(
            {
                "case": case, "period": period, "model": m, "days": len(err),
                "mae": err.abs().mean(), "rmse": np.sqrt((err**2).mean()),
                "r": p[[m, "actual_pct"]].dropna().corr().iloc[0, 1],
            }
        )  # fmt: skip
    return rows


def run_case(case: str, tgt: pd.DataFrame, feats: pd.DataFrame, log: list[str]) -> tuple:
    d = feats.join(tgt, how="inner").dropna(subset=FEATURES)
    d = d.rename(columns={"pct": "actual_pct", "grams": "actual_grams"})
    has_y = d["actual_pct"].notna()
    idx = d.index
    train = has_y & (idx <= TRAIN_END)
    val = has_y & (idx >= VAL[0]) & (idx <= VAL[1])
    refit = has_y & (idx <= VAL[1])
    test = (idx >= TEST[0]) & (idx <= TEST[1])

    # 1) 검증 구간에서 구조·규제·학습 횟수 고르기
    grid = fit_predict(d, "actual_pct", train, val)
    y_val = d.loc[val, "actual_pct"].to_numpy()
    val_mae = pd.Series({k: np.abs(v - y_val).mean() for k, v in grid.items()}).sort_values()
    hidden, act, alpha, epoch = val_mae.index[0]
    cfg = {"hidden": hidden, "activation": act, "alpha": alpha}
    log += [
        f"[{case}] 학습 {train.sum()}일 / 검증 {val.sum()}일 / "
        f"재학습 {refit.sum()}일 / 시험 {test.sum()}일",
        f"[{case}] 검증으로 고른 MLP: 은닉층 {hidden}, {act}, L2 {alpha:g}, {epoch}회 학습 "
        f"(검증 오차 {val_mae.iloc[0]:.2f}%p, 격자 {len(val_mae)}개 중 1위)",
    ]

    # 2) 2025-12-30까지로 다시 학습 → 2026-01 ~ 08-04 시험 (봄 할인 기간 포함)
    p = baselines(d, "actual_pct", refit, test)
    p["mlp"] = fit_predict(d, "actual_pct", refit, test, cfg, (epoch,))[(hidden, act, alpha, epoch)]
    parts = [p]

    # 3) 가을: 같은 설정을 고정하고 2026-08-04까지로 다시 학습 → 08-05 이후 예측
    autumn = idx > TEST[1]
    if case == "market" and autumn.any():
        upto = has_y & (idx <= TEST[1])
        q = baselines(d, "actual_pct", upto, autumn)
        q["mlp"] = fit_predict(d, "actual_pct", upto, autumn, cfg, (epoch,))[
            (hidden, act, alpha, epoch)
        ]
        parts.append(q)
    p = pd.concat(parts).join(d[["actual_pct", "actual_grams", "off", "candidate", "fixed"]])
    p.insert(0, "case", case)
    return p, val_mae


def main() -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    feats = weather_features().join(calendar_features(), how="inner")
    log: list[str] = []
    preds, mets, boards, vals = [], [], [], []
    for case, tgt in targets().items():
        p, val_mae = run_case(case, tgt, feats, log)
        names = ["hidden", "activation", "alpha", "epoch"]
        vals.append(val_mae.rename("val_mae").rename_axis(names).reset_index().assign(case=case))
        mets += metrics(p.loc[TEST[0] : TEST[1]], "2026-01~08-04", case)
        seasons = ["spring", "autumn"] if case == "market" else ["spring"]
        if case == "market":
            mets += metrics(
                p.loc[SEASONS["autumn"][0] : SEASONS["autumn"][1]], "2026 가을 9/5~10/27", case
            )
        for season in seasons:
            for pool in ("any", "offday"):
                start, end, cand_start = SEASONS[season]
                n_pool = int(p.loc[cand_start:end, "candidate"].sum())
                if pool == "offday" and n_pool == p.loc[start:end, "fixed"].sum():
                    # 가을은 9/1~10/27 주말·공휴일이 정부 할인일과 같은 20일이라 고를 여지가 없다
                    log.append(
                        f"[{case}] {season} 주말·공휴일 후보 {n_pool}일 = 할인일 수라 비교 생략"
                    )
                    continue
                board, window = choose_days(p, season, pool)
                boards.append(board.assign(case=case))
                window.to_csv(OUT / f"decisions_{case}_{season}_{pool}.csv", index_label="date")
        preds.append(p)

    pd.concat(preds).to_csv(OUT / "predictions.csv", index_label="date", float_format="%.4f")
    met = pd.DataFrame(mets)
    met.to_csv(OUT / "metrics.csv", index=False, float_format="%.4f")
    board = pd.concat(boards)
    board.to_csv(OUT / "comparison.csv", index=False, float_format="%.3f")
    pd.concat(vals).to_csv(OUT / "validation.csv", index=False, float_format="%.4f")
    write_summary(log, met, board)


MODEL_NAMES = {
    "monthly": "월 평균 (AI 없음)", "lag2": "이틀 전 값 (AI 없음)", "ridge": "선형회귀 (기준)",
    "hgb": "부스팅 트리 (기준)", "mlp": "MLP (본선)",
}  # fmt: skip
CASE_NAMES = {"market": "시장 거래분 기준", "all": "PPA·BTM 태양광 포함"}
SEASON_NAMES = {"spring": "2026 봄 (4/18~5/31)", "autumn": "2026 가을 (9/5~10/27)"}
POOL_NAMES = {"any": "할인 기간의 모든 날 중에서", "offday": "계절 주말·공휴일 중에서"}


def write_summary(log: list[str], met: pd.DataFrame, board: pd.DataFrame) -> None:
    lines = ["본선 MLP: 전날 예보로 낮 충전 감축률 예측과 할인일 고르기", "", *log, ""]
    lines.append("1) 감축률 예측 정확도 (단위 %p)")
    for (case, period), g in met.groupby(["case", "period"], sort=False):
        lines.append(f"  [{CASE_NAMES[case]}] {period} ({g['days'].max()}일)")
        for _, r in g.iterrows():
            lines.append(
                f"    {MODEL_NAMES[r['model']]:<16} 평균 오차 {r['mae']:5.2f}"
                f" | RMSE {r['rmse']:5.2f} | 상관 {r['r']:.2f}"
            )
    lines += [
        "",
        "2) 할인일 고르기 (같은 일수, 고른 날의 실제 평균 감축률. 모델은 하루씩 순차 결정)",
    ]
    for (case, season, pool), g in board.groupby(["case", "season", "pool"], sort=False):
        lines.append(
            f"  [{CASE_NAMES[case]}] {SEASON_NAMES[season]}, "
            f"{POOL_NAMES[pool]} {g['days'].iloc[0]}일"
        )
        for _, r in g.iterrows():
            lines.append(
                f"    {r['name']:<20} 평균 감축 {r['mean_pct']:5.2f}%"
                f" | {r['mean_g_per_kwh']:6.1f} g/kWh"
                f" | 10% 미만 {r['under10']}일 | 정부 달력에 없던 날 {r['new_days']}일"
            )
    text = "\n".join(lines) + "\n"
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
