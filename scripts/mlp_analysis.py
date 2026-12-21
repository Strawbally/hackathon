"""본선 MLP 결과의 추가 분석: 우연이 아닌지, 탄소량으로 얼마인지, 무엇을 보고 판단하는지.

scripts/mlp_discount_model.py를 먼저 실행해 results/mlp/의 예측·결정 파일이 있어야 한다.

1) 신뢰성
   - 무작위 기준: 같은 후보일에서 같은 일수를 무작위로 10,000번 골랐을 때, 고정 달력과 MLP가
     상위 몇 %인가
   - 부트스트랩: 고른 날을 다시 뽑아 (MLP − 고정), (MLP − 선형회귀) 평균 차이의 95% 구간
   - 시드: 시드 5개 묶음을 다섯 번 바꿔 다시 학습했을 때 고른 날 평균이 얼마나 흔들리는가
2) 탄소량 환산
   - 날짜별 저녁−낮 탄소집약도 차이(g/kWh = kg/MWh)에 하루 이동 전력량을 곱한다.
   - 이동량은 D의 추정(data/reference/ev_charging_response.md)을 쓴다. 봄 할인 대상 충전량
     1.55~1.88 GWh(17일)를 하루 평균으로 나눴다. 가을은 집계가 없어 봄 값을 그대로 가정한다.
     상한: 할인 시간 충전 전부가 저녁에서 옮겨 왔다고 가정
     보수: 할인으로 늘어난 몫(일평균 393건 ÷ 4,654건)만 옮겨 왔다고 가정
3) 해석 (시장 거래분, 2026-01 ~ 08-04 시험 구간)
   - 순열 중요도: 입력 하나를 섞었을 때 평균 오차가 얼마나 커지는가 (20회 평균)
   - 반응 곡선: 2026 봄(3~5월) 날들에서 가중 일사량만 바꿨을 때의 평균 예측, 평일 / 쉬는 날

출력: results/mlp/analysis/ (summary.txt, *.csv, *.png)
실행: uv run python scripts/mlp_analysis.py (약 2분)
"""

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_inputs as ci  # noqa: E402
import mlp_discount_model as mm  # noqa: E402

OUT = mm.OUT / "analysis"
RNG = np.random.default_rng(0)
N_RANDOM, N_BOOT, N_PERM = 10_000, 10_000, 20
SEED_GROUPS = [mm.SEEDS] + [tuple(range(k, k + 5)) for k in (1, 11, 21, 31)]
CHOSEN = {  # mlp_discount_model.py가 2025 가을 검증으로 고른 설정 (results/mlp/summary.txt)
    "market": ({"hidden": (32, 16), "activation": "tanh", "alpha": 1e-4}, 50),
    "all": ({"hidden": (16, 8), "activation": "tanh", "alpha": 1e-1}, 100),
}
# D의 봄 충전량 추정 (ev_charging_response.md 3절): 할인 대상 총량 ÷ 17일
SPRING_KWH = (75_458_441 / 48.6, 75_458_441 / 40.1)  # 1.55 ~ 1.88 GWh
SHIFT_SHARE = 393 / 4_654  # 할인으로 늘어난 충전 건수의 비중
CASES = [
    ("market", "spring", "any"),
    ("market", "spring", "offday"),
    ("market", "autumn", "any"),
    ("all", "spring", "any"),
    ("all", "spring", "offday"),
]
LABEL = {"market": "시장", "all": "PPA 포함", "spring": "봄", "autumn": "가을",
         "any": "모든 날", "offday": "주말·공휴일만"}  # fmt: skip

# 차트 색 (dataviz 기본 팔레트, 밝은 배경)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b3b3b3"


# ---------- 날짜별 저녁−낮 차이 (g/kWh) ----------


def hourly_ci() -> dict[str, pd.Series]:
    """common_inputs.py와 같은 규칙의 시간별 탄소집약도 (감축률이 같은지 아래에서 확인)."""
    ef = ci.emission_factors()
    cols = list(ef.index)
    df = pd.read_csv(ci.MINUTE_ZIP, encoding="utf-8-sig", parse_dates=["날짜"])
    df = df.drop_duplicates("날짜").set_index("날짜")[cols].clip(lower=0)
    hourly = df.resample("h").mean()[df.iloc[:, 0].resample("h").count() >= 57]
    out = {}
    for case, use in (("all", cols), ("market", [c for c in cols if c not in ci.OFF_MARKET])):
        g = hourly[use]
        out[case] = (g * ef[use]).sum(axis=1) / g.sum(axis=1)
    g = pd.read_csv(ci.API_GEN, encoding="utf-8-sig", parse_dates=["time"]).set_index("time")
    renew = g["신재생·기타"]
    night = renew[renew.index.hour <= 4]
    base = night.groupby(night.index.normalize()).mean()
    base = pd.Series(renew.index.normalize().map(base), index=renew.index).clip(upper=renew)
    co2 = sum(g[a] * ef[m] for a, m in ci.API_TO_MINUTE.items())
    co2 = co2 + base * ef["신에너지 및 기타"] + (renew - base) * ef["태양광(시장)"]
    api = co2 / (g[list(ci.API_TO_MINUTE)].sum(axis=1) + renew)
    out["market"] = pd.concat([out["market"].loc[:"2026-08-04 23:00"], api.loc["2026-08-05":]])
    return out


def daily_grams() -> pd.DataFrame:
    rows = {}
    for case, s in hourly_ci().items():
        date, hour = s.index.normalize(), s.index.hour
        day = s[np.isin(hour, ci.NOON)].groupby(date[np.isin(hour, ci.NOON)]).agg(["mean", "count"])
        eve = s[np.isin(hour, ci.EVENING)].groupby(date[np.isin(hour, ci.EVENING)])
        eve = eve.agg(["mean", "count"])
        d = day["mean"].where(day["count"] == len(ci.NOON))
        e = eve["mean"].where(eve["count"] == len(ci.EVENING))
        rows[case] = e - d
        check = (100 * (e - d) / e).reindex(ci.targets()[case].dropna().index)
        assert np.allclose(check, ci.targets()[case].dropna(), atol=1e-6), case
    return pd.DataFrame(rows)


# ---------- 1) 신뢰성 ----------


def decisions(case: str, season: str, pool: str) -> pd.DataFrame:
    return pd.read_csv(
        mm.OUT / f"decisions_{case}_{season}_{pool}.csv", parse_dates=["date"], index_col="date"
    )


def robustness() -> pd.DataFrame:
    rows = []
    for case, season, pool in CASES:
        w = decisions(case, season, pool)
        y = w["actual_pct"].to_numpy()
        n = int(w["fixed_take"].sum())
        rand = np.array([RNG.choice(y, n, replace=False).mean() for _ in range(N_RANDOM)])
        picks = {
            k: w.loc[w[f"{k}_take"], "actual_pct"].to_numpy() for k in ("fixed", "mlp", "ridge")
        }

        def boot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            ia = RNG.integers(0, len(a), (N_BOOT, len(a)))
            ib = RNG.integers(0, len(b), (N_BOOT, len(b)))
            return a[ia].mean(1) - b[ib].mean(1)

        d_fixed, d_ridge = boot(picks["mlp"], picks["fixed"]), boot(picks["mlp"], picks["ridge"])
        rows.append(
            {
                "case": case, "season": season, "pool": pool, "days": n, "candidates": len(y),
                "random_mean": rand.mean(),
                "fixed_pctile": (rand < picks["fixed"].mean()).mean(),
                "mlp_pctile": (rand < picks["mlp"].mean()).mean(),
                "mlp_minus_fixed": picks["mlp"].mean() - picks["fixed"].mean(),
                "mlp_fixed_lo": np.quantile(d_fixed, 0.025),
                "mlp_fixed_hi": np.quantile(d_fixed, 0.975),
                "p_mlp_gt_fixed": (d_fixed > 0).mean(),
                "mlp_minus_ridge": picks["mlp"].mean() - picks["ridge"].mean(),
                "mlp_ridge_lo": np.quantile(d_ridge, 0.025),
                "mlp_ridge_hi": np.quantile(d_ridge, 0.975),
                "p_mlp_gt_ridge": (d_ridge > 0).mean(),
            }
        )  # fmt: skip
        rows[-1]["_rand"] = rand
    return pd.DataFrame(rows)


def seed_runs() -> pd.DataFrame:
    """시드 묶음만 바꿔 다시 학습하고 같은 규칙으로 할인일을 고른다."""
    preds = pd.read_csv(mm.OUT / "predictions.csv", parse_dates=["date"], index_col="date")
    targets = mm.targets()
    feats = mm.weather_features().join(mm.calendar_features(), how="inner")
    rows = []
    original = mm.SEEDS
    try:
        for g, seeds in enumerate(SEED_GROUPS):
            mm.SEEDS = seeds
            for case in ("market", "all"):
                cfg, ep = CHOSEN[case]
                key = (cfg["hidden"], cfg["activation"], cfg["alpha"], ep)
                d = feats.join(targets[case].rename("actual_pct"), how="inner")
                d = d.dropna(subset=mm.FEATURES)
                idx = d.index
                p = preds[preds["case"] == case].copy()

                def run(end: str, start: str, d=d, idx=idx, cfg=cfg, ep=ep, key=key) -> pd.Series:  # noqa: ANN001
                    tr, fu = pd.Series(idx <= end, index=idx), pd.Series(idx >= start, index=idx)
                    return pd.Series(
                        mm.fit_predict(d, "actual_pct", tr, fu, cfg, (ep,))[key], idx[fu]
                    )

                new = run(mm.VAL[1], mm.TEST[0])
                if case == "market":
                    late = run(mm.TEST[1], "2026-08-05")
                    new.loc[late.index] = late
                p["mlp"] = new.reindex(p.index)
                for c, season, pool in CASES:
                    if c != case:
                        continue
                    board, _ = mm.choose_days(p, season, pool)
                    v = board.set_index("policy").loc["mlp", "mean_pct"]
                    rows.append({"group": g, "seeds": str(seeds), "case": case, "season": season,
                                 "pool": pool, "mlp_mean_pct": v})  # fmt: skip
    finally:
        mm.SEEDS = original
    return pd.DataFrame(rows)


# ---------- 2) 탄소량 ----------


def carbon(grams: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case, season, pool in CASES:
        w = decisions(case, season, pool).join(grams[case].rename("g"))
        for key in ("fixed", "ridge", "mlp", "oracle"):
            g = w.loc[w[f"{key}_take"], "g"]
            for scen, share in (("상한", 1.0), ("보수", SHIFT_SHARE)):
                per_day = np.array(SPRING_KWH) / 17 * share  # kWh/일
                t = g.sum() * per_day / 1e6  # g/kWh × kWh → g → t
                rows.append(
                    {"case": case, "season": season, "pool": pool, "policy": key,
                     "scenario": scen, "kg_per_mwh": g.mean(), "t_low": t[0], "t_high": t[1]}
                )  # fmt: skip
    return pd.DataFrame(rows)


# ---------- 3) 해석 ----------


class Ensemble:
    """mlp_discount_model.fit_predict와 같은 학습을 하되, 학습된 모델을 남긴다."""

    def __init__(self, d: pd.DataFrame, train: pd.Series, cfg: dict, epochs: int) -> None:
        a = d.loc[train, mm.FEATURES].to_numpy(float)
        b = d.loc[train, "actual_pct"].to_numpy(float)
        self.sx, self.mu, self.sd = StandardScaler().fit(a), b.mean(), b.std()
        xa, yb = self.sx.transform(a), (b - self.mu) / self.sd
        self.nets = []
        for seed in mm.SEEDS:
            net = MLPRegressor(
                hidden_layer_sizes=cfg["hidden"], activation=cfg["activation"], alpha=cfg["alpha"],
                batch_size=32, learning_rate_init=0.003, random_state=seed,
            )  # fmt: skip
            for _ in range(epochs):
                net.partial_fit(xa, yb)
            self.nets.append(net)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        z = self.sx.transform(x[mm.FEATURES].to_numpy(float))
        return np.mean([n.predict(z) for n in self.nets], axis=0) * self.sd + self.mu


FEATURE_NAMES = {
    "rad_noon_w": "정오 일사량 (가중)", "cloud_noon_w": "정오 운량 (가중)",
    "rad_day_w": "하루 일사량 (가중)", "precip_w": "강수 (가중)",
    "rad_noon_min": "가장 흐린 지점 일사량", "rad_noon_std": "지점 간 일사량 편차",
    "temp_seoul": "서울 기온", "temp_dev": "기온의 18°C 차이", "doy_sin": "연중 날짜 (sin)",
    "doy_cos": "연중 날짜 (cos)", "off": "주말·공휴일", "sat": "토요일", "sun": "일요일",
}  # fmt: skip


def interpret() -> tuple[pd.DataFrame, pd.DataFrame, float]:
    feats = mm.weather_features().join(mm.calendar_features(), how="inner")
    d = feats.join(mm.targets()["market"].rename("actual_pct"), how="inner")
    d = d.dropna(subset=mm.FEATURES)
    cfg, ep = CHOSEN["market"]
    model = Ensemble(d, pd.Series(d.index <= mm.VAL[1], index=d.index), cfg, ep)
    test = d.loc[mm.TEST[0] : mm.TEST[1]]
    saved = pd.read_csv(mm.OUT / "predictions.csv", parse_dates=["date"], index_col="date")
    saved = saved[saved["case"] == "market"].loc[test.index, "mlp"]
    gap = float(np.abs(model.predict(test) - saved).max())  # 저장된 예측과 같은지 확인
    base = np.abs(model.predict(test) - test["actual_pct"]).mean()
    imp = []
    for f in mm.FEATURES:
        inc = []
        for _ in range(N_PERM):
            x = test.copy()
            x[f] = RNG.permutation(x[f].to_numpy())
            inc.append(np.abs(model.predict(x) - test["actual_pct"]).mean() - base)
        imp.append({"feature": f, "name": FEATURE_NAMES[f], "mae_increase": np.mean(inc),
                    "sd": np.std(inc)})  # fmt: skip
    imp = pd.DataFrame(imp).sort_values("mae_increase", ascending=False)

    spring = test[test.index.month.isin([3, 4, 5])]
    grid = np.linspace(spring["rad_noon_w"].quantile(0.05), spring["rad_noon_w"].quantile(0.95), 25)
    curves = []
    for label, rows in (
        ("평일", spring[spring["off"] == 0]),
        ("쉬는 날", spring[spring["off"] == 1]),
    ):
        for r in grid:
            x = rows.copy()
            x["rad_noon_w"] = r
            curves.append({"group": label, "rad_noon_w": r, "pred": model.predict(x).mean(),
                           "days": len(rows)})  # fmt: skip
    return imp, pd.DataFrame(curves), gap


# ---------- 그림 ----------


def style(ax: plt.Axes) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_importance(imp: pd.DataFrame) -> None:
    s = imp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(s["name"], s["mae_increase"], color=BLUE, height=0.6)
    for y, v in enumerate(s["mae_increase"]):
        ax.text(v + 0.03, y, f"{v:.2f}", va="center", fontsize=8, color=INK2)
    style(ax)
    ax.set_xlabel("섞었을 때 평균 오차 증가 (%p)", color=INK2, fontsize=9)
    ax.set_title("MLP 입력 중요도 (시장 거래분, 2026-01~08 시험, 20회 평균)",
                 loc="left", fontsize=11, color=INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "importance.png", dpi=160)
    plt.close(fig)


def plot_response(curves: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for label, color in (("쉬는 날", BLUE), ("평일", ORANGE)):
        c = curves[curves["group"] == label]
        ax.plot(c["rad_noon_w"], c["pred"], color=color, linewidth=2)
        ax.text(c["rad_noon_w"].iloc[-1] + 8, c["pred"].iloc[-1],
                f"{label} ({c['days'].iloc[0]}일)", va="center", fontsize=9, color=INK)  # fmt: skip
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_xlim(right=curves["rad_noon_w"].max() + 130)
    ax.set_xlabel("전날 예보한 정오 일사량, 시도 가중 (W/m²)", color=INK2, fontsize=9)
    ax.set_ylabel("예측 감축률 평균 (%)", color=INK2, fontsize=9)
    ax.set_title("일사량만 바꿨을 때 MLP 예측 (2026년 3~5월, 시장 거래분)",
                 loc="left", fontsize=11, color=INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "response.png", dpi=160)
    plt.close(fig)


def plot_random(rob: pd.DataFrame) -> None:
    show = rob[rob["pool"] == "any"].reset_index(drop=True)
    fig, axes = plt.subplots(1, len(show), figsize=(4 * len(show), 3.6), sharey=False)
    for ax, (_, r) in zip(np.atleast_1d(axes), show.iterrows(), strict=True):
        w = decisions(r["case"], r["season"], r["pool"])
        ax.hist(r["_rand"], bins=50, color=GRAY, edgecolor="white", linewidth=0.5)
        top = ax.get_ylim()[1]
        # 고정은 선 왼쪽, MLP는 선 오른쪽에 써서 겹치지 않게 한다
        for key, name, color, ha in (
            ("fixed", "고정", ORANGE, "right"),
            ("mlp", "MLP", BLUE, "left"),
        ):
            v = w.loc[w[f"{key}_take"], "actual_pct"].mean()
            ax.axvline(v, color=color, linewidth=2)
            pct = r[f"{key}_pctile"]
            pad = " " if ha == "left" else ""
            tail = " " if ha == "right" else ""
            text = f"{pad}{name} {v:.1f}%{tail}\n{pad}상위 {1 - pct:.1%}{tail}"
            ax.text(v, top * 0.97, text,
                    va="top", ha=ha, fontsize=8, color=INK)  # fmt: skip
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + (hi - lo) * 0.25)
        style(ax)
        ax.grid(False)
        ax.set_yticks([])
        title = f"{LABEL[r['case']]} · {LABEL[r['season']]} ({r['days']}일 / {r['candidates']}일)"
        ax.set_title(title,
                     loc="left", fontsize=10, color=INK)  # fmt: skip
        ax.set_xlabel("고른 날 평균 감축률 (%)", color=INK2, fontsize=9)
    fig.suptitle("무작위로 고른 10,000가지와 비교", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "random_selection.png", dpi=160)
    plt.close(fig)


# ---------- 실행 ----------


def name_of(r: pd.Series) -> str:
    return f"{LABEL[r['case']]}·{LABEL[r['season']]}·{LABEL[r['pool']]}"


def main() -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    OUT.mkdir(parents=True, exist_ok=True)

    rob = robustness()
    rob.drop(columns="_rand").to_csv(OUT / "robustness.csv", index=False, float_format="%.4f")
    seeds = seed_runs()
    seeds.to_csv(OUT / "seeds.csv", index=False, float_format="%.4f")
    carb = carbon(daily_grams())
    carb.to_csv(OUT / "carbon.csv", index=False, float_format="%.3f")
    imp, curves, gap = interpret()
    imp.to_csv(OUT / "importance.csv", index=False, float_format="%.4f")
    curves.to_csv(OUT / "response.csv", index=False, float_format="%.4f")
    plot_importance(imp)
    plot_response(curves)
    plot_random(rob)

    L = ["본선 MLP 추가 분석", ""]
    L.append("1) 신뢰성")
    L.append("  무작위 10,000번과 비교 (상위 % = 무작위 선택 중 이보다 좋은 비율)")
    for _, r in rob.iterrows():
        L.append(
            f"    {name_of(r)} {r['days']}/{r['candidates']}일: "
            f"무작위 평균 {r['random_mean']:.2f}% | 고정 상위 {1 - r['fixed_pctile']:.1%} | "
            f"MLP 상위 {1 - r['mlp_pctile']:.1%}"
        )
    L.append("  부트스트랩 (고른 날 평균 차이, 95% 구간, 차이가 0보다 클 확률)")
    for _, r in rob.iterrows():
        L.append(
            f"    {name_of(r)}: "
            f"MLP−고정 {r['mlp_minus_fixed']:+.2f}%p "
            f"[{r['mlp_fixed_lo']:+.2f}, {r['mlp_fixed_hi']:+.2f}]"
            f" P={r['p_mlp_gt_fixed']:.2f} | MLP−선형 {r['mlp_minus_ridge']:+.2f}%p "
            f"[{r['mlp_ridge_lo']:+.2f}, {r['mlp_ridge_hi']:+.2f}] P={r['p_mlp_gt_ridge']:.2f}"
        )
    L.append(f"  시드 묶음 {len(SEED_GROUPS)}개로 다시 학습한 MLP 고른 날 평균 (최소~최대)")
    for (case, season, pool), g in seeds.groupby(["case", "season", "pool"], sort=False):
        fx = decisions(case, season, pool)
        fx = fx.loc[fx["fixed_take"], "actual_pct"].mean()
        L.append(
            f"    {LABEL[case]}·{LABEL[season]}·{LABEL[pool]}: {g['mlp_mean_pct'].min():.2f} ~ "
            f"{g['mlp_mean_pct'].max():.2f}% (평균 {g['mlp_mean_pct'].mean():.2f}, 고정 {fx:.2f})"
        )
    L += ["", "2) 탄소량 (이동 전력 1MWh당 kg, 시즌 합계 t = 하루 이동량 × 고른 날 차이 합)"]
    lo_mwh, hi_mwh = (k / 17 / 1000 for k in SPRING_KWH)
    L.append(f"  하루 이동량: 상한 {lo_mwh:.0f}~{hi_mwh:.0f} MWh "
             f"(할인 대상 충전 전부), 보수 그 {SHIFT_SHARE:.1%} (할인으로 늘어난 몫)")  # fmt: skip
    for (case, season, pool), g in carb.groupby(["case", "season", "pool"], sort=False):
        L.append(f"  {LABEL[case]}·{LABEL[season]}·{LABEL[pool]}")
        for policy, h in g.groupby("policy", sort=False):
            up, lo = h.set_index("scenario").loc["상한"], h.set_index("scenario").loc["보수"]
            L.append(
                f"    {policy:<7} {up['kg_per_mwh']:6.1f} kg/MWh"
                f" | 상한 {up['t_low']:6.1f}~{up['t_high']:6.1f} t"
                f" | 보수 {lo['t_low']:5.1f}~{lo['t_high']:5.1f} t"
            )
    L += ["", "3) 해석 (시장 거래분, 2026-01~08-04)",
          f"  저장된 예측과 다시 학습한 예측의 최대 차이 {gap:.2e}%p (같은 모델인지 확인)",
          "  순열 중요도 (섞었을 때 평균 오차 증가, %p)"]  # fmt: skip
    for _, r in imp.iterrows():
        L.append(f"    {r['name']:<16} {r['mae_increase']:5.2f} ± {r['sd']:.2f}")
    L.append("  반응 곡선 (3~5월, 일사량 5%→95% 지점)")
    for label, c in curves.groupby("group", sort=False):
        L.append(f"    {label}: {c['pred'].iloc[0]:.1f}% → {c['pred'].iloc[-1]:.1f}%")
    text = "\n".join(L) + "\n"
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
