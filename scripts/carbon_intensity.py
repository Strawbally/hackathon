"""발전원별 시간별 발전량으로 시간별 탄소집약도를 계산하고, 주제 판단 기준 세 가지를 확인한다.

입력: data/raw/kpx_generation.csv  (scripts/fetch_kpx_generation.py 결과)
출력: results/ 폴더에 요약 텍스트, 일별 표, 그래프 2장

기준
  1. 하루 최고 ÷ 최저 탄소집약도             -> 1.3배 이상이면 계속, 1.1배 미만이면 주제 변경
  2. 저녁 피크 평균 ÷ 옮길 수 있는 시간대 평균 -> 1.2배 이상
  3. 가장 깨끗한 시각이 날마다 얼마나 바뀌는가 -> 여러 시간대에 퍼져 있어야 예측이 필요함

가정
  - tradeNo 01 = 00:00~01:00 (거래시간 1 = 0시대). 그래프의 시각은 그 구간의 시작 시각.
  - 배출계수: IPCC AR5 전과정 중앙값 (gCO2/kWh). '신재생·기타'는 태양광·풍력·바이오 등이 섞여 있어
    기본 50으로 두고 20 / 150 으로 민감도를 함께 본다. 양수는 저장 설비라 0 으로 둔다.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "raw" / "kpx_generation.csv"
OUT = ROOT / "results"

BASE_FACTORS = {
    "원자력": 12,
    "LNG": 490,
    "유연탄": 820,
    "무연탄": 820,
    "유전": 650,
    "수력": 24,
    "양수": 0,
    "신재생·기타": 50,
}
RENEWABLE_SENSITIVITY = [20, 50, 150]

EVENING = [18, 19, 20, 21]  # 18~22시: 퇴근 후 충전 피크
OVERNIGHT = [23, 0, 1, 2, 3, 4, 5, 6]  # 23~07시: 집에서 밤새 충전
DAYTIME = [10, 11, 12, 13, 14]  # 10~15시: 직장 충전

# 그래프 색 (검증된 기본 팔레트 slot 1, 2)
COLORS = {4: "#257de0", 12: "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def hourly_intensity(df: pd.DataFrame, factors: dict) -> pd.DataFrame:
    d = df.copy()
    d["co2"] = d["amgo"] * d["fuelTpCd"].map(factors)
    g = d.groupby(["date", "hour"]).agg(gen=("amgo", "sum"), co2=("co2", "sum")).reset_index()
    g["ci"] = g["co2"] / g["gen"]  # gCO2/kWh
    g["month"] = g["date"].dt.month
    return g


def daily_metrics(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for day, g in h.groupby("date"):
        s = g.set_index("hour")["ci"]
        rows.append(
            {
                "date": day.date(),
                "month": day.month,
                "max_ci": s.max(),
                "min_ci": s.min(),
                "max_min_ratio": s.max() / s.min(),
                "cleanest_hour": int(s.idxmin()),
                "dirtiest_hour": int(s.idxmax()),
                "evening_vs_overnight": s[EVENING].mean() / s[OVERNIGHT].mean(),
                "evening_vs_daytime": s[EVENING].mean() / s[DAYTIME].mean(),
            }
        )
    return pd.DataFrame(rows)


def verdict(value: float, go: float, stop: float | None = None) -> str:
    if value >= go:
        return "계속"
    if stop is not None and value < stop:
        return "주제 변경 검토"
    return "보수적으로 발표"


def style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_cleanest_hour(daily: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, m in zip(axes, (4, 12), strict=True):
        sub = daily[daily["month"] == m]
        counts = sub["cleanest_hour"].value_counts().reindex(range(24), fill_value=0)
        ax.bar(
            counts.index, counts.values, width=0.8, color=COLORS[m], edgecolor="white", linewidth=1
        )
        for hr, c in counts.items():
            if c:
                ax.text(hr, c + 0.3, str(c), ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_title(f"2025년 {m}월 ({len(sub)}일)", loc="left", fontsize=11, color=INK)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xticklabels([f"{h}시" for h in range(0, 24, 3)])
        ax.set_xlim(-0.7, 23.7)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        style(ax)
    axes[0].set_ylabel("일수", color=INK2)
    fig.suptitle("하루 중 탄소집약도가 가장 낮은 시각", x=0.06, ha="left", fontsize=13, color=INK)
    fig.text(
        0.06,
        0.005,
        "출처: 한국전력거래소 발전원별 발전량(전력시장 참여 발전기), IPCC 전과정 배출계수로 계산",
        fontsize=8,
        color=INK2,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_daily_profile(h: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for x0, x1, label in ((17.5, 21.5, "저녁 피크"), (9.5, 14.5, "낮")):
        ax.axvspan(x0, x1, color="#f2f2f2", zorder=0)
        ax.text(
            (x0 + x1) / 2,
            0.98,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8,
            color=INK2,
        )
    for m in (4, 12):
        prof = h[h["month"] == m].groupby("hour")["ci"].mean()
        ax.plot(prof.index, prof.values, color=COLORS[m], linewidth=2)
        ax.text(23.3, prof.iloc[-1], f"{m}월", color=INK, fontsize=10, va="center")
    ax.set_xticks(range(0, 24, 3))
    ax.set_xticklabels([f"{x}시" for x in range(0, 24, 3)])
    ax.set_xlim(0, 24.5)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.08)  # 위쪽 구간 이름이 선과 겹치지 않게
    ax.set_ylabel("평균 탄소집약도 (gCO₂/kWh)", color=INK2)
    style(ax)
    ax.set_title("시각별 평균 탄소집약도", loc="left", fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(CSV_PATH, dtype={"tradeYmd": str, "tradeNo": str})
    df["date"] = pd.to_datetime(df["tradeYmd"], format="%Y%m%d")
    df["hour"] = df["tradeNo"].astype(int) - 1
    df["amgo"] = df["amgo"].astype(float)

    unknown = set(df["fuelTpCd"]) - set(BASE_FACTORS)
    if unknown:
        raise SystemExit(f"배출계수가 없는 발전원: {unknown}")

    lines = []
    base_hourly = base_daily = None
    for rf in RENEWABLE_SENSITIVITY:
        factors = {**BASE_FACTORS, "신재생·기타": rf}
        h = hourly_intensity(df, factors)
        d = daily_metrics(h)
        if rf == BASE_FACTORS["신재생·기타"]:
            base_hourly, base_daily = h, d
        lines.append(f"\n=== 신재생·기타 배출계수 {rf} gCO2/kWh ===")
        for m, g in [("전체", d)] + [(f"{mm}월", g) for mm, g in d.groupby("month")]:
            ratio = g["max_min_ratio"]
            eve_night = g["evening_vs_overnight"].median()
            eve_day = g["evening_vs_daytime"].median()
            lines.append(
                f"[{m}] 최고/최저 중앙값 {ratio.median():.2f}배 "
                f"(1.3배 이상인 날 {(ratio >= 1.3).mean():.0%}, "
                f"1.1배 미만 {(ratio < 1.1).mean():.0%}) | "
                f"저녁/심야 {eve_night:.2f}배 | 저녁/낮 {eve_day:.2f}배"
            )

    d = base_daily
    r1 = d["max_min_ratio"].median()
    r2 = max(d["evening_vs_overnight"].median(), d["evening_vs_daytime"].median())
    hours = d["cleanest_hour"].value_counts()
    top_share = hours.iloc[0] / len(d)
    by_month = {
        m: g["cleanest_hour"].value_counts().head(3).to_dict() for m, g in d.groupby("month")
    }

    summary = [
        "탄소집약도 판단 기준 결과 (기본 가정: 신재생·기타 50 gCO2/kWh)",
        f"기간: {d['date'].min()} ~ {d['date'].max()} 중 {len(d)}일 (2025년 4월, 12월)",
        "",
        f"1. 하루 최고 ÷ 최저 (중앙값): {r1:.2f}배 -> {verdict(r1, 1.3, 1.1)}",
        f"   1.3배 이상인 날: {(d['max_min_ratio'] >= 1.3).mean():.0%}",
        f"2. 저녁 피크 ÷ 옮길 시간대 (중앙값, 심야/낮 중 큰 쪽): {r2:.2f}배 -> {verdict(r2, 1.2)}",
        f"   저녁/심야 {d['evening_vs_overnight'].median():.2f}배, "
        f"저녁/낮 {d['evening_vs_daytime'].median():.2f}배",
        f"3. 가장 깨끗한 시각: 가장 많은 시각 {hours.index[0]}시가 전체의 {top_share:.0%}, "
        f"서로 다른 시각 {hours.size}개",
        "   월별 상위 시각(시각: 일수): " + "; ".join(f"{m}월 {v}" for m, v in by_month.items()),
        "",
        "민감도 (신재생·기타 배출계수별)",
        *lines,
    ]
    text = "\n".join(summary)
    (OUT / "carbon_intensity_summary.txt").write_text(text, encoding="utf-8")
    d.round(3).to_csv(OUT / "daily_metrics.csv", index=False, encoding="utf-8-sig")
    plot_cleanest_hour(d, OUT / "cleanest_hour_histogram.png")
    plot_daily_profile(base_hourly, OUT / "hourly_profile.png")
    print(text)


if __name__ == "__main__":
    main()
