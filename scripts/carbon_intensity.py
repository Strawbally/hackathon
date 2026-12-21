"""2025년 1년치 연료원별 시간별 전력거래량으로 시간별 탄소집약도를 계산하고,
주제 판단 기준 세 가지를 확인한다.

입력: data/한국전력거래소_연료원별 시간대별 설비용량 및 전력거래량_20251231.zip
      (CSV 열: trade_date, trade_hour, fuel_code, installed_capacity, trade_volume[MWh])
출력: results/ 폴더에 요약 텍스트, 일별 표, 그래프 3장

기준
  1. 하루 최고 ÷ 최저 탄소집약도             -> 1.3배 이상이면 계속, 1.1배 미만이면 주제 변경
  2. 저녁 피크 평균 ÷ 옮길 수 있는 시간대 평균 -> 1.2배 이상
  3. 가장 깨끗한 시각이 날마다 얼마나 바뀌는가 -> 여러 시간대에 퍼져 있어야 예측이 필요함

가정
  - trade_hour 01 = 00:00~01:00. 그래프의 시각은 그 구간의 시작 시각.
  - 배출계수: IPCC AR5 전과정 중앙값 (gCO2/kWh). IPCC 값이 없는 연료(부생가스, 폐기물,
    연료전지 등)는 성격이 비슷한 연료 값을 빌려 쓰고, 이 '불확실 그룹'은 0.5배 / 1.5배로
    민감도를 함께 본다. 양수·ESS는 저장 설비라 0 으로 둔다.
"""

import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
DATA_GLOB = "*연료원별 시간대별 설비용량 및 전력거래량_20251231.zip"

# 연료원 코드 -> (이름, 배출계수 gCO2/kWh, 불확실 그룹 여부)
# 코드표: zip 안 'AI 친화데이터 활용 안내서' PDF
FUELS: dict[int, tuple[str, float, bool]] = {
    1: ("원자력", 12, False),
    2: ("유연탄", 820, False),
    3: ("무연탄", 820, False),
    4: ("등유", 650, False),
    5: ("바이오가스", 230, True),
    6: ("부생가스", 820, True),  # 제철 부생가스: 석탄 기원이라 석탄 값
    7: ("소수력", 24, False),
    8: ("수력", 24, False),
    9: ("양수", 0, False),
    10: ("매립가스", 230, True),
    11: ("메탄가스", 230, True),
    12: ("중유", 650, False),
    13: ("태양광", 45, False),
    14: ("폐가스", 650, True),
    15: ("폐기물", 600, True),
    16: ("풍력", 11, False),
    17: ("LNG", 490, False),
    18: ("LPG", 650, False),
    19: ("LSWR", 650, False),
    20: ("연료전지", 490, True),  # 대부분 도시가스 개질 방식
    21: ("경유", 650, False),
    22: ("해양에너지", 17, False),
    23: ("가스압", 24, True),
    24: ("바이오매스", 230, True),
    25: ("IGCC", 820, False),
    26: ("ESS(중앙)", 0, False),
    27: ("ESS(비중앙)", 0, False),
    28: ("ESS(태양광)", 0, False),
    29: ("ESS(풍력)", 0, False),
    30: ("주파수조정용 ESS", 0, False),
    31: ("바이오중유", 230, True),
    32: ("바이오SRF", 230, True),
    53: ("급전가능 재생에너지", 50, True),
    99: ("기타", 490, True),
}
SCENARIOS = {"낮게(0.5배)": 0.5, "기본": 1.0, "높게(1.5배)": 1.5}

EVENING = [18, 19, 20, 21]  # 18~22시: 퇴근 후 충전 피크
OVERNIGHT = [23, 0, 1, 2, 3, 4, 5, 6]  # 23~07시: 집에서 밤새 충전
DAYTIME = [10, 11, 12, 13, 14]  # 10~15시: 직장 충전
SEASONS = {
    "봄": [3, 4, 5],
    "여름": [6, 7, 8],
    "가을": [9, 10, 11],
    "겨울": [12, 1, 2],
}

# 그래프 색: 검증된 기본 팔레트 slot 1~4 (계절 순서 고정)
SEASON_COLORS = {"봄": "#257de0", "여름": "#f47230", "가을": "#00b894", "겨울": "#f2a600"}
BAR = "#257de0"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def load() -> pd.DataFrame:
    zp = next((ROOT / "data").glob(DATA_GLOB))
    with zipfile.ZipFile(zp) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        df = pd.read_csv(z.open(name), dtype={"trade_hour": str})
    unknown = set(df["fuel_code"]) - set(FUELS)
    if unknown:
        raise SystemExit(f"코드표에 없는 연료원 코드: {sorted(unknown)}")
    df["date"] = pd.to_datetime(df["trade_date"])
    df["hour"] = df["trade_hour"].astype(int) - 1
    return df


def hourly_intensity(df: pd.DataFrame, scale: float) -> pd.DataFrame:
    factor = {c: f * (scale if unsure else 1.0) for c, (_, f, unsure) in FUELS.items()}
    d = df.assign(co2=df["trade_volume"] * df["fuel_code"].map(factor))
    g = (
        d.groupby(["date", "hour"])
        .agg(gen=("trade_volume", "sum"), co2=("co2", "sum"))
        .reset_index()
    )
    g["ci"] = g["co2"] / g["gen"]  # gCO2/kWh
    g["month"] = g["date"].dt.month
    g["season"] = g["month"].map({m: s for s, ms in SEASONS.items() for m in ms})
    return g


def daily_metrics(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for day, g in h.groupby("date"):
        s = g.set_index("hour")["ci"]
        rows.append(
            {
                "date": day.date(),
                "month": day.month,
                "season": g["season"].iloc[0],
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


def describe(g: pd.DataFrame, label: str) -> str:
    ratio = g["max_min_ratio"]
    top = g["cleanest_hour"].value_counts()
    return (
        f"[{label}] 최고/최저 {ratio.median():.2f}배 "
        f"(1.3배↑ {(ratio >= 1.3).mean():.0%}, 1.1배↓ {(ratio < 1.1).mean():.0%}) | "
        f"저녁/낮 {g['evening_vs_daytime'].median():.2f}배 | "
        f"저녁/심야 {g['evening_vs_overnight'].median():.2f}배 | "
        f"최빈 시각 {top.index[0]}시 {top.iloc[0] / len(g):.0%}"
    )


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


def hour_axis(ax: plt.Axes) -> None:
    ax.set_xticks(range(0, 24, 3))
    ax.set_xticklabels([f"{h}시" for h in range(0, 24, 3)])


SOURCE = "출처: 한국전력거래소 연료원별 시간대별 전력거래량(2025), IPCC 전과정 배출계수로 계산"


def plot_cleanest_hour(daily: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    for ax, season in zip(axes, SEASONS, strict=True):
        sub = daily[daily["season"] == season]
        counts = sub["cleanest_hour"].value_counts().reindex(range(24), fill_value=0)
        ax.bar(counts.index, counts.values, width=0.8, color=BAR, edgecolor="white", lw=1)
        for hr, c in counts.items():
            if c >= 3:
                ax.text(hr, c + 0.8, str(c), ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_title(f"{season} ({len(sub)}일)", loc="left", fontsize=11, color=INK)
        hour_axis(ax)
        ax.set_xlim(-0.7, 23.7)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        style(ax)
    axes[0].set_ylabel("일수", color=INK2)
    fig.suptitle(
        "하루 중 탄소집약도가 가장 낮은 시각 (2025년, 계절별)",
        x=0.04,
        ha="left",
        fontsize=13,
        color=INK,
    )
    fig.text(0.04, 0.005, SOURCE, fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_daily_profile(h: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.4))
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
    ends = []
    for season, color in SEASON_COLORS.items():
        prof = h[h["season"] == season].groupby("hour")["ci"].mean()
        ax.plot(prof.index, prof.values, color=color, linewidth=2)
        ends.append([season, prof.iloc[-1]])
    # 끝 라벨이 겹치지 않게 최소 간격 유지
    ends.sort(key=lambda e: e[1])
    gap = (max(e[1] for e in ends) - min(e[1] for e in ends) + 1) * 0.06 + 4
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + gap)
    for season, y in ends:
        ax.text(23.3, y, season, color=INK, fontsize=10, va="center")
    hour_axis(ax)
    ax.set_xlim(0, 24.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.08)  # 위쪽 구간 이름이 선과 겹치지 않게
    ax.set_ylabel("평균 탄소집약도 (gCO₂/kWh)", color=INK2)
    style(ax)
    ax.set_title("시각별 평균 탄소집약도 (2025년, 계절별)", loc="left", fontsize=13, color=INK)
    fig.text(0.01, 0.005, SOURCE, fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_monthly_share(daily: pd.DataFrame, path: Path) -> None:
    share = daily.groupby("month")["max_min_ratio"].apply(lambda r: (r >= 1.3).mean() * 100)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(share.index, share.values, width=0.7, color=BAR, edgecolor="white", lw=1)
    for m, v in share.items():
        ax.text(m, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels([f"{m}월" for m in range(1, 13)])
    ax.set_ylim(0, max(share.max() * 1.25, 10))
    ax.set_ylabel("1.3배 이상인 날의 비율 (%)", color=INK2)
    style(ax)
    ax.set_title(
        "하루 최고 ÷ 최저 탄소집약도가 1.3배 이상인 날 (월별)",
        loc="left",
        fontsize=13,
        color=INK,
    )
    fig.text(0.01, 0.005, SOURCE, fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = load()

    sens = []
    base_hourly = base_daily = None
    for label, scale in SCENARIOS.items():
        h = hourly_intensity(df, scale)
        d = daily_metrics(h)
        if scale == 1.0:
            base_hourly, base_daily = h, d
        sens.append(describe(d, f"불확실 그룹 {label}"))

    d = base_daily
    r1 = d["max_min_ratio"].median()
    r2 = max(d["evening_vs_overnight"].median(), d["evening_vs_daytime"].median())
    hours = d["cleanest_hour"].value_counts()
    top_share = hours.iloc[0] / len(d)
    by_season = [describe(d[d["season"] == s], s) for s in SEASONS]
    by_month = [describe(d[d["month"] == m], f"{m:>2}월") for m in range(1, 13)]
    mix = df.groupby("fuel_code")["trade_volume"].sum().sort_values(ascending=False)
    mix_text = ", ".join(f"{FUELS[c][0]} {v / mix.sum():.1%}" for c, v in mix.head(8).items())

    summary = [
        "탄소집약도 판단 기준 결과 (2025년 1년치, 기본 배출계수)",
        f"기간: {d['date'].min()} ~ {d['date'].max()}, {len(d)}일",
        f"발전 비중 상위: {mix_text}",
        "",
        f"1. 하루 최고 ÷ 최저 (중앙값): {r1:.2f}배 -> {verdict(r1, 1.3, 1.1)}",
        f"   1.3배 이상인 날 {(d['max_min_ratio'] >= 1.3).mean():.0%}, "
        f"1.1배 미만인 날 {(d['max_min_ratio'] < 1.1).mean():.0%}",
        f"2. 저녁 피크 ÷ 옮길 시간대 (중앙값, 심야/낮 중 큰 쪽): {r2:.2f}배 -> {verdict(r2, 1.2)}",
        f"   저녁/낮 {d['evening_vs_daytime'].median():.2f}배, "
        f"저녁/심야 {d['evening_vs_overnight'].median():.2f}배",
        f"3. 가장 깨끗한 시각: 최빈 {hours.index[0]}시가 {top_share:.0%}, "
        f"10~14시 안에 든 날 {d['cleanest_hour'].between(10, 14).mean():.0%}, "
        f"서로 다른 시각 {hours.size}개",
        "",
        "계절별",
        *by_season,
        "",
        "월별",
        *by_month,
        "",
        "민감도 (IPCC 값이 없는 연료의 배출계수를 0.5배 / 1.5배로)",
        *sens,
    ]
    text = "\n".join(summary)
    (OUT / "carbon_intensity_summary.txt").write_text(text + "\n", encoding="utf-8")
    d.round(3).to_csv(OUT / "daily_metrics.csv", index=False, encoding="utf-8-sig")
    plot_cleanest_hour(d, OUT / "cleanest_hour_histogram.png")
    plot_daily_profile(base_hourly, OUT / "hourly_profile.png")
    plot_monthly_share(d, OUT / "monthly_share_over_1_3.png")
    print(text)


if __name__ == "__main__":
    main()
