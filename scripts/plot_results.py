"""발표에 쓰는 그림 3장을 results/figures/에 만든다.

1. model_comparison.png : 최근 1년 시험에서 모델별 F1과 평균 정밀도
2. monthly_detection.png : 달마다 MLP가 맞힌 날, 놓친 날, 헛경보
3. learning_curve.png : 에폭에 따른 학습 손실과 채점 손실 (과적합 확인)

실행: uv run python scripts/plot_results.py
"""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import train_solar as solar
from matplotlib import font_manager
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

OUT = solar.ROOT / "results" / "figures"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b5b5b5"
# Windows, macOS, Linux의 한글 글꼴. 하나도 없으면 그림의 한글이 깨진다.
KOREAN_FONTS = ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR")
INK, MUTED = "#191919", "#666666"
NAMES = {
    "day_off_rule": "쉬는 날 규칙",
    "radiation": "일사량 예보만",
    "logistic": "로지스틱 회귀",
    "mlp": "MLP (대표)",
}


def style() -> None:
    installed = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams.update(
        {
            "font.family": [name for name in KOREAN_FONTS if name in installed] or ["sans-serif"],
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": MUTED,
            "axes.titleweight": "bold",
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(solar.OUT / name, encoding="utf-8-sig")


def plot_comparison() -> None:
    table = read("forward_metrics.csv").set_index("model").loc[list(NAMES)[::-1]]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
    for axis, column, title in zip(
        axes, ("f1", "average_precision"), ("F1", "평균 정밀도"), strict=True
    ):
        values = table[column]
        colors = [BLUE if name == "mlp" else GRAY for name in table.index]
        axis.barh([NAMES[name] for name in table.index], values.fillna(0), 0.55, color=colors)
        for row, value in enumerate(values):
            text = "해당 없음" if np.isnan(value) else f"{value:.2f}"
            axis.text((0 if np.isnan(value) else value) + 0.015, row, text, va="center")
        axis.set(title=title, xlim=(0, 1))
        axis.tick_params(length=0)
    axes[1].axvline(table["positives"].iloc[0] / table["days"].iloc[0], color=MUTED, ls=":", lw=1)
    axes[1].set_xlabel("점선: 무작위로 골랐을 때")
    figure.suptitle("최근 1년(2025-12 ~ 2026-11) 365일 예측 성적", y=1.05)
    figure.savefig(OUT / "model_comparison.png")
    plt.close(figure)


def plot_monthly() -> None:
    table = pd.read_csv(
        solar.OUT / "forward_predictions.csv", encoding="utf-8-sig", parse_dates=["date"]
    )
    actual, called = table["solar_label"] == 1, table["predict_mlp"] == 1
    kinds = pd.DataFrame(
        {"맞힘": actual & called, "놓침": actual & ~called, "헛경보": ~actual & called}
    )
    monthly = kinds.groupby(table["date"].dt.to_period("M")).sum()
    figure, axis = plt.subplots(figsize=(9, 3.6))
    bottom = np.zeros(len(monthly))
    labels = [f"{month.year % 100}년\n{month.month}월" for month in monthly.index]
    for kind, color in zip(kinds, (BLUE, ORANGE, AQUA), strict=True):
        bars = axis.bar(
            labels, monthly[kind], 0.6, bottom, color=color, label=kind, edgecolor="white", lw=1.5
        )
        axis.bar_label(
            bars,
            [value or "" for value in monthly[kind]],
            label_type="center",
            color=INK,
            fontsize=9,
        )
        bottom += monthly[kind].to_numpy()
    axis.set(title="달마다 본 MLP의 예측 (2026년 7월부터는 추정 정답)", ylabel="일수")
    axis.tick_params(length=0)
    axis.legend(frameon=False, ncols=3, loc="upper right")
    figure.savefig(OUT / "monthly_detection.png")
    plt.close(figure)


def learning_curve(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """최종 설정으로 10묶음 교차검증을 하며 에폭마다 배운 날과 배우지 않은 날의 손실을 잰다."""
    settings = read("cv_settings.csv")
    best = settings[settings["model"] == "mlp"].iloc[0]
    y, fold = frame["solar_label"].to_numpy(float), solar.fold_numbers(len(frame))
    values = frame[solar.FEATURES].to_numpy(float)
    rows = []
    for number in range(solar.FOLDS):
        seen = fold != number
        scaler = StandardScaler().fit(values[seen])
        x = scaler.transform(values)
        everything = torch.tensor(x).float()
        for epoch, weights in solar.train_mlp(
            x[seen], y[seen], json.loads(best["config"]), max(solar.EPOCHS)
        ):
            with torch.no_grad():
                score = torch.sigmoid(solar.forward(weights, everything)).mean(dim=0)
            score = score.numpy().astype(float)
            rows.append(
                {
                    "epoch": epoch,
                    "train": log_loss(y[seen], score[seen], labels=[0, 1]),
                    "held_out": log_loss(y[~seen], score[~seen], labels=[0, 1]),
                }
            )
    return pd.DataFrame(rows).groupby("epoch").mean(), int(best["epochs"])


def plot_learning_curve() -> None:
    curve, chosen = learning_curve(solar.load_table())
    curve.round(4).to_csv(OUT / "learning_curve.csv", encoding="utf-8-sig", lineterminator="\n")
    figure, axis = plt.subplots(figsize=(7, 3.6))
    for column, name, color in (("train", "배운 날", BLUE), ("held_out", "배우지 않은 날", ORANGE)):
        axis.plot(curve.index, curve[column], color=color, lw=2)
        axis.annotate(
            name,
            (curve.index[-1], curve[column].iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
        )
    axis.axvline(chosen, color=MUTED, ls=":", lw=1)
    axis.annotate(
        f"고른 에폭 {chosen}",
        (chosen, 0.97),
        xycoords=("data", "axes fraction"),
        xytext=(5, 0),
        textcoords="offset points",
        va="top",
        color=MUTED,
    )
    axis.set(
        title="학습 곡선 (10묶음 평균)",
        xlabel="에폭",
        ylabel="로그 손실",
        ylim=(0, None),
        xlim=(0, 200),
    )
    figure.savefig(OUT / "learning_curve.png")
    plt.close(figure)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    plot_comparison()
    plot_monthly()
    plot_learning_curve()
    print(f"{OUT.relative_to(solar.ROOT)}: 그림 3장")


if __name__ == "__main__":
    main()
