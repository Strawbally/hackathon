"""전날 예보(`_d1`) 대신 48시간 전 예보(`_d2`)를 넣으면 결과가 얼마나 바뀌는지 본다 (#19).

`_d1`의 13~14시 값에는 전날 15시(06Z) 실행이 섞여 있고, 그 실행은 전날 23시 30분쯤 공개된다
(data/weather/README.md 1절). `_d2`는 전전날까지의 실행만 써서 전날 18시에 확실히 있다.
- 1순위 MLP(unified_eval), CNN + 출력제어(p3), 본선 MLP(#24, 설정 고정)를
  두 시즌 검증(2025 봄·가을)과 2026 시험에서 d1 / d2 입력으로 비교한다.
- 코드는 고치지 않고, 읽는 날씨 파일 경로만 바꾼다 (d2 파일은 열 이름을 d1로 바꿔 임시 저장).

출력: results/unified/strict/ (strict_eval.csv, summary.txt)
실행: uv run python scripts/strict_input_check.py (약 3분)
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
import unified_eval as ue  # noqa: E402

WEATHER = ci.DATA / "weather"
OUT = ci.ROOT / "results" / "unified" / "strict"


def as_d1(src: Path, dst: Path) -> Path:
    """`*_d2` 열을 `*_d1` 이름으로 바꿔 저장한다 (기존 코드가 d1 열을 읽으므로)."""
    df = pd.read_csv(src)
    df.columns = [c.replace("_d2", "_d1") for c in df.columns]
    df.to_csv(
        dst,
        index=False,
        encoding="utf-8-sig",
        compression={"method": "zip", "archive_name": "w.csv"},
    )
    return dst


def evaluate(label: str, ev) -> list[tuple]:  # noqa: ANN001
    y_all, cal, cut_days = ci.targets(), ci.calendar(), ci.curtailment_days()
    base = ci.features()
    assert base.notna().all().all()
    cur = pd.Series(base.index.isin(cut_days).astype(float), index=base.index)
    cnn = p3.build(ev, "cnn_multi_rank", cur)
    feats = mm.weather_features().join(mm.calendar_features(), how="inner")
    rows = []
    for case, seasons in (("market", ("spring", "autumn")), ("all", ("spring",))):
        y = y_all[case]
        hidden, act, alpha, epoch = cf.CHOSEN[case]
        cfg = {"hidden": hidden, "activation": act, "alpha": alpha}
        for fold in p3.FOLDS:
            v = cf.cnn_fold(cnn, y, fold)
            rows.append((label, "fold", case, fold, "CNN", cf.gap_closed(v, fold, cal, ev)))
            tr_end, (va, vb), _ = p3.FOLDS[fold]
            d = cf.mlp_frame(feats, y)
            i = d.index
            val = (i >= va) & (i <= vb)
            pred = mm.fit_predict(
                d,
                "actual_pct",
                pd.Series(i < tr_end, index=i),
                pd.Series(val, index=i),
                cfg,
                (epoch,),
            )[cf.CHOSEN[case]]
            v = pd.DataFrame({"actual": d.loc[val, "actual_pct"], "score": pred}, index=i[val])
            rows.append((label, "fold", case, fold, "본선 MLP", cf.gap_closed(v, fold, cal, ev)))
        preds = {
            "1순위 MLP": ue.predict(base, y, ev)[0],
            "CNN": cf.cnn_test(cnn, y, "A"),
            "본선 MLP": cf.mlp_test(feats, y, case, "B"),
        }
        for name, p in preds.items():
            for s in seasons:
                g = ue.season_board(p, s, ev, cal, cut_days)[0].set_index("policy")
                rows.append((label, "test", case, s, name, g.loc["mlp", "mean_cut_pct"]))
        print(label, case, "끝", flush=True)
    return rows


def main() -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    ev = ue.load_ev_pilot()
    rows = evaluate("d1 (현재)", ev)
    with tempfile.TemporaryDirectory() as tmp:
        ec = as_d1(WEATHER / "previous_runs_strict_hourly.zip", Path(tmp) / "ec.zip")
        gfs = as_d1(WEATHER / "previous_runs_strict_gfs_hourly.zip", Path(tmp) / "gfs.zip")
        ci.WEATHER, p2.GFS, mm.WEATHER_ZIP = ec, gfs, ec
        rows += evaluate("d2 (엄격)", ev)
    df = pd.DataFrame(rows, columns=["input", "kind", "case", "period", "model", "value"])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "strict_eval.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    table = df.pivot_table(
        index=["kind", "case", "period", "model"], columns="input", values="value"
    )
    table["차이"] = table["d2 (엄격)"] - table["d1 (현재)"]
    folds = df[df["kind"] == "fold"].groupby(["model", "input"])["value"].mean().unstack()
    text = (
        "d1(전날 예보) 대신 d2(48시간 전 예보)를 넣었을 때\n"
        "fold = 두 시즌 검증 격차 회수, test = 2026 고른 날 평균 감축률(%)\n\n"
        f"{table.round(3).to_string()}\n\n"
        f"두 시즌 검증 평균 격차 회수\n{folds.round(3).to_string()}\n"
    )
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
