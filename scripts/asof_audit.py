"""#33 엄격 예보 시장 거래분 2026 시험. 기존 실험 파일은 보존한다."""

import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import common_inputs as ci
import compare_final as cf
import mlp_cnn_ensemble as ens
import mlp_discount_model as mm
import numpy as np
import p2_experiments as p2
import p3_experiments as p3
import pandas as pd
import strict_input_check as sic
import unified_eval as ue
from sklearn.exceptions import ConvergenceWarning

OUT = ens.OUT / "asof"


def ranks(y: pd.Series, start: str, end: str) -> pd.Series:
    """구간을 먼저 자르고 월 순위를 계산한다. end 제외."""
    return p2.month_rank(y[(y.index >= start) & (y.index < end)].dropna()).reindex(y.index)


def predict(model: p3.Model, y: pd.Series) -> pd.Series:
    t = model.x.index
    y = y.reindex(t)
    train = ranks(y, "2020", ue.SPLIT["train_end"])
    val = ranks(y, ue.SPLIT["val"][0], ue.SPLIT["refit_end"])
    grid = model.estimates(
        train.to_numpy(), train.notna().to_numpy(), val.notna().to_numpy(), ue.EPOCHS
    )
    best = min(grid, key=lambda e: np.abs(grid[e] - val.dropna().to_numpy()).mean())
    parts = []
    for end, start, stop in [
        (ue.SPLIT["refit_end"], "2026-01-01", "2026-08-05"),
        ("2026-08-01", "2026-08-05", "2026-10-28"),
    ]:
        labels = ranks(y, "2020", end)
        future = (t >= start) & (t < stop)
        pred = model.estimates(labels.to_numpy(), labels.notna().to_numpy(), future, (best,))[best]
        parts.append(pd.Series(pred, index=t[future]))
    return pd.concat(parts)


def evaluate(group: int, y: pd.Series) -> pd.DataFrame:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    ev = ue.load_ev_pilot()
    cal, cut = ci.calendar(), ci.curtailment_days()
    mm.SEEDS = p3.SEEDS = ens.SEED_GROUPS[group]
    with tempfile.TemporaryDirectory() as tmp:
        ci.WEATHER = mm.WEATHER_ZIP = sic.as_d1(
            sic.WEATHER / "previous_runs_strict_hourly.zip", Path(tmp) / "ec.zip"
        )
        p2.GFS = sic.as_d1(
            sic.WEATHER / "previous_runs_strict_gfs_hourly.zip", Path(tmp) / "gfs.zip"
        )
        feats = mm.weather_features().join(mm.calendar_features(), how="inner")
        idx = ci.features().index
        cur = pd.Series(idx.isin(cut).astype(float), index=idx)
        c = predict(p3.build(ev, "cnn_multi_rank", cur), y)
        m = cf.mlp_test(feats, y, "market", "B")["mlp"]
    c = c.reindex(m.index)
    rows = []
    for season, (start, end, n) in ue.SEASONS.items():
        score = ens.combine(m, c, start, 0.5)
        days = pd.date_range(start, end, name="date")
        d = pd.DataFrame(
            {"actual": y, "mlp": m, "cnn": c, "ensemble": score, "fixed": cal.is_discount_2026},
            index=days,
        )
        if d.isna().any().any() or d.fixed.sum() != n:
            raise ValueError(season)
        for name, s in [("mlp", m), ("cnn", c), ("ensemble", score)]:
            hist = s[s.index < start].tail(42).to_numpy()
            if len(hist) != 42 or not np.isfinite(hist).all():
                raise ValueError("history")
            d[name + "_take"] = ev.allocate(hist, d[name].to_numpy(), n)["take"].to_numpy()
            if d[name + "_take"].sum() != n:
                raise ValueError("quota")
            if name == "ensemble":
                d["prior_ensemble"] = pd.Series(hist, index=days[:42]).reindex(days)
        rows.append(d.assign(group=group, season=season))
    print("done", group, flush=True)
    return pd.concat(rows).reset_index()


def main() -> None:
    y = ci.targets()["market"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        data = pd.concat(
            pool.map(evaluate, range(len(ens.SEED_GROUPS)), [y] * len(ens.SEED_GROUPS))
        )
    OUT.mkdir(parents=True, exist_ok=True)
    save(data)


def save(data: pd.DataFrame) -> None:
    history = (
        data[["season", "group", "prior_ensemble"]]
        .dropna()
        .rename(columns={"prior_ensemble": "score"})
    )
    history["lag_days"] = 42 - history.groupby(["season", "group"]).cumcount()
    history.to_csv(OUT / "history.csv", index=False)
    data.drop(columns=[c for c in data if c.startswith("prior_")]).to_csv(
        OUT / "daily.csv", index=False
    )


if __name__ == "__main__":
    main()
