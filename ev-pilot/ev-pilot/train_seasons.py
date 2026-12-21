"""Train on 2024–25, then replay two fixed-quota Korean EV discount windows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from prepare_seasons import BASE, LAGS, prepare
from run import EPOCHS, SEEDS, allocate, estimates, fit

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "seasons"
WINDOWS = {"spring": ("2026-04-18", "2026-05-31", 17), "autumn": ("2026-09-05", "2026-10-27", 20)}
RANKERS = ["radiation", "ridge", "no_market", "mlp"]
POLICIES = ["fixed", *RANKERS, "monthly_mlp", "oracle"]


def save(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(OUT / name, index=False, encoding="utf-8-sig", float_format="%.10g")


def masks(d: pd.DataFrame, target: str) -> tuple[np.ndarray, ...]:
    t = d.index
    # All configurations use the same seven-day warm-up and one-day boundary gap.
    ok = (t >= "2024-12-08") & d[target].notna().to_numpy()
    return (
        ok & (t < "2025-08-31"),
        ok & (t >= "2025-09-01") & (t < "2025-12-31"),
        ok & (t < "2025-12-31"),
        (t >= "2026-01-01") & (t <= "2026-10-27"),
    )


def forecast(
    d: pd.DataFrame, target: str, features: list[str], model: str, log: list[dict]
) -> pd.DataFrame:
    train, val, refit, test = masks(d, target)
    x = d[features].to_numpy(dtype=float)
    y = d[target].to_numpy(dtype=float)
    grid, _ = estimates(x, y, train, val, EPOCHS)
    losses = {k: float(np.mean(abs(v - y[val]))) for k, v in grid.items()}
    best = min(losses, key=losses.get)
    for epoch, mae in losses.items():
        log.append(
            dict(
                model=model,
                epoch=epoch,
                mae_pp=mae,
                selected=int(epoch == best),
                train_n=train.sum(),
                validation_n=val.sum(),
                refit_n=refit.sum(),
            )
        )
    xm = x[refit].mean(0)
    xs = np.maximum(x[refit].std(0), 1e-8)
    ym, ys = y[refit].mean(), y[refit].std()
    a, b, future = (x[refit] - xm) / xs, y[refit], (x[test] - xm) / xs
    ridge = future @ np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ (b - ym)) + ym
    ensemble = []
    params = dict(features=np.array(features), xm=xm, xs=xs, ym=ym, ys=ys, seeds=SEEDS, epochs=best)
    for i, seed in enumerate(SEEDS):
        weights = []
        pred = fit(a, (b - ym) / ys, future, seed, (best,), weights_out=weights)
        ensemble.append(pred[best] * ys + ym)
        for j, weight in enumerate(weights):
            params[f"p{i}_{j}"] = weight
    np.savez_compressed(OUT / (model + ".npz"), **params)
    return pd.DataFrame({"mlp": np.mean(ensemble, axis=0), "ridge": ridge}, index=d.index[test])


def inference(frame: pd.DataFrame, path: Path) -> np.ndarray:
    """Replay the five trained networks on rows with the saved feature schema."""
    with np.load(path, allow_pickle=False) as state:
        x = frame[state["features"].tolist()].to_numpy(dtype=float)
        x = (x - state["xm"]) / state["xs"]
        if not np.isfinite(x).all():
            raise ValueError("Missing input")
        preds = []
        for i in range(len(state["seeds"])):
            w1, b1, w2, b2, w3, b3 = (state[f"p{i}_{j}"] for j in range(6))
            h = np.tanh(x @ w1 + b1)
            preds.append((np.tanh(h @ w2 + b2) @ w3 + b3).ravel())
        return np.mean(preds, axis=0) * state["ys"] + state["ym"]


def scores(d: pd.DataFrame, case: str, log: list[dict]) -> pd.DataFrame:
    target = case + "_pct"
    p = forecast(d, target, BASE + LAGS, case, log)
    p["no_market"] = forecast(d, target, BASE, case + "_weather", log).mlp
    p["actual_pct"] = d[target]
    p["g_per_kwh"] = d[case + "_g"]
    for k in ["fixed", "radiation", "smp", "demand", "notice"]:
        p[k] = d[k]
    return p


def replay(p: pd.DataFrame, season: str) -> pd.DataFrame:
    start, end, slots = WINDOWS[season]
    z = p.loc[start:end].copy()
    if (
        not z.index.equals(pd.date_range(start, end))
        or z.isna().any().any()
        or z.fixed.sum() != slots
    ):
        raise ValueError("Incomplete evaluation window")
    z["season"] = season
    z["fixed_take"] = z.fixed.astype(bool)
    for name in RANKERS:
        history = p.loc[p.index < start, name].to_numpy()
        trace = allocate(history, z[name].to_numpy(), slots)
        for key in trace:
            z[name + "_" + key] = trace[key].to_numpy()
    # Exploratory replay: the same predictions, but only spend each month's
    # published calendar quota. No outcomes enter this rule.
    trace_by_month = []
    for _, month in z.groupby(z.index.month):
        before = p.loc[p.index < month.index[0], "mlp"].to_numpy()
        trace_by_month.append(allocate(before, month.mlp.to_numpy(), int(month.fixed.sum())))
    monthly = pd.concat(trace_by_month, ignore_index=True)
    for key in monthly:
        z["monthly_mlp_" + key] = monthly[key].to_numpy()
    z["oracle_take"] = z.index.isin(z.actual_pct.nlargest(slots).index)
    return z


def compare(z: pd.DataFrame) -> pd.DataFrame:
    season = z.season.iloc[0]
    baseline = z[z.fixed_take]
    records = []
    for name in POLICIES:
        selected = z[z[name + "_take"]]
        if len(selected) != len(baseline):
            raise ValueError("Quota mismatch")
        records.append(
            dict(
                season=season,
                policy=name,
                days=len(selected),
                mean_pct=selected.actual_pct.mean(),
                delta_pp=selected.actual_pct.mean() - baseline.actual_pct.mean(),
                g_per_kwh=selected.g_per_kwh.mean(),
                delta_g=selected.g_per_kwh.mean() - baseline.g_per_kwh.mean(),
                under_10=(selected.actual_pct < 10).sum(),
                new_days=(~selected.fixed_take).sum(),
                notice_days=selected.notice.sum(),
                smp=selected.smp.mean(),
                demand_mw=selected.demand.mean(),
            )
        )
    return pd.DataFrame(records)


def errors(z: pd.DataFrame) -> pd.DataFrame:
    records = []
    for name in ("ridge", "no_market", "mlp"):
        diff = z[name] - z.actual_pct
        records.append(
            dict(
                season=z.season.iloc[0],
                model=name,
                n=len(z),
                mae_pp=diff.abs().mean(),
                rmse_pp=np.sqrt((diff**2).mean()),
                bias_pp=diff.mean(),
                pearson=z[name].corr(z.actual_pct),
            )
        )
    return pd.DataFrame(records)


def sensitivity(d: pd.DataFrame, z: pd.DataFrame) -> pd.DataFrame:
    """Change the accounting assumption, not the dates chosen by either policy."""
    rows = []
    for season, block in z.groupby("season", sort=False):
        variants = ["proxy", "full"] if season == "spring" else ["night_min", "low", "high"]
        for alt in ["market", *variants]:
            y = d.loc[block.index, alt + "_pct"]
            if y.isna().any():
                raise ValueError("Missing sensitivity target")
            gov = y[block.fixed_take].mean()
            for policy in ("mlp", "monthly_mlp"):
                mlp = y[block[policy + "_take"]].mean()
                rows.append(
                    dict(
                        season=season,
                        target=alt,
                        policy=policy,
                        fixed_pct=gov,
                        mlp_pct=mlp,
                        delta_pp=mlp - gov,
                    )
                )
    return pd.DataFrame(rows)


def write_report(z: pd.DataFrame, results: dict[str, pd.DataFrame]) -> None:
    template = ROOT / "seasons.template.html"
    frames = {"days": z.rename_axis("date").reset_index(), **results}
    frames["days"]["date"] = frames["days"]["date"].dt.strftime("%Y-%m-%d")
    payload = {
        name: json.loads(frame.to_json(orient="records", double_precision=7))
        for name, frame in frames.items()
    }
    page = template.read_text(encoding="utf-8").replace(
        "__PAYLOAD__", json.dumps(payload, allow_nan=False)
    )
    (OUT / "report.html").write_text(page, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parents[1] / "data")
    args = parser.parse_args()
    d, weights = prepare(args.data)
    OUT.mkdir(exist_ok=True)
    save(d.reset_index(), "daily.csv")
    save(weights.reset_index(), "site_weights.csv")
    log = []
    p = scores(d, "market", log)
    np.testing.assert_allclose(inference(d.loc[p.index], OUT / "market.npz"), p.mlp, atol=1e-9)
    save(p.reset_index(), "predictions.csv")
    blocks = [replay(p, s) for s in WINDOWS]
    z = pd.concat(blocks)
    save(z.reset_index(), "decisions.csv")
    tables = {
        "comparison": pd.concat([compare(x) for x in blocks], ignore_index=True),
        "metrics": pd.concat([errors(x) for x in blocks], ignore_index=True),
        "sensitivity": sensitivity(d, z),
    }
    # Separate spring re-fit for direct comparison with the older all-source pilot.
    spring = replay(scores(d, "full", log), "spring")
    save(spring.reset_index(), "spring_full_decisions.csv")
    tables["spring_full"] = compare(spring)
    tables["validation"] = pd.DataFrame(log)
    for name, frame in tables.items():
        save(frame, name + ".csv")
        print(name)
        print(frame.round(3).to_string(index=False))
    write_report(z, tables)


if __name__ == "__main__":
    main()
