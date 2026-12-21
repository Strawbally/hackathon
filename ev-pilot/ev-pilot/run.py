"""Reproducible MLP and sequential allocation. Run with Python 3.12, pandas and NumPy."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
START, END = "2026-04-18", "2026-05-31"
SEEDS = (7, 19, 42, 73, 101)
EPOCHS = (10, 20, 40, 80, 120)


def allocate(history: np.ndarray, scores: np.ndarray, slots: int) -> pd.DataFrame:
    """One decision at a time using prior forecasts and the known calendar only."""
    memory = list(history)
    if not memory or not 0 <= slots <= len(scores):
        raise ValueError("Invalid history or quota")
    log = []
    for i, score in enumerate(scores):
        left = len(scores)-i
        threshold = np.quantile(memory[-42:], 1-slots/left)
        take = bool(slots and (slots == left or score >= threshold))
        log.append((slots, threshold, take))
        slots -= int(take)
        memory.append(score)
    assert slots == 0
    return pd.DataFrame(log,columns=["slots_before","threshold","take"])


def fit(
    x: np.ndarray,
    y: np.ndarray,
    future: np.ndarray,
    seed: int,
    epochs: tuple[int, ...],
    *,
    weights_out: list[np.ndarray] | None = None,
) -> dict[int, np.ndarray]:
    """Two tanh layers, linear output, MSE and Adam, returning checkpoint predictions."""
    rng = np.random.default_rng(seed)
    dims = (x.shape[1], 16, 8, 1)
    params = []
    for a,b in zip(dims[:-1],dims[1:],strict=True):
        params.extend([rng.normal(0,np.sqrt(2/(a+b)),(a,b)), np.zeros(b)])
    w1,b1,w2,b2,w3,b3 = params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    pred, step = {}, 0
    for epoch in range(1,max(epochs)+1):
        order = rng.permutation(len(x))
        for i in range(0,len(x),32):
            ids = order[i:i+32]
            h = np.tanh(x[ids]@w1+b1)
            k = np.tanh(h@w2+b2)
            e = 2*(k@w3+b3-y[ids,None])/len(ids)
            dk = (e@w3.T)*(1-k*k)
            dh = (dk@w2.T)*(1-h*h)
            grads = [x[ids].T@dh, dh.sum(0), h.T@dk, dk.sum(0), k.T@e, e.sum(0)]
            step += 1
            for j,p in enumerate(params):
                m[j] = .9*m[j]+.1*grads[j]
                v[j] = .999*v[j]+.001*grads[j]**2
                p -= .003*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        if epoch in epochs:
            pred[epoch] = (np.tanh(np.tanh(future@w1+b1)@w2+b2)@w3+b3).ravel()
    if weights_out is not None:
        weights_out.extend(p.copy() for p in params)
    return pred


def estimates(x: np.ndarray, y: np.ndarray, train: np.ndarray, evaluate: np.ndarray,
              epochs: tuple[int,...]) -> tuple[dict[int,np.ndarray], np.ndarray]:
    a, b = x[train], y[train]
    scale = np.maximum(a.std(0),1e-8)
    future = (x[evaluate]-a.mean(0))/scale
    a = (a-a.mean(0))/scale
    ridge = future @ np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@(b-b.mean())) + b.mean()
    models = [fit(a,(b-b.mean())/b.std(),future,seed,epochs) for seed in SEEDS]
    return {e:np.mean([r[e] for r in models],axis=0)*b.std()+b.mean() for e in epochs},ridge


def run(d: pd.DataFrame, case: str, objective: str) -> None:
    g = d[case+"_evening"] - d[case+"_day"]
    pct = 100*g/d[case+"_evening"]
    y = pct if objective=="pct" else g
    t = d.index
    angle = 2*np.pi*(t.dayofyear-1)/365.25
    sun = d.filter(like="sun_").mean(axis=1)
    temp = d.temp_seoul.to_numpy()
    x = np.column_stack([np.sin(angle),np.cos(angle),d.rest,t.weekday==5,t.weekday==6,
                         temp,abs(temp-19),d.filter(regex="^(sun|cloud)_")])
    # D-1 at 21:00 does not yet have a full D-1 evening label. Purge one day at cutoffs.
    train = (t<"2025-08-31") & y.notna().to_numpy()
    val = (t>="2025-09-01") & (t<"2025-12-31") & y.notna().to_numpy()
    refit = (t<"2025-12-31") & y.notna().to_numpy()
    test = t>="2026-01-01"
    grid,_ = estimates(x,y.to_numpy(),train,val,EPOCHS)
    losses = {k: float(np.abs(p-y[val].to_numpy()).mean()) for k,p in grid.items()}
    best = min(losses,key=losses.get)
    pred,linear = estimates(x,y.to_numpy(),refit,test,(best,))
    out = ROOT/"results"/(case+"_"+objective)
    out.mkdir(parents=True,exist_ok=True)
    print(case, objective, "train/validation/refit/test",*[m.sum() for m in (train,val,refit,test)])
    print("validation MAE",losses,"epoch",best)
    pd.Series(losses,name="validation_mae").to_csv(out/"validation.csv",index_label="epoch")
    z = pd.DataFrame(index=t[test])
    z["actual_pct"], z["g_per_kwh"] = pct[test],g[test]
    z["fixed"] = d.fixed[test].astype(bool)
    monthly = y[refit].groupby(t[refit].month).mean()
    z["monthly"] = z.index.month.map(monthly)
    z["lag2"] = y.shift(2)[test]
    z["ridge"],z["mlp"],z["sun"] = linear,pred[best],sun[test]
    assert np.isfinite(z.to_numpy(dtype=float)).all()
    metrics = []
    for label in ("monthly","lag2","ridge","mlp"):
        error = z[label]-y[test]
        metrics.append((label,error.abs().mean(),np.sqrt((error**2).mean()),z[label].corr(y[test])))
    metrics = pd.DataFrame(metrics,columns=["model","mae","rmse","r"])
    metrics.to_csv(out/"metrics.csv",index=False)
    print(metrics.round(3).to_string(index=False))
    spring = z.loc[START:END].copy()
    assert len(spring)==44 and spring.fixed.sum()==17
    for name in ("sun","ridge","mlp"):
        trace = allocate(z.loc[z.index<START,name].to_numpy(),spring[name].to_numpy(),17)
        for key in trace:
            spring[name+"_"+key] = trace[key].to_numpy()
    for key,col in [("posthoc","mlp"),("oracle","actual_pct" if objective=="pct" else "g_per_kwh")]:
        spring[key] = spring.index.isin(spring[col].nlargest(17).index)
    records = []
    for key in ("fixed","sun_take","ridge_take","mlp_take","posthoc","oracle"):
        subset = spring[spring[key]]
        records.append((key,len(subset),subset.actual_pct.mean(),subset.g_per_kwh.mean(),
                        (subset.actual_pct<10).sum(),(~subset.fixed).sum()))
    board = pd.DataFrame(
        records, columns=["policy", "days", "mean_pct", "mean_g_per_kwh", "under10", "new_days"]
    )
    print(board.round(3).to_string(index=False))
    board.to_csv(out/"comparison.csv",index=False)
    spring.to_csv(out/"decisions.csv")
    z.to_csv(out/"predictions.csv")
    if case == "all" and objective == "pct":
        template = (ROOT/"demo.template.html").read_text(encoding="utf-8")
        rows = spring.rename_axis("date").reset_index()
        rows["date"] = rows["date"].dt.strftime("%Y-%m-%d")
        payload = rows.to_json(orient="records",double_precision=9)
        (ROOT/"demo.html").write_text(template.replace("__DAILY__",payload),encoding="utf-8")


if __name__=="__main__":
    data = pd.read_csv(ROOT/"daily.csv",parse_dates=["date"]).set_index("date")
    assert data.index.equals(pd.date_range("2024-12-01","2026-08-04"))
    for scenario in ["all","market"]:
        for target in ["pct","grams"]:
            run(data,scenario,target)
