"""Align the four team datasets in KST. Only lagged market signals enter the model."""

from pathlib import Path

import numpy as np
import pandas as pd

NOON = (11, 12, 13)
EVENING = (18, 19, 20, 21)
DAYS = pd.date_range("2024-12-01", "2026-11-30", name="date")
HOURS = pd.date_range(DAYS[0], periods=24 * len(DAYS), freq="h")
BASE = [
    "sin_doy",
    "cos_doy",
    "rest",
    "sat",
    "sun",
    "radiation",
    "cloud",
    "temp",
    "precip",
    "rad_spread",
    "seoul_temp",
    "temp_gap",
]
LAGS = [f"{k}_lag{n}" for n in (2, 7) for k in ("smp", "demand")]
MARKET_SOURCES = ["원자력", "유연탄", "국내탄", "가스", "유류", "양수", "수력"]
RENEWABLES = ["태양광(시장)", "풍력", "신에너지 및 기타"]


def mean_hours(x: pd.Series, hours: tuple[int, ...]) -> pd.Series:
    part = x[x.index.hour.isin(hours)]
    daily = part.groupby(part.index.normalize())
    return daily.mean().where(daily.count() == len(hours))


def weather(data: Path) -> tuple[pd.DataFrame, pd.Series]:
    # The team already shifted accumulated fields to the interval start.
    w = pd.read_csv(data / "weather/previous_runs_hourly.zip", parse_dates=["time"])
    sites = w[["site", "sido"]].drop_duplicates().set_index("site").sido
    if len(sites) != 10 or not sites.index.is_unique:
        raise ValueError("Unexpected station list")
    w = w.loc[w.time.dt.hour.isin(NOON)].copy()
    w["date"] = w.time.dt.normalize()
    if w.duplicated(["time", "site"]).any() or len(w) != len(DAYS) * len(sites) * 3:
        raise ValueError("Check D-1 station timestamps")
    # Freeze weights before validation starts, not from the full 2025 calendar year.
    solar = pd.read_csv(data / "generation/solar_by_sido_2025.zip", parse_dates=["time"])
    first_half = solar.loc[solar.time.between("2025-01-01", "2025-07-01", inclusive="left")]
    energy = first_half.groupby("sido").solar_mwh.sum()
    weights = sites.map(energy) / sites.map(sites.value_counts())
    weights = (weights / weights.sum()).rename("weight")
    if weights.isna().any() or not np.isclose(weights.sum(), 1):
        raise ValueError("Incomplete solar weights")
    result = pd.DataFrame(index=DAYS)
    for field in ("radiation", "cloud", "temp", "precip"):
        col = field + "_d1"
        if w[col].isna().any():
            raise ValueError("Missing " + col)
        hourly = w.pivot(index="time", columns="site", values=col)
        matrix = hourly.groupby(hourly.index.normalize()).mean()
        result[field] = matrix @ weights
        if field == "radiation":
            result["rad_spread"] = matrix.std(axis=1)
        if field == "temp":
            result["seoul_temp"] = matrix["서울"]
            result["temp_gap"] = (matrix["서울"] - 19).abs()
    return result, weights


def market(data: Path) -> pd.DataFrame:
    folder = data / "market"
    out = pd.DataFrame(index=DAYS)
    for key, name, field in [
        ("smp", "smp_hourly", "smp_land"),
        ("demand", "demand_forecast_hourly", "demand_forecast_mw"),
    ]:
        series = pd.read_csv(folder / (name + ".csv"), parse_dates=["time"]).set_index("time")[
            field
        ]
        if not series.index.equals(HOURS) or series.isna().any():
            raise ValueError(name + " has missing or duplicate hours")
        out[key] = mean_hours(series, NOON)
        for lag in (2, 7):
            out[f"{key}_lag{lag}"] = out[key].shift(lag)
    notices = pd.read_csv(folder / "curtailment_days.csv", parse_dates=["date"])
    out["notice"] = DAYS.isin(notices.date).astype(int)
    return out


def intensity(power: pd.DataFrame, ef: pd.Series) -> pd.Series:
    factors = ef.loc[power.columns]
    if factors.isna().any():
        raise ValueError("Unmapped source")
    return (power @ factors) / power.sum(axis=1, min_count=len(power.columns))


def split_renewables(power: pd.DataFrame, *, use_night_min: bool = False) -> pd.DataFrame:
    # Team B proxy. Solar can never exceed the measured block.
    mixed = power["신재생·기타"]
    if use_night_min:
        # Same midnight-to-05:59 minimum as scripts/fall_2026_check.py (PR #20).
        early = mixed[mixed.index.hour <= 5]
        floor = early.groupby(early.index.normalize()).min()
    else:
        floor = mean_hours(mixed, (0, 1, 2, 3, 4))
    night = floor.reindex(mixed.index.normalize())
    solar = (mixed - night.to_numpy()).clip(lower=0)
    expanded = power[MARKET_SOURCES].copy()
    expanded["태양광(시장)"] = solar
    expanded["신에너지 및 기타"] = mixed - solar
    return expanded


def targets(data: Path) -> pd.DataFrame:
    ef = (
        pd.read_csv(data / "reference/emission_factors.csv")
        .set_index("source")
        .ipcc_lifecycle_g_per_kwh
    )
    raw = pd.read_csv(next(data.glob("*1분*.zip")), parse_dates=["날짜"]).set_index("날짜")
    raw = raw.loc[~raw.index.duplicated(), ef.index].clip(lower=0)
    hourly = raw.resample("h").mean().where(raw.resample("h").count() >= 57)
    # Use the settlement file for the entire overlap day, which has no minute-level evening.
    traded = (
        pd.read_csv(
            data / "generation/generation_hourly_20260805_20261027.csv", parse_dates=["time"]
        )
        .set_index("time")
        .rename(columns={"무연탄": "국내탄", "LNG": "가스", "유전": "유류"})
    )
    if not traded.index.equals(pd.date_range("2026-08-05", "2026-10-27 23:00", freq="h")):
        raise ValueError("Unexpected settlement range")
    if traded.isna().any().any():
        raise ValueError("Missing settlement values")
    traded = traded.clip(lower=0)
    hourly = hourly.loc[hourly.index < traded.index[0]]
    observed = hourly[MARKET_SOURCES + RENEWABLES]
    # Simulate the eight-source proxy on earlier dates for a sensitivity comparison.
    grouped = observed[MARKET_SOURCES].copy()
    grouped["신재생·기타"] = observed[RENEWABLES].sum(axis=1, min_count=3)
    proxy = intensity(split_renewables(pd.concat([grouped, traded])), ef)
    series = {
        "market": pd.concat([intensity(observed, ef), proxy.loc[traded.index]]),
        "full": intensity(hourly, ef),
        "proxy": proxy,
        "night_min": intensity(split_renewables(traded, use_night_min=True), ef),
    }
    # Alternative attribution of the unknown mix on the same selected dates.
    for label, factor in [("low", "태양광(시장)"), ("high", "신에너지 및 기타")]:
        series[label] = intensity(traded.rename(columns={"신재생·기타": factor}), ef)
    out = pd.DataFrame(index=DAYS)
    for scenario, ci in series.items():
        day = mean_hours(ci, NOON)
        evening = mean_hours(ci, EVENING)
        out[scenario + "_g"] = evening - day
        out[scenario + "_pct"] = 100 * (1 - day / evening)
    return out


def prepare(data: Path) -> tuple[pd.DataFrame, pd.Series]:
    cal = pd.read_csv(data / "calendar/calendar.csv", parse_dates=["date"]).set_index("date")
    if not cal.index.equals(DAYS) or not (cal.weekday == DAYS.weekday).all():
        raise ValueError("Unexpected calendar")
    d, weights = weather(data)
    d = d.join(market(data)).join(targets(data))
    angle = 2 * np.pi * (DAYS.dayofyear - 1) / 365.25
    d["sin_doy"], d["cos_doy"] = np.sin(angle), np.cos(angle)
    d["rest"] = ((cal.is_weekend == 1) | (cal.is_holiday == 1)).astype(int)
    d["sat"] = (DAYS.weekday == 5).astype(int)
    d["sun"] = (DAYS.weekday == 6).astype(int)
    d["fixed"] = cal.is_discount_2026
    if not np.isfinite(d[BASE + LAGS].iloc[7:].to_numpy()).all():
        raise ValueError("Incomplete features after lag warm-up")
    return d, weights
