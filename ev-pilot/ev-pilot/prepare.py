"""Prepare daily targets and archived D-1 forecasts. All clock times are KST."""
import json
import sys
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
URL = (
    "https://previous-runs-api.open-meteo.com/v1/forecast?"
    "latitude=35.02,35.97,36.78,36.57,37.57&longitude=126.71,126.74,126.45,128.73,126.98"
    "&start_date=2024-12-01&end_date=2026-08-05&hourly=shortwave_radiation_previous_day1,"
    "cloud_cover_previous_day1,temperature_2m_previous_day1&timezone=Asia%2FSeoul&models=gfs_global"
)
# Scenario coefficients in gCO2e/kWh. The aggregated 'other' category is a proxy.
FACTORS = {"수력":24, "유류":650, "유연탄":820, "원자력":12, "양수":0, "가스":490,
           "국내탄":820, "태양광(시장)":45, "풍력":11, "신에너지 및 기타":490,
           "태양광(PPA)":45, "태양광(BTM)":45}
HOLIDAYS = pd.to_datetime("""
2024-12-25 2025-01-01 2025-01-27 2025-01-28 2025-01-29 2025-01-30 2025-03-01
2025-03-03 2025-05-05 2025-05-06 2025-06-03 2025-06-06 2025-08-15 2025-10-03
2025-10-05 2025-10-06 2025-10-07 2025-10-08 2025-10-09 2025-12-25 2026-01-01
2026-02-16 2026-02-17 2026-02-18 2026-03-01 2026-03-02 2026-05-01 2026-05-05
2026-05-24 2026-05-25 2026-06-03 2026-06-06 2026-07-17
""".split())


def weather(cache: Path) -> pd.DataFrame:
    if not cache.exists():
        with urlopen(URL, timeout=120) as response:
            cache.write_bytes(response.read())
    forecasts = json.loads(cache.read_bytes())
    out = {}
    for area, item in zip(["naju","gunsan","seosan","andong","seoul"],forecasts,strict=True):
        assert item["utc_offset_seconds"] == 32400
        f = pd.DataFrame(item["hourly"])
        f.index = pd.to_datetime(f.pop("time"))
        for var,key in [("shortwave_radiation","sun"),("cloud_cover","cloud"),
                        ("temperature_2m","temp")]:
            if (area == "seoul") != (key == "temp"):
                continue
            # Radiation represents the previous hour. Instantaneous fields use 11,12,13.
            hours = [12,13,14] if key=="sun" else [11,12,13]
            x = f.loc[f.index.hour.isin(hours),var+"_previous_day1"]
            daily = x.groupby(x.index.normalize())
            assert (daily.count()==3).all()
            out[key+"_"+area] = daily.mean()
    return pd.DataFrame(out)


def targets(source: Path) -> pd.DataFrame:
    minute = pd.read_csv(source, parse_dates=["날짜"]).set_index("날짜")
    minute = minute.loc[~minute.index.duplicated(), list(FACTORS)].clip(lower=0).dropna()
    result = {}
    for case,mw in [("all",minute),("market",minute.drop(columns=["태양광(PPA)","태양광(BTM)"]))]:
        ci = (mw @ pd.Series(FACTORS).reindex(mw.columns))/mw.sum(axis=1)
        for name,lo,hi in [("day",11,14),("evening",18,22)]:
            x = ci[(ci.index.hour>=lo)&(ci.index.hour<hi)]
            groups = x.groupby(x.index.normalize())
            result[case+"_"+name] = groups.mean().where(groups.size() >= .95*(hi-lo)*60)
    return pd.DataFrame(result)


def main() -> None:
    source = next((ROOT.parent/"hackathon"/"data").glob("*1분*.zip"))
    cache = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"ev_gfs.json"
    d = targets(source).join(weather(cache))
    d = d.loc[:"2026-08-04"]
    if not d.index.equals(pd.date_range("2024-12-01","2026-08-04")):
        raise ValueError("Unexpected calendar")
    print("Missing by field",d.isna().sum().to_dict())
    d["rest"] = ((d.index.weekday>=5)|d.index.isin(HOLIDAYS)).astype(int)
    d["fixed"] = ((d.index>="2026-04-18")&(d.index<="2026-05-31")&(d.rest==1)).astype(int)
    assert d.fixed.sum()==17
    assert np.isfinite(d.loc["2026-04-18":"2026-05-31"]).all().all()
    d.to_csv(ROOT/"daily.csv",index_label="date",float_format="%.7f")


if __name__=="__main__":
    main()
