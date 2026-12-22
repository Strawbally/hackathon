# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["icechunk>=2", "zarr>=3", "xarray", "numpy", "pandas", "eccodes"]
# ///
"""GFS 과거 예보 원본에서 이틀 전 00UTC 실행의 낮 시간 값을 지점별로 받는다.

대상일 D의 09~16시(KST)는 D-2일 00UTC 실행의 48~55시간 뒤 예보다. 전날 18시보다
하루 이상 먼저 공개된 값만 쓴다. 월별로 data/raw/gfs/에 저장하고, 있으면 건너뛴다.
받은 자료에 빈 시각이 있으면 NOAA 원본(GRIB2)에서 같은 실행의 값을 받아 채운다.

    uv run --script scripts/fetch_gfs_archive.py --start 2021-05 --end 2026-11
"""

import argparse
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import eccodes
import icechunk
import numpy as np
import pandas as pd
import xarray as xr
import zarr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "gfs"
STORE = "https://dynamical-noaa-gfs.s3.us-west-2.amazonaws.com/noaa-gfs-forecast/v0.2.7.icechunk"
NOAA = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{run:%Y%m%d}/00/atmos/gfs.t00z.pgrb2.0p25.f{lead:03}"
FIRST_RUN = pd.Timestamp("2021-05-01")
LEADS = np.arange(48, 56)

# data/weather/README.md의 10개 지점과 같다.
SITES = {
    "전남_나주": (35.02, 126.71),
    "전남_해남": (34.57, 126.60),
    "전북_군산": (35.97, 126.74),
    "충남_서산": (36.78, 126.45),
    "충북_청주": (36.64, 127.49),
    "경북_안동": (36.57, 128.73),
    "경남_진주": (35.18, 128.11),
    "강원_원주": (37.34, 127.92),
    "경기_수원": (37.26, 127.03),
    "서울": (37.57, 126.98),
}
VARIABLES = {
    "radiation_avg": "downward_short_wave_radiation_flux_surface",
    "cloud_avg": "total_cloud_cover_atmosphere",
    "temp": "temperature_2m",
    "precip_rate": "precipitation_surface",
}

# NOAA 색인에서 찾을 이름과, 받은 자료가 맞는지 확인할 GRIB2 번호
# (분야, 묶음, 변수, 고도 종류, 8이면 구간 평균이고 0이면 순간값).
GRIB_FIELDS = {
    "radiation_avg": (r":DSWRF:surface:\d+-\d+ hour ave fcst:", (0, 4, 192, 1, 8)),
    "cloud_avg": (r":TCDC:entire atmosphere:\d+-\d+ hour ave fcst:", (0, 6, 1, 10, 8)),
    "temp": (r":TMP:2 m above ground:\d+ hour fcst:", (0, 0, 0, 103, 0)),
    "precip_rate": (r":PRATE:surface:\d+-\d+ hour ave fcst:", (0, 1, 7, 1, 8)),
}
GRIB_KEYS = (
    "discipline",
    "parameterCategory",
    "parameterNumber",
    "typeOfFirstFixedSurface",
    "productDefinitionTemplateNumber",
)
# 색인의 위치가 실제 파일과 어긋난 실행이 있어(2022-11-30) 앞뒤를 넉넉히 읽는다.
SEARCH_MARGIN = 4_000_000


def split_messages(data: bytes) -> Iterator[bytes]:
    """바이트 묶음에서 온전한 GRIB2 자료만 차례로 꺼낸다."""
    position = data.find(b"GRIB")
    while position >= 0:
        length = int.from_bytes(data[position + 8 : position + 16], "big")
        message = data[position : position + length]
        complete = length > 16 and len(message) == length and message.endswith(b"7777")
        if complete:
            yield message
        position = data.find(b"GRIB", position + (length if complete else 4))


def site_values(message: bytes, run: pd.Timestamp, lead: int, column: str) -> list[float] | None:
    """변수·실행일·예보 시간이 모두 맞는 자료면 지점별 값을, 아니면 None을 돌려준다."""
    handle = eccodes.codes_new_from_message(message)
    try:
        found = tuple(eccodes.codes_get_long(handle, key) for key in GRIB_KEYS)
        when = (
            eccodes.codes_get_long(handle, "dataDate"),
            eccodes.codes_get_long(handle, "dataTime"),
            eccodes.codes_get_long(handle, "endStep"),
        )
        level = eccodes.codes_get_long(handle, "level")
        if found != GRIB_FIELDS[column][1] or when != (int(f"{run:%Y%m%d}"), 0, lead):
            return None
        if column == "temp" and level != 2:
            return None
        points = [(round(lat * 4) / 4, round(lon * 4) / 4) for lat, lon in SITES.values()]
        values = [eccodes.codes_grib_find_nearest(handle, *point)[0].value for point in points]
    finally:
        eccodes.codes_release(handle)
    return [value - 273.15 for value in values] if column == "temp" else values


def noaa_field(run: pd.Timestamp, lead: int, column: str) -> list[float]:
    """NOAA 원본에서 한 변수가 있는 근처만 받아 10개 지점의 값을 읽는다."""
    url = NOAA.format(run=run, lead=lead)
    with urlopen(url + ".idx", timeout=60) as response:
        lines = response.read().decode().splitlines()
    starts = [int(x.split(":")[1]) for x in lines if re.search(GRIB_FIELDS[column][0], x)]
    if len(starts) != 1:
        raise ValueError(f"{url} 색인에서 {column}을 찾지 못했습니다.")
    first, last = max(starts[0] - SEARCH_MARGIN, 0), starts[0] + SEARCH_MARGIN
    request = Request(url, headers={"Range": f"bytes={first}-{last}"})
    with urlopen(request, timeout=60) as response:
        data = response.read()
    candidates = [site_values(m, run, lead, column) for m in split_messages(data)]
    matched = [values for values in candidates if values is not None]
    if len(matched) != 1:
        raise ValueError(f"{url}에서 {column} 자료를 {len(matched)}개 찾았습니다.")
    return matched[0]


def noaa_values(run: pd.Timestamp, lead: int, column: str) -> list[float]:
    """공개 복사본과 같은 뜻의 값. 강수만 직전 시각부터의 1시간 평균으로 푼다."""
    current = noaa_field(run, lead, column)
    hours = (lead - 1) % 6 + 1
    if column != "precip_rate" or hours == 1:
        return current
    before = noaa_field(run, lead - 1, column)
    pairs = zip(current, before, strict=True)
    return [max(now * hours - past * (hours - 1), 0.0) for now, past in pairs]


def fill_from_noaa(frame: pd.DataFrame) -> int:
    """빈 칸을 NOAA 원본으로 채우고 채운 칸 수를 돌려준다."""
    filled = 0
    for column in frame:
        empty = frame.index[frame[column].isna()]
        for run, lead in dict.fromkeys((run, lead) for run, lead, _ in empty):
            values = dict(zip(SITES, noaa_values(run, lead, column), strict=True))
            for site in SITES:
                if pd.isna(frame.at[(run, lead, site), column]):
                    frame.at[(run, lead, site), column] = values[site]
                    filled += 1
    return filled


def open_archive() -> xr.Dataset:
    repo = icechunk.Repository.open(icechunk.http_storage(STORE))
    return xr.open_zarr(repo.readonly_session("main").store, chunks=None)


def fetch_month(archive: xr.Dataset, month: pd.Period) -> str:
    path = OUT / f"gfs_{month}.csv"
    if path.exists():
        return f"{month} 이미 있음"
    days = pd.date_range(month.start_time, month.end_time.normalize())
    runs = days - pd.Timedelta(days=2)
    runs = runs[runs >= FIRST_RUN]
    names = list(SITES)
    points = archive[list(VARIABLES.values())].sel(
        init_time=runs, lead_time=LEADS.astype("timedelta64[h]").astype("timedelta64[ns]")
    )
    points = points.sel(
        latitude=xr.DataArray([SITES[n][0] for n in names], dims="site"),
        longitude=xr.DataArray([SITES[n][1] for n in names], dims="site"),
        method="nearest",
    )
    frames = {}
    for column, variable in VARIABLES.items():
        values = points[variable].transpose("init_time", "lead_time", "site").values
        frames[column] = values.reshape(-1)
    index = pd.MultiIndex.from_product([runs, LEADS, names], names=["run_utc", "lead_hour", "site"])
    frame = pd.DataFrame(frames, index=index)
    filled = fill_from_noaa(frame)
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, encoding="utf-8-sig", lineterminator="\n", float_format="%.7g")
    temporary.replace(path)
    return f"{month} {len(runs)}일, NOAA 원본으로 채운 값 {filled}칸"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2021-05")
    parser.add_argument("--end", default="2026-11")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    zarr.config.set({"async.concurrency": 16})
    archive = open_archive()
    months = pd.period_range(args.start, args.end, freq="M")
    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(lambda month: fetch_month(archive, month), months):
            print(line, flush=True)


if __name__ == "__main__":
    main()
