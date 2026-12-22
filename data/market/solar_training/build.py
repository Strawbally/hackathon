"""동봉한 원본과 정리된 시간별 자료로 학습용 표를 재생성한다."""

import io
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from sources import team_preprocess as team

OUT = Path(__file__).resolve().parent
SRC = OUT / "sources"
BOUNDARY = pd.Timestamp("2024-12-01")
END = pd.Timestamp("2026-11-30")


def save(frame: pd.DataFrame, name: str) -> None:
    frame.rename_axis("date").to_csv(
        OUT / name, encoding="utf-8-sig", date_format="%Y-%m-%d", lineterminator="\n"
    )


def solar_days(version: str, encoding: str) -> pd.DataFrame:
    with ZipFile(SRC / f"kpx-{version}.zip") as archive:
        names = [n for n in archive.namelist() if "육지" in n and "태양광" in n]
        assert len(names) == 1
        raw = pd.read_csv(io.BytesIO(archive.read(names[0])), encoding=encoding)
    assert raw[[f"{h}시" for h in range(1, 25)]].eq("출력제어").any(axis=1).all()
    raw.index = pd.to_datetime(raw.pop("일자"))
    assert raw.index.is_unique
    return raw.sort_index()


def audit(base: pd.DataFrame) -> pd.DatetimeIndex:
    old = solar_days("20241231", "utf-8-sig")
    recent = solar_days("20260930", "cp949")
    assert old.index.equals(recent.loc["2024"].index) and len(old) == 26
    extra = old.index[old.index < BOUNDARY]
    assert len(extra) == 25
    save(old.loc[extra], "additional_events.csv")
    check = base.loc[:"2026-09-30", ["solar_label", "status"]].copy()
    check["kpx_listed"] = check.index.isin(recent.index).astype(int)
    check["period"] = "through_2026_H1"
    check.loc["2026-07-01":, "period"] = "Q3_file_scope_uncertain"
    diff = check[check.solar_label != check.kpx_listed]
    print("Team/KPX differences", len(diff))
    save(diff, "label_review.csv")
    return extra


def main() -> None:
    base = team.read_csv(SRC / "curtailment_daily.csv", "date").set_index("date")
    assert base.index.equals(pd.date_range(BOUNDARY, END))
    extra = audit(base)
    official = solar_days("20260930", "cp949").loc["2024-01-01":"2026-06-30"].index
    assert len(official) == 120
    calendar = team.read_csv(SRC / "calendar_2024.csv", "date")
    cal = team.calendar_features(calendar)
    demand = team.read_csv(SRC / "demand_hourly.csv", "time")
    assert demand.time.is_unique
    lag = team.demand_features(demand).round(4)
    weights = pd.read_csv(SRC / "solar_sido_weights.csv", encoding="utf-8-sig")
    summaries = []
    for model, start, filename in [
        ("ecmwf_ifs025", "2024-03-08", "curtailment_daily.csv"),
        ("gfs_global", "2024-01-21", "curtailment_daily_gfs.csv"),
    ]:
        weather = team.read_csv(SRC / f"{model}_2024.csv.zip", "time")
        idx = pd.date_range(start, BOUNDARY - pd.Timedelta(days=1), name="date")
        assert not weather.duplicated(["time", "site"]).any()
        assert len(weather) == len(idx) * 70 and extra.isin(idx).all()
        data = pd.DataFrame(index=idx)
        data["solar_label"] = idx.isin(extra).astype(int)
        data["status"] = data.solar_label.map({1: "kpx_solar", 0: "kpx_no_event"})
        data = data.join(team.weather_features(weather, weights)).join(cal).join(lag)
        for season in team.FOLDS:
            data[f"split_{season}"] = team.split_column(data.index, season)
            assert data[f"split_{season}"].eq("train").all()
        data["is_discount_2026"] = 0
        assert list(data) == list(base)
        tail = base.copy()
        assert tail.isna().sum().sum() == 15
        for field in lag:
            filled = lag.loc[base.index, field]
            assert (tail[field].isna() | tail[field].eq(filled)).all()
            tail[field] = filled
        if model == "gfs_global":
            gfs = team.read_csv(SRC / "previous_runs_strict_gfs_hourly.zip", "time")
            assert not gfs.duplicated(["time", "site"]).any() and len(gfs) == 730 * 240
            gfs_day = team.weather_features(gfs, weights)
            tail[gfs_day.columns] = gfs_day
        result = pd.concat([data, tail]).round(4)
        assert result.index.equals(pd.date_range(start, END))
        assert result.notna().all().all() and result.solar_label.sum() == 151
        if model == "ecmwf_ifs025":
            pd.testing.assert_frame_equal(result.loc[base.index].where(base.notna()), base)
        verified = result.loc[:"2026-06-30"].copy()
        verified["solar_label"] = verified.index.isin(official).astype(int)
        verified["status"] = verified.solar_label.map({1: "kpx_solar", 0: "kpx_no_event"})
        assert verified.solar_label.sum() == 120
        changed = verified.index[verified.solar_label.ne(result.loc[verified.index, "solar_label"])]
        assert changed.tolist() == [pd.Timestamp("2026-05-25")]
        for name, frame in [(filename, result), (f"verified_{model}.csv", verified)]:
            for season in team.FOLDS:
                col = f"split_{season}"
                for subset in ("train", "val", "test", "unused"):
                    rows = frame[frame[col] == subset]
                    summaries.append([name, season, subset, len(rows), int(rows.solar_label.sum())])
            print(name, len(frame), "positive days", frame.solar_label.sum())
            save(frame, name)
    report = pd.DataFrame(summaries, columns=["file", "season", "split", "days", "positive_days"])
    report.to_csv(OUT / "splits.csv", encoding="utf-8-sig", index=False)
    print(report)


if __name__ == "__main__":
    main()
