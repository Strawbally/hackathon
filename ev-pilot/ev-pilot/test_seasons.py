"""Regression tests for the seasonal extension. Run after train_seasons.py."""

import unittest

import numpy as np
import pandas as pd
from prepare_seasons import BASE, DAYS, LAGS, MARKET_SOURCES, split_renewables
from train_seasons import OUT, POLICIES, WINDOWS, inference, masks, replay


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name, parse_dates=["date"]).set_index("date")


class SeasonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.d = load("daily.csv")
        cls.p = load("predictions.csv")
        cls.z = load("decisions.csv")

    def test_time_split(self) -> None:
        self.assertTrue(self.d.index.equals(DAYS))
        train, val, refit, test = masks(self.d, "market_pct")
        self.assertEqual([int(x.sum()) for x in (train, val, refit, test)], [265, 121, 387, 300])
        self.assertGreater((DAYS[val].min() - DAYS[train].max()).days, 1)
        self.assertGreater((DAYS[test].min() - DAYS[refit].max()).days, 1)
        self.assertTrue(self.p.index.equals(DAYS[test]))
        self.assertTrue(self.p.actual_pct.notna().all())
        self.assertTrue(self.d.loc["2026-10-28":, "market_pct"].isna().all())
        self.assertEqual(self.d.loc["2026-10-31", "fixed"], 1)

    def test_input_timing(self) -> None:
        self.assertFalse(
            set(BASE + LAGS) & {"mlp", "market_pct", "fixed", "notice", "smp", "demand"}
        )
        for k in ("smp", "demand"):
            for lag in (2, 7):
                np.testing.assert_allclose(
                    self.d[k].shift(lag), self.d[f"{k}_lag{lag}"], equal_nan=True
                )
        w = pd.read_csv(OUT / "site_weights.csv").set_index("site").weight
        self.assertEqual(len(w), 10)
        self.assertAlmostEqual(w.sum(), 1)
        self.assertEqual(w["전남_나주"], w["전남_해남"])

    def test_saved_networks(self) -> None:
        for name, rows in [("market", self.p), ("full", load("spring_full_decisions.csv"))]:
            for suffix, col in [("", "mlp"), ("_weather", "no_market")]:
                path = OUT / (name + suffix + ".npz")
                with np.load(path, allow_pickle=False) as state:
                    self.assertEqual(state["features"].tolist(), BASE if suffix else BASE + LAGS)
                    self.assertEqual(state["seeds"].size, 5)
                values = inference(self.d.loc[rows.index], path)
                np.testing.assert_allclose(values, rows[col], rtol=0, atol=1e-6)

    def test_decisions_and_comparison(self) -> None:
        board = pd.read_csv(OUT / "comparison.csv").set_index(["season", "policy"])
        for season, (start, end, n) in WINDOWS.items():
            a = self.z.loc[start:end]
            self.assertEqual(len(a), 44 if season == "spring" else 53)
            self.assertEqual(a.fixed.sum(), n)
            for key in POLICIES:
                chosen = a.loc[a[key + "_take"]]
                self.assertEqual(len(chosen), n)
                self.assertAlmostEqual(
                    board.loc[(season, key), "mean_pct"], chosen.actual_pct.mean(), 6
                )
            self.assertAlmostEqual(
                a.loc[a.oracle_take, "actual_pct"].sum(), a.actual_pct.nlargest(n).sum(), 5
            )
            monthly = a.groupby(a.index.month)
            self.assertTrue((monthly.fixed.sum() == monthly.monthly_mlp_take.sum()).all())

    def test_no_lookahead(self) -> None:
        for season, (start, end, _) in WINDOWS.items():
            original = replay(self.p, season)
            changed = self.p.copy()
            changed.loc[start:end, ["notice", "smp", "demand", "actual_pct", "g_per_kwh"]] = 0
            midpoint = original.index[len(original) // 2]
            changed.loc[midpoint:, ["ridge", "radiation", "no_market", "mlp"]] = 1e6
            before = original.index < midpoint
            cols = [x for x in original.columns if x.endswith("_take") and x != "oracle_take"]
            pd.testing.assert_frame_equal(
                original.loc[before, cols], replay(changed, season).loc[before, cols]
            )

    def test_proxy_conservation(self) -> None:
        gen = pd.DataFrame(
            0.0, index=pd.date_range("2026-09-10", periods=24, freq="h"), columns=MARKET_SOURCES
        )
        gen["신재생·기타"] = [3] * 5 + [1, 8] + [3] * 17
        adjusted = split_renewables(gen)
        self.assertTrue((adjusted >= 0).all().all())
        np.testing.assert_allclose(gen.sum(axis=1), adjusted.sum(axis=1))
        self.assertEqual(adjusted["태양광(시장)"].iloc[6], 5)


if __name__ == "__main__":
    unittest.main()
