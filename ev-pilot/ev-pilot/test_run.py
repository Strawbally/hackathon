import unittest

import numpy as np
import pandas as pd

from run import ROOT, allocate


class PolicyTests(unittest.TestCase):
    def test_no_lookahead(self) -> None:
        history = np.arange(42)
        scores = np.arange(44)
        for i in range(1,44):
            changed = scores.copy()
            changed[i:] = 200
            pd.testing.assert_frame_equal(allocate(history,scores,17).iloc[:i],
                                          allocate(history,changed,17).iloc[:i])

    def test_quota(self) -> None:
        for budget in (0,1,17,44):
            for x in (np.ones(44),np.arange(44),-np.arange(44)):
                self.assertEqual(allocate(np.ones(42),x,budget)["take"].sum(),budget)

    def test_policy(self) -> None:
        for folder in (ROOT/"results").glob("*_*"):
            s = pd.read_csv(folder/"decisions.csv",index_col="date")
            self.assertEqual((len(s),s.fixed.sum(),s.mlp_take.sum()),(44,17,17))
            self.assertEqual(len(pd.read_csv(folder/"predictions.csv")),216)
            metric = s.actual_pct if folder.name.endswith("_pct") else s.g_per_kwh
            self.assertAlmostEqual(metric[s.oracle].sum(),metric.nlargest(17).sum())
            self.assertTrue(s.loc[["2026-05-01","2026-05-05","2026-05-25"],"fixed"].all())


if __name__ == "__main__":
    unittest.main()
