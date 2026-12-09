"""Guard timestamp ordering and label availability when changing features."""

import unittest

import pandas as pd

from ship_wait.data import TARGET, chronological_split
from ship_wait.features import ArrivalHistory


class TemporalTests(unittest.TestCase):
    def test_history_counts_only_strictly_past_arrivals_for_each_port(self):
        events = pd.DataFrame({
            "ARI_CO": ["A"] * 6,
            "ARI_PO": ["X", "X", "Y", "X", "X", "X"],
            "ATA": pd.to_datetime([
                "2022-01-01 00:00", "2022-01-07 00:00", "2022-01-07 12:00",
                "2022-01-08 00:00", "2022-01-08 00:00", "2022-01-09 00:00",
            ], utc=True),
            TARGET: [140, 0, 30, 99, 20, 10],
        })
        query = events.iloc[[3, 4]]
        daily, weekly = ArrivalHistory(events).transform(query)
        self.assertEqual(daily.tolist(), [1, 1])
        self.assertEqual(weekly.tolist(), [2, 2])

    def test_split_purges_labels_that_were_unavailable_and_keeps_ties_together(self):
        times = list(pd.date_range("2022-01-01", periods=20, freq="h", tz="UTC"))
        times[13] = times[14]
        waits = [0.0] * 20
        waits[12] = 3.0
        waits[16] = 2.0
        frame = pd.DataFrame({"ATA": times, TARGET: waits, "row": range(20)})
        fit, tune, holdout, fit_purged, tune_purged = chronological_split(frame)
        self.assertEqual((fit_purged, tune_purged), (1, 1))
        self.assertEqual(tune["row"].tolist(), [13, 14, 15])
        self.assertEqual(holdout["row"].tolist(), [17, 18, 19])
        self.assertLess(fit["ATA"].max(), tune["ATA"].min())
        self.assertLess(tune["ATA"].max(), holdout["ATA"].min())


if __name__ == "__main__":
    unittest.main()
