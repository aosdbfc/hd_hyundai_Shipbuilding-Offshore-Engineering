"""Selection tests for the DACON-style model comparison."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ship_wait.data import TARGET
from ship_wait.modeling import Candidate, compare_candidates


class ModelingTests(unittest.TestCase):
    def test_submission_uses_tuning_winner_even_when_holdout_ranks_it_last(self):
        data = SimpleNamespace(
            tune=pd.DataFrame({TARGET: [0.0, 0.0]}),
            holdout=pd.DataFrame({TARGET: [100.0, 100.0]}),
        )
        first = Candidate("model_a", 1.0, np.zeros(2), np.zeros(2), np.zeros(2))
        second = Candidate("model_b", 1.0, np.full(2, 100.0), np.full(2, 100.0), np.full(2, 100.0))
        scores, selected, weights = compare_candidates([second, first], data)
        self.assertEqual(selected.name, "model_a")
        self.assertEqual(scores.sort_values("mae_h").iloc[0]["model"], "model_b")
        self.assertEqual(weights, {"model_a": 0.95, "model_b": 0.05})

    def test_top_two_can_blend_into_the_submission(self):
        data = SimpleNamespace(
            tune=pd.DataFrame({TARGET: [10.0, 10.0]}),
            holdout=pd.DataFrame({TARGET: [12.0, 12.0]}),
        )
        first = Candidate("model_a", 1.0, np.zeros(2), np.full(2, 2.0), np.full(2, 6.0))
        second = Candidate("model_b", 1.0, np.full(2, 20.0), np.full(2, 22.0), np.full(2, 18.0))
        scores, selected, weights = compare_candidates([first, second], data)
        self.assertEqual(selected.name, "weighted_blend")
        self.assertEqual(weights, {"model_a": 0.5, "model_b": 0.5})
        self.assertEqual(scores.iloc[0]["tune_mae_h"], 0.0)
        np.testing.assert_array_equal(selected.test, np.full(2, 12.0))


if __name__ == "__main__":
    unittest.main()
