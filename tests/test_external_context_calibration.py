import unittest
import numpy as np
from research.external_eval.context_calibration import choose_policy, policy_scores


class CalibrationTests(unittest.TestCase):
    def test_asymmetric_gate_counts_both_passes(self):
        s, cost, expanded = policy_scores([-1., .2, .8], [1., -1., -1.],
                                          .5, .7, [3, 3, 3], [10, 10, 10])
        np.testing.assert_array_equal(s, [-1., -1., .8])
        np.testing.assert_array_equal(cost, [3, 13, 3])
        np.testing.assert_array_equal(expanded, [False, True, False])

    def test_full_fallback_when_no_savings(self):
        p = choose_policy([0, 1], {2: [-1., 1.]}, [-1., 1.],
                          {2: np.array([10, 10])}, np.array([10, 10]))
        self.assertIsNone(p["window"])

    def test_selects_saving_policy_with_quality_constraint(self):
        p = choose_policy([0, 1], {2: [-3., 3.]}, [-1., 1.],
                          {2: np.array([2, 2])}, np.array([10, 10]))
        self.assertEqual(p["window"], 2)
        self.assertEqual(p["mean_words"], 2)
