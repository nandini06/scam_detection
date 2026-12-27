import unittest
import numpy as np
from research.external_eval.data import Call
from research.external_eval.early_detection import (
    context_at, first_alert, metrics, prefix_end, threshold_for_budget)


class EarlyDetectionTests(unittest.TestCase):
    def test_causal_context(self):
        self.assertEqual(context_at(("one", "two", "future"), 2), "one two")
        self.assertEqual(context_at(("one", "two", "future"), 2, 1), "two")
        self.assertEqual(prefix_end(9, .25), 3)
        with self.assertRaises(ValueError):
            context_at(("one",), 2)

    def test_threshold_respects_call_budget_with_ties(self):
        trajectories = [[0., .9], [.9], [.1], [.2], [99.]]
        t = threshold_for_budget([0,0,0,0,1], trajectories, .25)
        self.assertEqual(t, .9)
        self.assertIsNone(first_alert([.9], t))
        self.assertEqual(first_alert([0., .91], t), 2)

    def test_cumulative_alerts_never_reset(self):
        calls = [Call("a", "icfd", "train", "a", "d", ("a","b","c","d"), 1, "ref"),
                 Call("b", "icfd", "train", "b", "d", ("a","b","c","d"), 0, "ref")]
        r = metrics(calls, [np.array([0.,1.,0.,0.]), np.array([0.,0.,0.,1.])], .5)
        self.assertEqual(r["cumulative_positive_alert_rate"], {"0.25":0., "0.5":1., "0.75":1., "1.0":1.})
        self.assertEqual(r["cumulative_negative_alert_rate"]["1.0"], 1.)
        self.assertEqual(r["median_first_alert_turn_fraction_detected_only"], .5)

    def test_missed_positives_remain_in_denominator(self):
        calls = [Call(str(i), "icfd", "train", str(i), "d", ("a","b"), 1, "ref")
                 for i in range(2)]
        r = metrics(calls, [np.array([1.,0.]), np.array([0.,0.])], .5)
        self.assertEqual(r["cumulative_positive_alert_rate"]["1.0"], .5)
        self.assertIsNone(r["cumulative_negative_alert_rate"]["1.0"])
