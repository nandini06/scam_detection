import unittest
from research.external_eval.data import Call
from research.external_eval.evaluate import evaluate_predictions, check_overlap


def call(uid, label):
    return Call(uid, "source", "external", uid, "domain", (uid,), label, "reference")


class EvaluationTests(unittest.TestCase):
    def test_unlabeled_not_treated_as_negative(self):
        r = evaluate_predictions([call("a", 1), call("b", None)], [1, 1], [0.9, 0.8])
        self.assertEqual(r["alerts"], 2)
        self.assertEqual(r["labeled"], 1)
        self.assertEqual(r["recall"], 1)
        self.assertIsNone(r["labeled_negative_alert_rate"])
        self.assertNotIn("macro_f1", r)

    def test_two_class_metrics(self):
        r = evaluate_predictions([call("a", 1), call("b", 0)], [1, 0], [0.9, 0.1])
        self.assertEqual(r["macro_f1"], 1)
        self.assertEqual(r["balanced_accuracy"], 1)

    def test_overlap(self):
        with self.assertRaises(ValueError):
            check_overlap([call("a", 1)], [call("a", 1)])
