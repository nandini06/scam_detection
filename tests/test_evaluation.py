import unittest

import pandas as pd

from evaluate_model_comparison import summarize_experiment


class EvaluationTests(unittest.TestCase):
    def test_reports_coverage_and_full_set_accuracy(self) -> None:
        predictions = pd.DataFrame(
            {
                "true_label": ["safe", "scam", "scam", "safe"],
                "predicted_label": ["SAFE", "RISKY", "UNCERTAIN", "RISKY"],
            }
        )

        summary = summarize_experiment("example", predictions)

        self.assertEqual(summary["binary_evaluated_rows"], 3)
        self.assertAlmostEqual(summary["coverage"], 0.75)
        self.assertAlmostEqual(summary["accuracy"], 2 / 3)
        self.assertAlmostEqual(summary["full_set_accuracy"], 0.5)
        self.assertEqual(summary["uncertain_count"], 1)


if __name__ == "__main__":
    unittest.main()
