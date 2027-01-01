import tempfile
import unittest
from pathlib import Path
import shutil

from research.results.analyze_llm import analyze, exact_p, holm, wilson

SOURCE=Path(__file__).resolve().parents[1]/"research"/"results"/"llm"

class AggregateResultsTest(unittest.TestCase):
    def test_actual_aggregate(self):
        rows,pairs,usage=analyze(SOURCE)
        self.assertEqual(len(rows),16)
        self.assertEqual(len(pairs),8)
        self.assertEqual(sum(r["requests"] for r in usage),2130)
        self.assertEqual(sum(r["invalid"] for r in rows),14)
        self.assertAlmostEqual(sum(float(r["estimated_cost_usd"]) for r in usage),1.8363609)
        self.assertEqual(next(r["tp"] for r in rows if
                              (r["model"],r["cohort"],r["context"])==("openai","pilot","full")),60)

    def test_exact_and_holm(self):
        self.assertEqual(exact_p(0,0),1.)
        self.assertEqual(exact_p(5,0),.0625)
        self.assertEqual(exact_p(2,2),1.)
        self.assertEqual(holm([.04,.01,.03]),[.06,.03,.06])
        lo,hi=wilson(0,159)
        self.assertAlmostEqual(lo,0.)
        self.assertGreater(hi,0.)

    def test_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            copy=Path(d)/"llm"
            shutil.copytree(SOURCE,copy)
            with (copy/"openai.metrics.json").open("a") as f:
                f.write(" ")
            with self.assertRaisesRegex(ValueError,"hash mismatch"):
                analyze(copy)
