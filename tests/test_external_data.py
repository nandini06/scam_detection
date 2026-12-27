import csv
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from research.external_eval.data import Call, digest, load_callcenter, validate_calls, validate_split


class DataTests(unittest.TestCase):
    def test_overlap_and_duplicate_rejected(self):
        a = Call("a", "s", "train", "g1", "d", ("hello!",), 0, "ref")
        b = Call("b", "s", "test", "g2", "d", ("Hello",), 1, "ref")
        with self.assertRaises(ValueError):
            validate_split([a, b], ("train",), ("test",))
        with self.assertRaises(ValueError):
            validate_calls([a, a])

    def test_callcenter_labels_and_deduplication(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with zipfile.ZipFile(p / "calls.zip", "w") as z:
                for i, text in enumerate(["Hello!", "hello", "Checking in", ""]):
                    z.writestr(f"{i}.json", json.dumps({"text": text}))
            with (p / "review.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["source_id", "human_label"])
                w.writerow(["CC" + digest("hello")[:12], "U"])
            calls = load_callcenter([p / "calls.zip"], p / "review.csv")
            self.assertEqual(len(calls), 2)
            self.assertTrue(all(c.label is None for c in calls))
            self.assertEqual(len(calls[0].turns), 1)


if __name__ == "__main__":
    unittest.main()
