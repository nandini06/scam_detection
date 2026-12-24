import csv
import json
import tempfile
import unittest
from pathlib import Path

from research.dataset_audit import (
    FIELDS, audit_rows, candidate_windows, compare_versions, duplicate_candidates,
    label_policy, load_csv, run, split_exchange,
)


def row(i, cid, step, text, label):
    return dict(zip(FIELDS, (str(cid), str(step), text, "", label, "", "")),
                row_id=f"row_{i:04d}", source_row_number=str(i))


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


class DatasetAuditTests(unittest.TestCase):
    def test_label_normalization_and_unknowns(self):
        for label in [" Safe ", "neutral", "LEGITIMATE", "'legitimate'"]:
            self.assertEqual(label_policy(label), ("SAFE", ""))
        for label in [" scam ", "Scam", "potential scam", "slightly_suspicious",
                      "highly_suspicious", "suspicious", "risky"]:
            self.assertEqual(label_policy(label), ("RISKY", ""))
        for label in [" scam_response ", " scam response "]:
            self.assertEqual(label_policy(label), ("", "ambiguous_scam_response"))
        for label in ["citing urgency\"", "unknown", "", "uncertain", "polite_ending"]:
            self.assertEqual(label_policy(label)[0], "")

    def test_duplicate_steps_quarantine_entire_id(self):
        rows = [row(1,1,1,"hello","neutral"),row(2,1,2,"bye","scam"),
                row(3,1,1,"different","neutral"),row(4,2,1,"hi","safe")]
        annotated, ids, report = audit_rows(rows)
        self.assertEqual(ids, {"1"})
        self.assertEqual(report["repeated_conversation_step_excess_rows"], 1)
        windows = candidate_windows(annotated, ids, 3)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0]["conversation_id"], "2")

    def test_gaps_quarantine_without_duplicate_steps(self):
        rows = [row(1,1,1,"hello","neutral"),row(2,1,3,"bye","scam")]
        self.assertEqual(audit_rows(rows)[1], {"1"})

    def test_windows_use_endpoint_not_previous_label(self):
        rows = [row(1,1,1,"a [Step: 1] b","scam"),
                row(2,1,2,"c [Step: 2] d","scam_response"),
                row(3,1,3,"e [Step: 3] f","neutral")]
        annotated, ids, _ = audit_rows(rows)
        windows = candidate_windows(annotated, ids, 2)
        self.assertFalse(windows[0]["supervised_eligible"])
        self.assertEqual(windows[0]["proposed_label"], "")
        self.assertTrue(windows[1]["supervised_eligible"])
        self.assertEqual(windows[1]["endpoint_id"], "row_0003")
        self.assertIn("current] e", windows[1]["chunk_text"])
        self.assertNotIn("scam_response", windows[0]["chunk_text"])
        self.assertEqual(split_exchange("hello [Step: 2] goodbye"), ("hello", "goodbye"))

    def test_exact_and_near_duplicate_candidates_across_ids(self):
        text = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
        rows = [row(1,1,1,text,"safe"),row(2,2,1,text.upper()+"!","safe"),
                row(3,3,1,text+" extra","scam"),row(4,4,1,"unrelated short text","safe")]
        annotated, ids, _ = audit_rows(rows)
        windows = candidate_windows(annotated, ids, 1)
        pairs = duplicate_candidates(windows)
        self.assertEqual(sum(p["match_type"]=="exact_normalized" for p in pairs),1)
        self.assertEqual(sum(p["match_type"]=="near_3gram_jaccard" for p in pairs),2)
        self.assertTrue(all(p["conversation_a"] != p["conversation_b"] for p in pairs))

    def test_compare_versions_unchanged_labels(self):
        a = [row(1,1,1,"a","scam")]
        b = [row(1,1,1,"b","scam")]
        r = compare_versions(a,b)
        self.assertEqual(r["changed_cells_by_column"]["TEXT"],1)
        self.assertEqual(r["changed_cells_by_column"]["LABEL"],0)
        self.assertFalse(compare_versions(a,[row(1,2,1,"b","scam")])["same_ordered_conversation_step_keys"])

    def test_bad_width_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"broken.csv"
            path.write_text(",".join(FIELDS)+"\n1,2,too few\n",encoding="utf-8")
            with self.assertRaises(ValueError):
                load_csv(path)

    def test_run_generates_review_files_preserves_sources_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); original, modified = root/"old.csv",root/"new.csv"
            rows = [row(1,1,1,"hello","scam_response"),row(2,2,1,"bye","scam")]
            save(original, rows); save(modified, rows)
            initial = modified.read_bytes()
            report = run(original,modified,root/"out",size=1)
            self.assertEqual(report["release_status"],"REQUIRES_HUMAN_REVIEW")
            self.assertEqual(report["candidate_windows"]["supervised_eligible"],1)
            self.assertEqual(modified.read_bytes(),initial)
            self.assertEqual(json.loads((root/"out/audit.json").read_text()),report)
            with (root/"out/annotation_review.csv").open(newline="",encoding="utf-8") as f:
                review = list(csv.DictReader(f))
            self.assertEqual(len(review),1);self.assertEqual(review[0]["approved_label"],"")
            self.assertTrue((root/"out/conversation_review.csv").exists())
            with self.assertRaises(FileExistsError):
                run(original,modified,root/"out",size=1)


if __name__ == "__main__":
    unittest.main()
