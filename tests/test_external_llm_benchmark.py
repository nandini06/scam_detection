import unittest
from research.external_eval.data import Call
from research.external_eval.llm_benchmark import make_request, parse_verdict, score


class BenchmarkTests(unittest.TestCase):
    def test_request_excludes_label_and_metadata(self):
        c = Call("private-id", "pilot", "development", "secret-group", "secret-domain",
                 tuple(str(i) for i in range(10)), 1, "secret-reference")
        req, ref = make_request(c, "last8")
        self.assertEqual(set(req), {"request_id", "system", "user"})
        self.assertNotIn("secret", req["user"])
        self.assertNotIn("private-id", str(req))
        self.assertNotIn('"0"', req["user"])
        self.assertEqual(ref["label"], 1)
        self.assertNotEqual(make_request(c, "full")[0]["request_id"], req["request_id"])

    def test_parse_strict(self):
        self.assertEqual(parse_verdict('{"verdict":"SCAM"}'), "SCAM")
        for bad in ('SCAM','{"verdict":"YES"}','{"verdict":[]}','{"verdict":"SCAM","extra":1}',None):
            self.assertEqual(parse_verdict(bad), "INVALID")

    def test_abstentions_and_missing_count_as_incorrect(self):
        refs = [dict(request_id=str(i), case_id=str(i//2), cohort="pilot",
                     context=("full" if i%2==0 else "last8"), label=i//2) for i in range(4)]
        res = score(refs, [{"request_id":"0","raw":'{"verdict":"LEGITIMATE"}'},
                           {"request_id":"2","raw":'{"verdict":"UNCERTAIN"}'},
                           {"request_id":"3","raw":"bad"}])
        full, short = res["metrics"]
        self.assertEqual(full["strict_accuracy"], .5)
        self.assertEqual(full["positive_alert_recall"], 0.)
        self.assertEqual(full["macro_f1_abstention_penalized"], .5)
        self.assertEqual(short["verdict_counts"], {"MISSING":1, "INVALID":1})
        self.assertEqual(res["paired_correctness"]["pilot"], {"full_only":1,"neither_correct":1})
        with self.assertRaises(ValueError):
            score(refs, [{"request_id":"unknown","raw":"bad"}])
        with self.assertRaises(ValueError):
            score(refs, [{"request_id":"0","raw":"bad"}]*2)
