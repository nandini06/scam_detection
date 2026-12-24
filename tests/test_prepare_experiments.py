import unittest
from collections import Counter

from research.prepare_experiments import (
    exact_dedup, group_conversations, stratified_group_assignment, verify_cohort,
)
from research.evaluate_baselines import evaluate, metrics


def window(e, cid, text, label, split="train", group=None):
    return {"endpoint_id":e,"conversation_id":cid,"duplicate_text":text,
            "chunk_text":text,"proposed_label":label,"split":split,
            "scenario_group":group or cid}


class PreparationTests(unittest.TestCase):
    def test_exact_duplicate_agrees_keep_first(self):
        items={"row_1":window("row_1","1","same","RISKY"),
               "row_2":window("row_2","2","same","RISKY"),
               "row_3":window("row_3","3","other","SAFE")}
        keep,drop=exact_dedup([items],items)
        self.assertEqual(keep,{"row_1","row_3"})
        self.assertEqual(drop,[{"endpoint_id":"row_2","reason":"redundant_exact_text",
                                "retained_endpoint_id":"row_1"}])

    def test_conflicting_exact_text_excludes_all_members(self):
        items={"row_1":window("row_1","1","same","RISKY"),
               "row_2":window("row_2","2","same","SAFE")}
        keep,drop=exact_dedup([items],items)
        self.assertEqual(keep,set())
        self.assertEqual({d["reason"] for d in drop},{"exact_text_label_conflict"})

    def test_aligned_dedup_across_context_sizes(self):
        long={"a":window("a","1","long a","SAFE"),"b":window("b","2","long b","SAFE")}
        short={"a":window("a","1","same","SAFE"),"b":window("b","2","same","SAFE")}
        keep,_=exact_dedup([long,short],long)
        self.assertEqual(keep,{"a"})

    def test_group_union_transitive(self):
        families={"1":"charity","2":"charity","3":"supplier","4":"other"}
        pairs=[{"conversation_a":"2","conversation_b":"3"}]
        group,_=group_conversations(families,pairs)
        self.assertEqual(group["1"],group["3"])
        self.assertNotEqual(group["1"],group["4"])

    def test_balanced_assignment_deterministic(self):
        group={str(i):str(i) for i in range(8)}
        rows=[window(f"{i}-{l}",str(i),f"{i}-{l}",l)
              for i in range(8) for l in ("SAFE","RISKY")]
        first,score=stratified_group_assignment(rows,group,42,1500)
        second,_=stratified_group_assignment(rows,group,42,1500)
        self.assertEqual(first,second)
        self.assertTrue(all(n>=2 for n in Counter(first.values()).values()))

    def test_cross_split_leakage_rejected(self):
        for key in ("conversation_id","scenario_group","duplicate_text"):
            a=window("a","1","text a","SAFE")
            b=window("b","2","text b","SAFE","test")
            b[key]=a[key]
            with self.assertRaises(ValueError):
                verify_cohort([a,b])

    def test_unique_clean_cohort(self):
        verify_cohort([window("a","1","text a","SAFE"),
                       window("b","2","text b","RISKY","test")])

    def test_baseline_metrics(self):
        d=metrics(["RISKY","RISKY","SAFE","SAFE"],["RISKY","SAFE","RISKY","SAFE"])
        self.assertEqual((d["tp"],d["tn"],d["fp"],d["fn"]),(1,1,1,1))
        self.assertEqual(d["f1"],.5)

    def test_baseline_no_leakage_and_fixed_predictions(self):
        train=[window("a","1","red apple","SAFE"),window("b","2","red fruit","SAFE"),
               window("c","3","blue car","RISKY"),window("d","4","blue engine","RISKY")]
        val=[window("e","5","red apple fruit","SAFE","validation"),
             window("f","6","blue car engine","RISKY","validation")]
        result,pred=evaluate(train,val)
        self.assertEqual(set(result),{"majority","tfidf_logistic","tfidf_knn1","tfidf_knn3"})
        self.assertEqual(len(pred),8)
        val[0]["scenario_group"]=train[0]["scenario_group"]
        with self.assertRaises(ValueError):
            evaluate(train,val)


if __name__=="__main__":
    unittest.main()
