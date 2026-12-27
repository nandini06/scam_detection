import unittest
from research.external_eval.context import adaptive, bounded_recent, fixed, retrieve_context


class FakeModel:
    def __init__(self, scores):
        self.scores = iter(scores)
        self.inputs = []
    def decision_function(self, x):
        self.inputs.extend(x)
        return [next(self.scores)]


class ContextTests(unittest.TestCase):
    def test_fixed_order(self):
        self.assertEqual(fixed(("first", "second", "third"), 2), "second third")

    def test_retrieve_budget_and_order(self):
        t = ("parcel arriving monday", "unrelated topic", "parcel question", "monday delivery")
        self.assertEqual(retrieve_context(t, 7), "parcel arriving monday parcel question monday delivery")
        self.assertLessEqual(len(retrieve_context(t, 2).split()), 2)
        self.assertEqual(bounded_recent(("one two three",), 2), "two three")

    def test_confident_no_expansion(self):
        t = ("earlier", "recent", "current")
        m = FakeModel([0.7])
        self.assertEqual(adaptive(m, t, budget=8), (0.7, 2, False))

    def test_uncertain_counts_both_passes(self):
        t = ("earlier", "recent", "current")
        m = FakeModel([0.1, -0.8])
        self.assertEqual(adaptive(m, t, budget=8), (-0.8, 5, True))
        self.assertEqual(m.inputs, ["recent current", "earlier recent current"])
