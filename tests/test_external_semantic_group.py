import unittest
from research.external_eval.data import Call
from research.external_eval.semantic_group import group_sample, split_calls


def examples():
    return [Call(f"{g}:{i}", "icfd", "train", str(g), "test",
                 (f"unique example {g} {i}",), g % 2, "reference")
            for g in range(16) for i in range(4)]


class SemanticGroupTests(unittest.TestCase):
    def test_sampling_is_order_independent(self):
        rows = examples()
        self.assertEqual(group_sample(rows, 2), group_sample(rows[::-1], 2))
        self.assertEqual(len(group_sample(rows, 2)), 32)
        self.assertEqual(len(group_sample(rows, 0)), 64)
        with self.assertRaises(ValueError):
            group_sample(rows, -1)

    def test_scenario_split(self):
        a, b = split_calls(examples())
        self.assertEqual(len(a) + len(b), 64)
        self.assertFalse({c.group for c in a} & {c.group for c in b})
