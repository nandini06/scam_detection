import unittest
import numpy as np
from research.external_eval.semantic import aggregate, chunk_ids


class SemanticTests(unittest.TestCase):
    def test_no_tokens_dropped(self):
        ids = list(range(17))
        chunks = chunk_ids(ids, 5)
        self.assertEqual([x for c in chunks for x in c], ids)
        self.assertTrue(all(len(c) <= 5 for c in chunks))

    def test_weighted_aggregation(self):
        vector = aggregate([[3, 0], [0, 4]], [3, 1])
        np.testing.assert_allclose(vector, np.array([3, 1]) / np.sqrt(10), rtol=1e-6)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            chunk_ids([], 1)
        with self.assertRaises(ValueError):
            aggregate([[1, 2]], [0])
