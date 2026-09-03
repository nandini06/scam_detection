import unittest

from src.ingestion.cleaners import normalize_label


class NormalizeLabelTests(unittest.TestCase):
    def test_maps_known_safe_and_risky_variants(self) -> None:
        self.assertEqual(normalize_label("neutral"), "safe")
        self.assertEqual(normalize_label("scam_response"), "safe")
        self.assertEqual(normalize_label("highly_suspicious"), "scam")

    def test_preserves_uncertainty(self) -> None:
        self.assertEqual(normalize_label("uncertain"), "uncertain")
        self.assertEqual(normalize_label(None), "uncertain")

    def test_does_not_silently_mark_unknown_labels_safe(self) -> None:
        self.assertEqual(normalize_label("new_unreviewed_label"), "uncertain")


if __name__ == "__main__":
    unittest.main()
