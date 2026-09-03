import unittest

from src.rag.llm_clients.json_utils import (
    extract_json_from_text,
    normalize_llm_result,
)


class JsonUtilsTests(unittest.TestCase):
    def test_extracts_json_surrounded_by_text(self) -> None:
        result = extract_json_from_text(
            'Result: {"label": "RISKY", "reason": "urgency"}'
        )
        self.assertEqual(result["label"], "RISKY")

    def test_keeps_non_json_output_for_evaluation(self) -> None:
        parsed = extract_json_from_text("not valid json")
        result = normalize_llm_result(parsed)

        self.assertEqual(result["label"], "UNCERTAIN")
        self.assertEqual(result["raw_output"], "not valid json")

    def test_keeps_api_error_for_evaluation(self) -> None:
        result = normalize_llm_result(
            {"label": "UNCERTAIN", "raw_error": "request timed out"}
        )
        self.assertEqual(result["raw_error"], "request timed out")


if __name__ == "__main__":
    unittest.main()
