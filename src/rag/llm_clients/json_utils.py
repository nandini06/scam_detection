import json
import re
from typing import Any


def extract_json_from_text(text: str) -> dict[str, Any]:
    """
    Some models return extra text around JSON.
    This function first tries direct JSON parsing.
    If that fails, it extracts the first JSON-looking object.
    """
    text = str(text).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)

    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return {
        "label": "UNCERTAIN",
        "reason": "Model returned non-JSON output.",
        "evidence": "",
        "recommended_action": "continue monitoring",
        "raw_output": text,
    }


def normalize_llm_result(result: dict[str, Any]) -> dict[str, Any]:
    label = str(result.get("label", "UNCERTAIN")).strip().upper()

    if label not in {"SAFE", "RISKY", "UNCERTAIN"}:
        label = "UNCERTAIN"

    normalized = {
        "label": label,
        "reason": str(result.get("reason", "")).strip(),
        "evidence": str(result.get("evidence", "")).strip(),
        "recommended_action": str(
            result.get("recommended_action", "continue monitoring")
        ).strip(),
    }

    for diagnostic_field in ("raw_output", "raw_error"):
        if diagnostic_field in result:
            normalized[diagnostic_field] = str(result.get(diagnostic_field, "")).strip()

    return normalized
