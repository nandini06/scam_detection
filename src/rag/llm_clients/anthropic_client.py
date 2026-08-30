import os
from typing import Any

import anthropic
from dotenv import load_dotenv

from src.rag.llm_clients.json_utils import (
    extract_json_from_text,
    normalize_llm_result,
)


load_dotenv()


def get_anthropic_client() -> anthropic.Anthropic:
    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not found in .env file.")

    return anthropic.Anthropic(api_key=api_key)


def call_anthropic_model(
    prompt: str,
    model_name: str = "claude-haiku-4-5-20251001",
) -> dict[str, Any]:
    client = get_anthropic_client()

    try:
        response = client.messages.create(
            model=model_name,
            max_tokens=400,
            temperature=0,
            system=(
                "You are a precise scam detection classifier. "
                "Return only valid JSON."
            ),
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        content = response.content[0].text
        parsed = extract_json_from_text(content)
        return normalize_llm_result(parsed)

    except Exception as e:
        return {
            "label": "UNCERTAIN",
            "reason": f"Anthropic API call failed for model '{model_name}'.",
            "evidence": "",
            "recommended_action": "continue monitoring",
            "raw_error": str(e),
        }