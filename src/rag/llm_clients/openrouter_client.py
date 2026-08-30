import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from src.rag.llm_clients.json_utils import (
    extract_json_from_text,
    normalize_llm_result,
)


load_dotenv()


def get_openrouter_client() -> OpenAI:
    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not found in .env file.")

    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


def call_openrouter_model(
    prompt: str,
    model_name: str,
) -> dict[str, Any]:
    client = get_openrouter_client()

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise scam detection classifier. "
                        "Return only valid JSON."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=0,
            max_tokens=400,
        )

        content = response.choices[0].message.content
        parsed = extract_json_from_text(content)
        return normalize_llm_result(parsed)

    except Exception as e:
        return {
            "label": "UNCERTAIN",
            "reason": f"OpenRouter API call failed for model '{model_name}'.",
            "evidence": "",
            "recommended_action": "continue monitoring",
            "raw_error": str(e),
        }