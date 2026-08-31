import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from src.rag.llm_clients.json_utils import (
    extract_json_from_text,
    normalize_llm_result,
)


load_dotenv()


def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in .env file.")

    if api_key.strip() in {
        "your_openai_api_key_here",
        "your_api_key_here",
        "placeholder",
        "",
    }:
        raise ValueError("OPENAI_API_KEY is still a placeholder. Add your real OpenAI key.")

    return OpenAI(api_key=api_key.strip())


def call_openai_model(
    prompt: str,
    model_name: str = "gpt-4.1-mini",
) -> dict[str, Any]:
    client = get_openai_client()

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise scam detection classifier. "
                        "Return only a single valid JSON object. "
                        "Do not include markdown, explanations, or code fences."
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
            "reason": f"OpenAI API call failed for model '{model_name}'.",
            "evidence": "",
            "recommended_action": "continue monitoring",
            "raw_error": str(e),
        }
