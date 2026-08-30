import json
import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.rag.llm_clients.json_utils import (
    extract_json_from_text,
    normalize_llm_result,
)


load_dotenv()


def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env file.")

    return genai.Client(api_key=api_key)


def call_gemini_model(
    prompt: str,
    model_name: str = "gemini-2.5-flash",
) -> dict[str, Any]:
    client = get_gemini_client()

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
            ),
        )

        content = response.text

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            parsed = extract_json_from_text(content)

        return normalize_llm_result(parsed)

    except Exception as e:
        return {
            "label": "UNCERTAIN",
            "reason": f"Gemini API call failed for model '{model_name}'.",
            "evidence": "",
            "recommended_action": "continue monitoring",
            "raw_error": str(e),
        }