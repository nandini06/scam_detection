import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from src.rag.llm_clients.json_utils import (
    extract_json_from_text,
    normalize_llm_result,
)


load_dotenv()


QWEN_BASE_URLS = [
    "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
]


def get_qwen_api_key() -> str:
    api_key = os.getenv("QWEN_API_KEY") 

    if not api_key:
        raise ValueError("QWEN_API_KEY not found in .env file.")

    if api_key.strip() in {
        "your_qwen_api_key_here",
        "your_api_key_here",
        "placeholder",
        "",
    }:
        raise ValueError("Qwen API key is still a placeholder. Add your real key.")

    return api_key.strip()


def call_qwen_model(
    prompt: str,
    model_name: str = "qwen3.8-max",
) -> dict[str, Any]:
    api_key = get_qwen_api_key()
    errors = []

    for base_url in QWEN_BASE_URLS:
        try:
            print(f"Trying Qwen base_url: {base_url}")

            client = OpenAI(
                api_key=api_key,
                base_url=base_url,
            )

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
            errors.append(f"{base_url} -> {str(e)}")

    return {
        "label": "UNCERTAIN",
        "reason": f"Qwen API call failed for model '{model_name}' on all known base URLs.",
        "evidence": "",
        "recommended_action": "continue monitoring",
        "raw_error": "\n\n".join(errors),
    }