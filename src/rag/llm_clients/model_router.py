from typing import Any

from src.rag.llm_clients.gemini_client import call_gemini_model
from src.rag.llm_clients.openrouter_client import call_openrouter_model
from src.rag.llm_clients.openai_client import call_openai_model
from src.rag.llm_clients.anthropic_client import call_anthropic_model
from src.rag.llm_clients.deepseek_client import call_deepseek_model
from src.rag.llm_clients.qwen_client import call_qwen_model


def call_model(
    prompt: str,
    provider: str,
    model_name: str,
) -> dict[str, Any]:
    provider = provider.strip().lower()

    if provider == "gemini":
        return call_gemini_model(prompt=prompt, model_name=model_name)

    if provider == "openai":
        return call_openai_model(prompt=prompt, model_name=model_name)

    if provider == "anthropic":
        return call_anthropic_model(prompt=prompt, model_name=model_name)

    if provider == "deepseek":
        return call_deepseek_model(prompt=prompt, model_name=model_name)

    if provider == "qwen":
        return call_qwen_model(prompt=prompt, model_name=model_name)

    if provider == "openrouter":
        return call_openrouter_model(prompt=prompt, model_name=model_name)

    return {
        "label": "UNCERTAIN",
        "reason": f"Unsupported provider: {provider}",
        "evidence": "",
        "recommended_action": "continue monitoring",
    }