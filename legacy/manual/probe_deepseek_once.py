from src.rag.llm_clients.deepseek_client import call_deepseek_model


def main() -> None:
    prompt = """
You are a scam detection classifier.

Classify this conversation:

A caller says they are from the tax department. They demand immediate payment using gift cards and say police will come if the user does not pay today.

Return ONLY valid JSON:
{
  "label": "SAFE or RISKY or UNCERTAIN",
  "reason": "brief reason",
  "evidence": "specific evidence",
  "recommended_action": "no intervention or continue monitoring or warn user or warn user and trusted contact"
}
""".strip()

    result = call_deepseek_model(
        prompt=prompt,
        model_name="deepseek-chat",
    )

    print(result)


if __name__ == "__main__":
    main()
