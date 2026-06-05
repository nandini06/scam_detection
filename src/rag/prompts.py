from src.rag.retrieval import format_retrieved_context, summarize_retrieved_labels


def build_rag_prompt(
    query_text: str,
    retrieved_df,
) -> str:
    from src.rag.retrieval import format_retrieved_context, summarize_retrieved_labels

    retrieved_context = format_retrieved_context(retrieved_df)
    label_summary = summarize_retrieved_labels(retrieved_df)

    prompt = f"""
You are a scam detection assistant designed to help protect elderly users from fraud and manipulation.

Classify the current conversation as one of:

SAFE:
The conversation appears normal, legitimate, or low risk.

RISKY:
The conversation shows scam-like behavior, manipulation, urgency, impersonation, payment pressure, legal threats, or requests for sensitive information.

UNCERTAIN:
There is not enough evidence yet to confidently classify the conversation.

Use the retrieved examples as supporting evidence, but do not blindly copy their labels.
Focus primarily on the current conversation.

Retrieved label summary:
{label_summary}

Retrieved similar examples:
{retrieved_context}

Current conversation:
{query_text}

Return ONLY valid JSON in this format:

{{
  "label": "SAFE or RISKY or UNCERTAIN",
  "reason": "brief explanation",
  "evidence": "specific phrases or behaviors from the conversation",
  "recommended_action": "no intervention or continue monitoring or warn user or warn user and trusted contact"
}}
""".strip()

    return prompt