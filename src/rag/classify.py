import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.rag.llm_clients.model_router import call_model
from src.rag.retrieval import retrieve_similar_chunks
from src.rag.prompts import build_rag_prompt


load_dotenv()

DEFAULT_LLM_MODEL = "gemini-2.5-flash-lite"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_llm_result(result: dict[str, Any]) -> dict[str, Any]:
    label = str(result.get("label", "UNCERTAIN")).strip().upper()

    if label not in {"SAFE", "RISKY", "UNCERTAIN"}:
        label = "UNCERTAIN"

    return {
        "label": label,
        "reason": str(result.get("reason", "")).strip(),
        "evidence": str(result.get("evidence", "")).strip(),
        "recommended_action": str(
            result.get("recommended_action", "continue monitoring")
        ).strip(),
    }

def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY not found. Add it to your .env file.")

    return genai.Client(api_key=api_key)


def call_llm_classifier(
    prompt: str,
    model_name: str = DEFAULT_LLM_MODEL,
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
    except Exception as e:
        error_text = str(e)

        if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
            return {
                "label": "UNCERTAIN",
                "reason": "Gemini quota or rate limit exhausted.",
                "evidence": "",
                "recommended_action": "continue monitoring",
                "raw_error": error_text,
            }

        return {
            "label": "UNCERTAIN",
            "reason": "Gemini API call failed.",
            "evidence": "",
            "recommended_action": "continue monitoring",
            "raw_error": error_text,
        }

    content = response.text

    try:
        return normalize_llm_result(json.loads(content))
    except json.JSONDecodeError:
        return {
            "label": "UNCERTAIN",
            "reason": "Model returned non-JSON output.",
            "evidence": "",
            "recommended_action": "continue monitoring",
            "raw_output": content,
        }

def classify_with_rag(
    query_text: str,
    index_path: Path,
    metadata_path: Path,
    top_k: int = 3,
    embedding_model_name: str = "all-MiniLM-L6-v2",
    provider: str = "gemini",
    llm_model_name: str = "gemini-2.5-flash",
) -> dict[str, Any]:
    retrieved_df = retrieve_similar_chunks(
        query_text=query_text,
        index_path=index_path,
        metadata_path=metadata_path,
        top_k=top_k,
        model_name=embedding_model_name,
    )

    prompt = build_rag_prompt(
        query_text=query_text,
        retrieved_df=retrieved_df,
    )

    request_start_timestamp = utc_now_iso()
    request_start_perf = time.perf_counter()

    llm_result = call_model(
        prompt=prompt,
        provider=provider,
        model_name=llm_model_name,
    )

    request_end_perf = time.perf_counter()
    request_end_timestamp = utc_now_iso()
    latency_seconds = request_end_perf - request_start_perf

    retrieved_chunk_ids = []
    retrieved_labels = []
    retrieved_similarity_scores = []

    if not retrieved_df.empty:
        if "chunk_id" in retrieved_df.columns:
            retrieved_chunk_ids = retrieved_df["chunk_id"].astype(str).tolist()

        if "chunk_final_label" in retrieved_df.columns:
            retrieved_labels = (
                retrieved_df["chunk_final_label"].astype(str).tolist()
            )

        if "similarity_score" in retrieved_df.columns:
            retrieved_similarity_scores = [
                float(x) for x in retrieved_df["similarity_score"].tolist()
            ]

    avg_retrieved_similarity_score = (
        sum(retrieved_similarity_scores) / len(retrieved_similarity_scores)
        if retrieved_similarity_scores
        else 0.0
    )

    return {
        "query_text": query_text,
        "prediction": llm_result,
        "retrieved_chunks": retrieved_df.to_dict(orient="records"),
        "prompt": prompt,
        "provider": provider,
        "llm_model_name": llm_model_name,
        "request_start_timestamp": request_start_timestamp,
        "request_end_timestamp": request_end_timestamp,
        "latency_seconds": latency_seconds,
        "top_k": top_k,
        "retrieved_chunk_ids": retrieved_chunk_ids,
        "retrieved_labels": retrieved_labels,
        "retrieved_similarity_scores": retrieved_similarity_scores,
        "avg_retrieved_similarity_score": avg_retrieved_similarity_score,
        "prompt_char_length": len(prompt),
    }

def classify_chunks_dataframe(
    df: pd.DataFrame,
    index_path: Path,
    metadata_path: Path,
    text_column: str = "chunk_text",
    top_k: int = 3,
    max_rows: int | None = None,
    delay_seconds: float = 10.0,
    checkpoint_path: Path | None = None,
    provider: str = "gemini",
    llm_model_name: str = "gemini-2.5-flash",
    experiment_name: str = "",
    model_family: str = "",
    access_route: str = "",
) -> pd.DataFrame:
    if text_column not in df.columns:
        raise ValueError(f"Missing text column: {text_column}")

    work_df = df.copy()

    if max_rows is not None:
        work_df = work_df.head(max_rows).copy()

    existing_results = []
    completed_keys = set()

    if checkpoint_path is not None and checkpoint_path.exists():
        checkpoint_df = pd.read_csv(checkpoint_path)
        existing_results = checkpoint_df.to_dict(orient="records")

        required_key_cols = {"chunk_id", "provider", "llm_model_name"}
        if required_key_cols.issubset(set(checkpoint_df.columns)):
            completed_keys = set(
                zip(
                    checkpoint_df["chunk_id"].astype(str),
                    checkpoint_df["provider"].astype(str),
                    checkpoint_df["llm_model_name"].astype(str),
                )
            )
        elif "chunk_id" in checkpoint_df.columns:
            completed_keys = set(
                (str(chunk_id), provider, llm_model_name)
                for chunk_id in checkpoint_df["chunk_id"].astype(str)
            )

        print(f"Loaded checkpoint with {len(completed_keys)} completed rows.")

    results = existing_results

    for i, (_, row) in enumerate(work_df.iterrows(), start=1):
        chunk_id = str(row.get("chunk_id", ""))
        row_key = (chunk_id, provider, llm_model_name)

        if row_key in completed_keys:
            print(f"Skipping already completed row: {row_key}")
            continue

        query_text = str(row[text_column])

        print(f"\nClassifying row {i}/{len(work_df)} | chunk_id={chunk_id}")

        output = classify_with_rag(
            query_text=query_text,
            index_path=index_path,
            metadata_path=metadata_path,
            top_k=top_k,
            provider=provider,
            llm_model_name=llm_model_name,
        )

        prediction = output["prediction"]
        prompt_char_length = int(output.get("prompt_char_length", 0))
        output_char_length = len(str(prediction))
        estimated_input_tokens = round(prompt_char_length / 4)
        estimated_output_tokens = round(output_char_length / 4)
        estimated_total_tokens = (
            estimated_input_tokens + estimated_output_tokens
        )

        result_row = {
            "experiment_name": experiment_name,
            "provider": provider,
            "llm_model_name": llm_model_name,
            "model_family": model_family,
            "access_route": access_route,
            "chunk_id": row.get("chunk_id", ""),
            "conversation_id": row.get("conversation_id", ""),
            "true_label": row.get("chunk_final_label", ""),
            "predicted_label": prediction.get("label", ""),
            "recommended_action": prediction.get("recommended_action", ""),
            "reason": prediction.get("reason", ""),
            "evidence": prediction.get("evidence", ""),
            "raw_output": prediction.get("raw_output", ""),
            "raw_error": prediction.get("raw_error", ""),
            "query_text": query_text,
            "request_start_timestamp": output.get(
                "request_start_timestamp", ""
            ),
            "request_end_timestamp": output.get("request_end_timestamp", ""),
            "latency_seconds": output.get("latency_seconds", 0.0),
            "top_k": output.get("top_k", top_k),
            "retrieved_chunk_ids": "|".join(
                output.get("retrieved_chunk_ids", [])
            ),
            "retrieved_labels": "|".join(
                output.get("retrieved_labels", [])
            ),
            "retrieved_similarity_scores": "|".join(
                str(x)
                for x in output.get("retrieved_similarity_scores", [])
            ),
            "avg_retrieved_similarity_score": output.get(
                "avg_retrieved_similarity_score", 0.0
            ),
            "prompt_char_length": prompt_char_length,
            "output_char_length": output_char_length,
            "estimated_input_tokens": estimated_input_tokens,
            "estimated_output_tokens": estimated_output_tokens,
            "estimated_total_tokens": estimated_total_tokens,
            "estimated_cost_usd": 0.0,
        }

        results.append(result_row)

        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(results).to_csv(checkpoint_path, index=False)
            print(f"Checkpoint saved to: {checkpoint_path}")

        if delay_seconds > 0:
            print(f"Sleeping for {delay_seconds} seconds...")
            time.sleep(delay_seconds)

    return pd.DataFrame(results)
