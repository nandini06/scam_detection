from pathlib import Path

from src.rag.classify import classify_with_rag


INDEX_PATH = Path("outputs/faiss/train_chunks.index")
METADATA_PATH = Path("outputs/faiss/train_chunks_metadata.parquet")


def main() -> None:
    query_text = """
The caller says they are from the tax department and that immediate payment is required
to avoid legal action. They refuse to provide official written documentation.
""".strip()

    result = classify_with_rag(
        query_text=query_text,
        index_path=INDEX_PATH,
        metadata_path=METADATA_PATH,
        top_k=3,
        provider="anthropic",
        llm_model_name="claude-haiku-4-5-20251001",
    )

    print("\n===== FINAL CLASSIFICATION =====")
    print(result["prediction"])

    print("\n===== RETRIEVED CHUNKS =====")
    for item in result["retrieved_chunks"]:
        print(
            item["retrieval_rank"],
            item["similarity_score"],
            item["chunk_id"],
            item["chunk_final_label"],
        )


if __name__ == "__main__":
    main()