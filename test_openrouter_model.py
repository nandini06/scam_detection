from pathlib import Path
import pandas as pd

from src.rag.classify import classify_chunks_dataframe


TEST_PATH = Path("outputs/test_chunks.parquet")
INDEX_PATH = Path("outputs/faiss/train_chunks.index")
METADATA_PATH = Path("outputs/faiss/train_chunks_metadata.parquet")

OUTPUT_PATH = Path("outputs/openrouter_test_predictions.csv")
CHECKPOINT_PATH = Path("outputs/openrouter_test_checkpoint.csv")


def main() -> None:
    df = pd.read_parquet(TEST_PATH)

    results_df = classify_chunks_dataframe(
        df=df,
        index_path=INDEX_PATH,
        metadata_path=METADATA_PATH,
        text_column="chunk_text",
        top_k=3,
        max_rows=5,
        delay_seconds=10.0,
        checkpoint_path=CHECKPOINT_PATH,
        provider="openrouter",
        llm_model_name="openrouter/free",
    )

    results_df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nSaved predictions to: {OUTPUT_PATH}")
    print(
        results_df[
            [
                "chunk_id",
                "true_label",
                "predicted_label",
                "provider",
                "llm_model_name",
                "recommended_action",
            ]
        ]
    )


if __name__ == "__main__":
    main()