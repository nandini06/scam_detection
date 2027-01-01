from pathlib import Path

import pandas as pd

from src.rag.classify import classify_chunks_dataframe


TEST_PATH = Path("outputs/test_chunks.parquet")
INDEX_PATH = Path("outputs/faiss/train_chunks.index")
METADATA_PATH = Path("outputs/faiss/train_chunks_metadata.parquet")

OUTPUT_DIR = Path("outputs/model_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 3
MAX_ROWS = None
DELAY_SECONDS = 3.0

EXPERIMENTS = [
    {
        "experiment_name": "gpt_4_1_mini",
        "provider": "openai",
        "model_name": "gpt-4.1-mini",
        "model_family": "OpenAI GPT",
        "access_route": "OpenAI API",
    },
    {
        "experiment_name": "claude_haiku_4_5",
        "provider": "anthropic",
        "model_name": "claude-haiku-4-5-20251001",
        "model_family": "Anthropic Claude",
        "access_route": "Anthropic API",
    },
    {
        "experiment_name": "deepseek_chat",
        "provider": "deepseek",
        "model_name": "deepseek-chat",
        "model_family": "DeepSeek",
        "access_route": "DeepSeek API",
    },
    {
        "experiment_name": "qwen3_8_max",
        "provider": "qwen",
        "model_name": "qwen3.8-max",
        "model_family": "Qwen",
        "access_route": "Qwen Token Plan API",
    },
]


def main() -> None:
    df = pd.read_parquet(TEST_PATH)
    all_results = []

    for experiment in EXPERIMENTS:
        experiment_name = experiment["experiment_name"]
        provider = experiment["provider"]
        model_name = experiment["model_name"]

        output_path = OUTPUT_DIR / f"predictions_{experiment_name}.csv"
        checkpoint_path = OUTPUT_DIR / f"checkpoint_{experiment_name}.csv"

        print("\n" + "=" * 100)
        print(f"Running experiment: {experiment_name}")
        print(f"Provider: {provider}")
        print(f"Model: {model_name}")
        print("=" * 100)

        results_df = classify_chunks_dataframe(
            df=df,
            index_path=INDEX_PATH,
            metadata_path=METADATA_PATH,
            text_column="chunk_text",
            top_k=TOP_K,
            max_rows=MAX_ROWS,
            delay_seconds=DELAY_SECONDS,
            checkpoint_path=checkpoint_path,
            provider=provider,
            llm_model_name=model_name,
            experiment_name=experiment_name,
            model_family=experiment["model_family"],
            access_route=experiment["access_route"],
        )

        results_df.to_csv(output_path, index=False)
        all_results.append(results_df)

        print(f"\nSaved predictions to: {output_path}")

    if all_results:
        combined_df = pd.concat(all_results, ignore_index=True)
        combined_path = OUTPUT_DIR / "all_model_predictions.csv"
        combined_df.to_csv(combined_path, index=False)
        print(f"\nSaved combined predictions to: {combined_path}")


if __name__ == "__main__":
    main()
