from pathlib import Path
import pandas as pd

from src.rag.classify import classify_chunks_dataframe


TEST_PATH = Path("outputs/test_chunks.parquet")
INDEX_PATH = Path("outputs/faiss/train_chunks.index")
METADATA_PATH = Path("outputs/faiss/train_chunks_metadata.parquet")

OUTPUT_DIR = Path("outputs/model_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


EXPERIMENTS = [
    {
        "experiment_name": "gemini_2_5_flash",
        "provider": "gemini",
        "model_name": "gemini-2.5-flash",
    },
    {
        "experiment_name": "gpt_4_1_mini",
        "provider": "openai",
        "model_name": "gpt-4.1-mini",
    },
    {
        "experiment_name": "claude_haiku_4_5",
        "provider": "anthropic",
        "model_name": "claude-haiku-4-5-20251001",
    },
    {
        "experiment_name": "deepseek_chat",
        "provider": "deepseek",
        "model_name": "deepseek-chat",
    },
    {
        "experiment_name": "llama_3_3_70b_instruct",
        "provider": "openrouter",
        "model_name": "meta-llama/llama-3.3-70b-instruct",
    },
    {
        "experiment_name": "qwen_plus",
        "provider": "qwen",
        "model_name": "qwen-plus",
    },
    {
        "experiment_name": "qwen3_8_max",
        "provider": "qwen",
        "model_name": "qwen3.8-max",
    },
]

def main() -> None:
    df = pd.read_parquet(TEST_PATH)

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
            top_k=3,
            max_rows=5,
            delay_seconds=10.0,
            checkpoint_path=checkpoint_path,
            provider=provider,
            llm_model_name=model_name,
        )

        results_df["experiment_name"] = experiment_name
        results_df.to_csv(output_path, index=False)

        print(f"\nSaved predictions to: {output_path}")


if __name__ == "__main__":
    main()