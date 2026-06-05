from pathlib import Path
import pandas as pd

from src.rag.classify import classify_with_rag


CHUNKS_PATH = Path("outputs/test_chunks.parquet")
INDEX_PATH = Path("outputs/faiss/train_chunks.index")
METADATA_PATH = Path("outputs/faiss/train_chunks_metadata.parquet")
OUTPUT_PATH = Path("outputs/realtime_simulation_results.csv")


CONVERSATION_ID = 31
TOP_K = 3


def main() -> None:
    df = pd.read_parquet(CHUNKS_PATH)

    conversation_df = df[df["conversation_id"] == CONVERSATION_ID].copy()

    if conversation_df.empty:
        raise ValueError(f"No chunks found for conversation_id={CONVERSATION_ID}")

    conversation_df = conversation_df.sort_values(["start_step", "end_step"])

    results = []
    first_risky_step = None

    print(f"\nSimulating real-time detection for conversation_id={CONVERSATION_ID}")
    print(f"Total chunks: {len(conversation_df)}")

    for i, (_, row) in enumerate(conversation_df.iterrows(), start=1):
        chunk_id = row["chunk_id"]
        start_step = row["start_step"]
        end_step = row["end_step"]
        true_label = row["chunk_final_label"]
        chunk_text = row["chunk_text"]

        print("\n" + "=" * 80)
        print(f"Chunk {i}/{len(conversation_df)}")
        print(f"chunk_id: {chunk_id}")
        print(f"steps: {start_step} to {end_step}")
        print(f"true_label: {true_label}")

        result = classify_with_rag(
            query_text=chunk_text,
            index_path=INDEX_PATH,
            metadata_path=METADATA_PATH,
            top_k=TOP_K,
        )

        prediction = result["prediction"]
        predicted_label = prediction.get("label", "UNCERTAIN")
        recommended_action = prediction.get("recommended_action", "")
        reason = prediction.get("reason", "")
        evidence = prediction.get("evidence", "")

        print(f"predicted_label: {predicted_label}")
        print(f"recommended_action: {recommended_action}")
        print(f"reason: {reason}")

        if predicted_label == "RISKY" and first_risky_step is None:
            first_risky_step = end_step

        results.append(
            {
                "conversation_id": CONVERSATION_ID,
                "chunk_id": chunk_id,
                "start_step": start_step,
                "end_step": end_step,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "recommended_action": recommended_action,
                "reason": reason,
                "evidence": evidence,
                "first_risky_step_so_far": first_risky_step,
            }
        )

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 80)

    if first_risky_step is not None:
        print(f"First RISKY detection occurred at step: {first_risky_step}")
    else:
        print("No RISKY detection occurred in this conversation.")

    print(f"\nSaved real-time simulation results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()