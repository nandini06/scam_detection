from pathlib import Path
import pandas as pd


PREDICTIONS_PATH = Path("outputs/rag_test_predictions.csv")
ERRORS_OUTPUT_PATH = Path("outputs/rag_error_analysis.csv")
SUMMARY_OUTPUT_PATH = Path("outputs/rag_error_summary.txt")


def map_true_label(label: str) -> str:
    label = str(label).strip().lower()

    if label == "safe":
        return "SAFE"

    if label in {"scam", "risky", "suspicious"}:
        return "RISKY"

    return "UNCERTAIN"


def map_predicted_label(label: str) -> str:
    label = str(label).strip().upper()

    if label in {"SAFE", "RISKY", "UNCERTAIN"}:
        return label

    return "UNCERTAIN"


def classify_error_type(row) -> str:
    true_label = row["true_mapped"]
    pred_label = row["pred_mapped"]

    if true_label == pred_label:
        return "CORRECT"

    if true_label == "SAFE" and pred_label == "RISKY":
        return "FALSE_POSITIVE"

    if true_label == "RISKY" and pred_label == "SAFE":
        return "FALSE_NEGATIVE"

    if pred_label == "UNCERTAIN":
        return "UNCERTAIN_PREDICTION"

    return "OTHER_MISMATCH"


def main() -> None:
    df = pd.read_csv(PREDICTIONS_PATH)

    df["true_mapped"] = df["true_label"].apply(map_true_label)
    df["pred_mapped"] = df["predicted_label"].apply(map_predicted_label)
    df["error_type"] = df.apply(classify_error_type, axis=1)

    error_df = df[df["error_type"] != "CORRECT"].copy()

    ERRORS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    error_df.to_csv(ERRORS_OUTPUT_PATH, index=False)

    summary = df["error_type"].value_counts().to_string()

    output = f"""
RAG Error Analysis Summary

Total predictions: {len(df)}

Error type counts:
{summary}

Saved detailed error rows to:
{ERRORS_OUTPUT_PATH}
""".strip()

    print(output)

    SUMMARY_OUTPUT_PATH.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()