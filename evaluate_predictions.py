from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PREDICTIONS_PATH = Path("outputs/rag_test_predictions.csv")
OUTPUT_METRICS_PATH = Path("outputs/rag_evaluation_metrics.txt")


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


def main() -> None:
    df = pd.read_csv(PREDICTIONS_PATH)

    df["true_mapped"] = df["true_label"].apply(map_true_label)
    df["pred_mapped"] = df["predicted_label"].apply(map_predicted_label)

    # Selective metrics evaluate only rows where the model made a binary choice.
    binary_df = df[
        df["true_mapped"].isin(["SAFE", "RISKY"])
        & df["pred_mapped"].isin(["SAFE", "RISKY"])
    ].copy()

    y_true = binary_df["true_mapped"]
    y_pred = binary_df["pred_mapped"]

    accuracy = accuracy_score(y_true, y_pred) if len(binary_df) else 0.0
    precision = (
        precision_score(y_true, y_pred, pos_label="RISKY", zero_division=0)
        if len(binary_df)
        else 0.0
    )
    recall = (
        recall_score(y_true, y_pred, pos_label="RISKY", zero_division=0)
        if len(binary_df)
        else 0.0
    )
    f1 = (
        f1_score(y_true, y_pred, pos_label="RISKY", zero_division=0)
        if len(binary_df)
        else 0.0
    )

    labels = ["SAFE", "RISKY"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    tn = cm[0][0]
    fp = cm[0][1]
    fn = cm[1][0]
    tp = cm[1][1]

    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    coverage = len(binary_df) / len(df) if len(df) else 0.0
    full_set_accuracy = (tn + tp) / len(df) if len(df) else 0.0

    report = classification_report(y_true, y_pred, labels=labels, zero_division=0)

    output = f"""
RAG Scam Detection Evaluation

Total predictions: {len(df)}
Binary evaluated rows: {len(binary_df)}
Coverage: {coverage:.4f}

Selective Accuracy: {accuracy:.4f}
Full-set Accuracy: {full_set_accuracy:.4f}
Precision/RISKY: {precision:.4f}
Recall/RISKY: {recall:.4f}
F1/RISKY: {f1:.4f}
False Positive Rate: {false_positive_rate:.4f}

Confusion Matrix
Rows = True labels, Columns = Predicted labels
Labels: {labels}

{cm}

TN: {tn}
FP: {fp}
FN: {fn}
TP: {tp}

Classification Report:

{report}
""".strip()

    print(output)

    OUTPUT_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_METRICS_PATH.write_text(output, encoding="utf-8")

    print(f"\nSaved metrics to: {OUTPUT_METRICS_PATH}")


if __name__ == "__main__":
    main()
