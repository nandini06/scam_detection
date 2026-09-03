from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PREDICTIONS_DIR = Path("outputs/model_comparison")
COMBINED_PREDICTIONS_PATH = PREDICTIONS_DIR / "all_model_predictions.csv"
SUMMARY_CSV_PATH = PREDICTIONS_DIR / "model_comparison_summary.csv"
SUMMARY_MD_PATH = PREDICTIONS_DIR / "model_comparison_summary.md"

MODEL_COSTS_PER_1M_TOKENS = {
    "gpt-4.1-mini": {"input": 0.0, "output": 0.0},
    "claude-haiku-4-5-20251001": {"input": 0.0, "output": 0.0},
    "deepseek-chat": {"input": 0.0, "output": 0.0},
    "qwen3.8-max": {"input": 0.0, "output": 0.0},
}

SUMMARY_COLUMNS = [
    "experiment_name",
    "provider",
    "llm_model_name",
    "model_family",
    "access_route",
    "top_k",
    "total_rows",
    "binary_evaluated_rows",
    "coverage",
    "accuracy",
    "full_set_accuracy",
    "precision_risky",
    "recall_risky",
    "f1_risky",
    "false_positive_rate",
    "true_negative_count",
    "false_positive_count",
    "false_negative_count",
    "true_positive_count",
    "uncertain_count",
    "uncertain_rate",
    "json_failure_count",
    "json_failure_rate",
    "api_error_count",
    "api_error_rate",
    "avg_latency_seconds",
    "min_latency_seconds",
    "max_latency_seconds",
    "median_latency_seconds",
    "total_runtime_seconds",
    "first_request_start_timestamp",
    "last_request_end_timestamp",
    "avg_input_prompt_chars",
    "avg_output_chars",
    "avg_retrieved_similarity_score",
    "estimated_input_tokens",
    "estimated_output_tokens",
    "estimated_total_tokens",
    "estimated_total_cost_usd",
    "recommended_no_intervention_count",
    "recommended_continue_monitoring_count",
    "recommended_warn_user_count",
    "recommended_warn_user_trusted_contact_count",
    "notes",
]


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


def text_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series("", index=df.index, dtype="object")

    return df[column].fillna("").astype(str).str.strip()


def numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(0.0, index=df.index, dtype="float64")

    return pd.to_numeric(df[column], errors="coerce").fillna(0.0)


def first_text(df: pd.DataFrame, column: str) -> str:
    values = text_series(df, column)
    values = values[values.ne("")]
    return values.iloc[0] if not values.empty else ""


def load_predictions() -> pd.DataFrame:
    if COMBINED_PREDICTIONS_PATH.exists():
        return pd.read_csv(COMBINED_PREDICTIONS_PATH)

    prediction_paths = sorted(PREDICTIONS_DIR.glob("predictions_*.csv"))
    if not prediction_paths:
        raise FileNotFoundError(
            "No model-comparison predictions found. Run python compare_models.py first."
        )

    return pd.concat(
        [pd.read_csv(path) for path in prediction_paths],
        ignore_index=True,
    )


def summarize_experiment(
    experiment_name: str,
    group: pd.DataFrame,
) -> dict[str, Any]:
    group = group.copy()
    total_rows = len(group)
    group["true_mapped"] = text_series(group, "true_label").apply(map_true_label)
    group["pred_mapped"] = text_series(group, "predicted_label").apply(
        map_predicted_label
    )

    binary_df = group[
        group["true_mapped"].isin({"SAFE", "RISKY"})
        & group["pred_mapped"].isin({"SAFE", "RISKY"})
    ]

    if binary_df.empty:
        accuracy = precision = recall = f1 = 0.0
        tn = fp = fn = tp = 0
    else:
        y_true = binary_df["true_mapped"]
        y_pred = binary_df["pred_mapped"]
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(
            y_true,
            y_pred,
            pos_label="RISKY",
            zero_division=0,
        )
        recall = recall_score(
            y_true,
            y_pred,
            pos_label="RISKY",
            zero_division=0,
        )
        f1 = f1_score(
            y_true,
            y_pred,
            pos_label="RISKY",
            zero_division=0,
        )
        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=["SAFE", "RISKY"],
        )
        tn, fp, fn, tp = (int(value) for value in cm.ravel())

    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    coverage = len(binary_df) / total_rows if total_rows else 0.0
    full_set_accuracy = (tn + tp) / total_rows if total_rows else 0.0
    uncertain_count = int(group["pred_mapped"].eq("UNCERTAIN").sum())
    uncertain_rate = uncertain_count / total_rows if total_rows else 0.0

    raw_errors = text_series(group, "raw_error")
    api_error_count = int(raw_errors.ne("").sum())
    api_error_rate = api_error_count / total_rows if total_rows else 0.0

    reasons = text_series(group, "reason")
    raw_outputs = text_series(group, "raw_output")
    json_failure_count = int(
        (
            reasons.str.contains("non-JSON", case=False, na=False) | raw_outputs.ne("")
        ).sum()
    )
    json_failure_rate = json_failure_count / total_rows if total_rows else 0.0

    latencies = numeric_series(group, "latency_seconds")
    start_timestamps = text_series(group, "request_start_timestamp")
    start_timestamps = start_timestamps[start_timestamps.ne("")]
    end_timestamps = text_series(group, "request_end_timestamp")
    end_timestamps = end_timestamps[end_timestamps.ne("")]

    no_intervention = 0
    continue_monitoring = 0
    warn_user = 0
    trusted_contact = 0
    for action in text_series(group, "recommended_action").str.lower():
        if "trusted contact" in action:
            trusted_contact += 1
        elif "warn user" in action:
            warn_user += 1
        elif "continue monitoring" in action:
            continue_monitoring += 1
        elif "no intervention" in action:
            no_intervention += 1

    notes = []
    if api_error_count > 0:
        notes.append("API errors observed; inspect raw_error.")
    if uncertain_rate > 0.5:
        notes.append("High uncertain rate.")
    if coverage < 1.0:
        notes.append(
            "Selective metrics exclude UNCERTAIN predictions; inspect coverage."
        )

    top_k_values = numeric_series(group, "top_k")
    top_k = top_k_values.iloc[0] if not top_k_values.empty else 0
    if float(top_k).is_integer():
        top_k = int(top_k)

    return {
        "experiment_name": str(experiment_name),
        "provider": first_text(group, "provider"),
        "llm_model_name": first_text(group, "llm_model_name"),
        "model_family": first_text(group, "model_family"),
        "access_route": first_text(group, "access_route"),
        "top_k": top_k,
        "total_rows": total_rows,
        "binary_evaluated_rows": len(binary_df),
        "coverage": coverage,
        "accuracy": float(accuracy),
        "full_set_accuracy": full_set_accuracy,
        "precision_risky": float(precision),
        "recall_risky": float(recall),
        "f1_risky": float(f1),
        "false_positive_rate": float(false_positive_rate),
        "true_negative_count": tn,
        "false_positive_count": fp,
        "false_negative_count": fn,
        "true_positive_count": tp,
        "uncertain_count": uncertain_count,
        "uncertain_rate": uncertain_rate,
        "json_failure_count": json_failure_count,
        "json_failure_rate": json_failure_rate,
        "api_error_count": api_error_count,
        "api_error_rate": api_error_rate,
        "avg_latency_seconds": float(latencies.mean()) if total_rows else 0.0,
        "min_latency_seconds": float(latencies.min()) if total_rows else 0.0,
        "max_latency_seconds": float(latencies.max()) if total_rows else 0.0,
        "median_latency_seconds": (float(latencies.median()) if total_rows else 0.0),
        "total_runtime_seconds": float(latencies.sum()),
        "first_request_start_timestamp": (
            start_timestamps.min() if not start_timestamps.empty else ""
        ),
        "last_request_end_timestamp": (
            end_timestamps.max() if not end_timestamps.empty else ""
        ),
        "avg_input_prompt_chars": float(
            numeric_series(group, "prompt_char_length").mean()
        ),
        "avg_output_chars": float(numeric_series(group, "output_char_length").mean()),
        "avg_retrieved_similarity_score": float(
            numeric_series(group, "avg_retrieved_similarity_score").mean()
        ),
        "estimated_input_tokens": int(
            numeric_series(group, "estimated_input_tokens").sum()
        ),
        "estimated_output_tokens": int(
            numeric_series(group, "estimated_output_tokens").sum()
        ),
        "estimated_total_tokens": int(
            numeric_series(group, "estimated_total_tokens").sum()
        ),
        "estimated_total_cost_usd": float(
            numeric_series(group, "estimated_cost_usd").sum()
        ),
        "recommended_no_intervention_count": no_intervention,
        "recommended_continue_monitoring_count": continue_monitoring,
        "recommended_warn_user_count": warn_user,
        "recommended_warn_user_trusted_contact_count": trusted_contact,
        "notes": " ".join(notes),
    }


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    def format_value(value: Any) -> str:
        if isinstance(value, float):
            value = f"{value:.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    header = "| " + " | ".join(df.columns) + " |"
    separator = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = [
        "| " + " | ".join(format_value(value) for value in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def build_paper_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    paper_df = summary_df[
        [
            "model_family",
            "provider",
            "top_k",
            "total_rows",
            "coverage",
            "accuracy",
            "full_set_accuracy",
            "precision_risky",
            "recall_risky",
            "f1_risky",
            "false_positive_rate",
            "false_negative_count",
            "uncertain_rate",
            "avg_latency_seconds",
            "api_error_rate",
        ]
    ].copy()
    paper_df.columns = [
        "Model",
        "Provider",
        "Top-k",
        "Total Rows",
        "Coverage",
        "Selective Accuracy",
        "Full-set Accuracy",
        "Precision/RISKY",
        "Recall/RISKY",
        "F1/RISKY",
        "FPR",
        "False Negatives",
        "UNCERTAIN Rate",
        "Avg Latency (s)",
        "API Error Rate",
    ]
    return paper_df


def main() -> None:
    predictions_df = load_predictions()
    if "experiment_name" not in predictions_df.columns:
        raise ValueError(
            "Predictions are missing experiment_name. "
            "Run python compare_models.py to regenerate them."
        )

    summaries = [
        summarize_experiment(str(experiment_name), group)
        for experiment_name, group in predictions_df.groupby(
            "experiment_name",
            sort=False,
            dropna=False,
        )
    ]
    summary_df = pd.DataFrame(summaries, columns=SUMMARY_COLUMNS)

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(SUMMARY_CSV_PATH, index=False)

    paper_df = build_paper_table(summary_df)
    markdown_table = dataframe_to_markdown(paper_df)
    SUMMARY_MD_PATH.write_text(markdown_table + "\n", encoding="utf-8")

    print("\nMODEL COMPARISON SUMMARY\n")
    print(paper_df.to_string(index=False))
    print(f"\nSaved summary CSV to: {SUMMARY_CSV_PATH}")
    print(f"Saved summary Markdown to: {SUMMARY_MD_PATH}")


if __name__ == "__main__":
    main()
