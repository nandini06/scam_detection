from pathlib import Path

import pandas as pd


PREDICTIONS_PATH = Path(
    "outputs/model_comparison/all_model_predictions.csv"
)


def text_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series("", index=df.index, dtype="object")

    return df[column].fillna("").astype(str).str.strip()


def main() -> None:
    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"{PREDICTIONS_PATH} does not exist. "
            "Run python compare_models.py first."
        )

    df = pd.read_csv(PREDICTIONS_PATH)
    if "experiment_name" not in df.columns:
        raise ValueError(
            "Predictions are missing experiment_name. "
            "Run python compare_models.py first."
        )

    for experiment_name, group in df.groupby(
        "experiment_name",
        sort=False,
        dropna=False,
    ):
        predicted_labels = text_series(group, "predicted_label")
        true_labels = text_series(group, "true_label")
        recommended_actions = text_series(group, "recommended_action")
        raw_errors = text_series(group, "raw_error")

        print("\n" + "=" * 100)
        print(f"Experiment: {experiment_name}")
        print("=" * 100)

        print("\n1. Predicted-label counts")
        print(predicted_labels.value_counts(dropna=False).to_string())

        print("\n2. True label vs predicted label")
        print(
            pd.crosstab(
                true_labels,
                predicted_labels,
                rownames=["true_label"],
                colnames=["predicted_label"],
                dropna=False,
            ).to_string()
        )

        print("\n3. Recommended-action counts")
        print(recommended_actions.value_counts(dropna=False).to_string())

        api_errors = raw_errors[raw_errors.ne("")]
        uncertain_count = int(
            predicted_labels.str.upper().eq("UNCERTAIN").sum()
        )

        print(f"\n4. API error rows: {len(api_errors)}")
        print(f"5. UNCERTAIN rows: {uncertain_count}")

        print("\n6. First 3 raw errors")
        if api_errors.empty:
            print("None")
        else:
            for index, error in enumerate(api_errors.head(3), start=1):
                print(f"{index}. {error}")


if __name__ == "__main__":
    main()
