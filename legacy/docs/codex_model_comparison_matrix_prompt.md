# Codex Task: Build Final 4-Model Comparison Matrix for RAG Scam Detection

You are working inside this repository:

```text
https://github.com/nandini06/scam_detection
```

Local project root:

```text
D:\Paper\Paper 1\scam-rag
```

This is an existing Python RAG-based scam detection pipeline. Do **not** rewrite the whole project. Only implement the comparison-matrix functionality described below.

The project already has:

```text
src/rag/classify.py
src/rag/retrieval.py
src/rag/prompts.py
src/rag/llm_clients/model_router.py
src/rag/llm_clients/openai_client.py
src/rag/llm_clients/anthropic_client.py
src/rag/llm_clients/deepseek_client.py
src/rag/llm_clients/qwen_client.py
compare_models.py
evaluate_predictions.py
outputs/test_chunks.parquet
outputs/faiss/train_chunks.index
outputs/faiss/train_chunks_metadata.parquet
```

The current classifier flow is:

```text
chunk_text
→ embedding with all-MiniLM-L6-v2
→ FAISS retrieval
→ build RAG prompt
→ call selected LLM through model_router.py
→ return normalized JSON classification
→ save predictions/checkpoints
```

Keep that architecture intact.

---

## Critical Context

The final comparison should currently include exactly these four models:

```python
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
```

Do **not** include these in this comparison run:

```text
Gemini
Llama
OpenRouter free models
qwen-plus
random free models
```

Important known provider status:

```text
Claude works with: claude-haiku-4-5-20251001
DeepSeek works with: deepseek-chat
Qwen works with: qwen3.8-max
OpenAI currently may fail with credit_balance_exhausted until credits are added; this is expected and should not crash the pipeline.
```

---

## Environment Variables

The `.env` file may contain:

```env
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
DEEPSEEK_API_KEY=...
QWEN_API_KEY=...
QWEN_BASE_URL=https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1
```

Rules:

- Do not print API keys.
- Do not save API keys into outputs.
- Do not commit `.env`.
- Do not hardcode API keys.
- If a provider fails due to quota/credits/auth/model error, save the error in `raw_error` and continue to the next row/model.

---

## Goal

Create a robust comparison pipeline that generates:

```text
outputs/model_comparison/predictions_<experiment_name>.csv
outputs/model_comparison/checkpoint_<experiment_name>.csv
outputs/model_comparison/all_model_predictions.csv
outputs/model_comparison/model_comparison_summary.csv
outputs/model_comparison/model_comparison_summary.md
```

The matrix must include:

1. Classification metrics
2. Uncertainty/error rates
3. Request timestamps
4. Per-request latency
5. Aggregate runtime
6. Retrieved-context metadata
7. Prompt/output length
8. Estimated token counts
9. Placeholder cost estimates
10. Recommended-action distribution

---

# Implementation Plan

## File 1: Update `src/rag/classify.py`

Enhance `classify_with_rag()` and `classify_chunks_dataframe()`.

### 1.1 Add imports

Add these imports if missing:

```python
from datetime import datetime, timezone
import time
```

Do not remove existing imports that are still used.

### 1.2 Add timestamp helper

Add this helper near the top of the file:

```python
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
```

Use timezone-aware UTC timestamps.

---

## 1.3 Update `classify_with_rag()`

Current behavior:

```text
retrieve chunks
build prompt
call model
return prediction and retrieved chunks
```

Keep this behavior, but record request timing around the **LLM call only**.

The timing should wrap only this part:

```python
llm_result = call_model(...)
```

Add:

```python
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
```

Also extract retrieved metadata from `retrieved_df`:

```python
retrieved_chunk_ids
retrieved_labels
retrieved_similarity_scores
avg_retrieved_similarity_score
```

The function should still return existing keys:

```python
"query_text"
"prediction"
"retrieved_chunks"
"prompt"
"provider"
"llm_model_name"
```

Add these new return keys:

```python
"request_start_timestamp": request_start_timestamp,
"request_end_timestamp": request_end_timestamp,
"latency_seconds": latency_seconds,
"top_k": top_k,
"retrieved_chunk_ids": retrieved_chunk_ids,
"retrieved_labels": retrieved_labels,
"retrieved_similarity_scores": retrieved_similarity_scores,
"avg_retrieved_similarity_score": avg_retrieved_similarity_score,
"prompt_char_length": len(prompt),
```

Implementation detail:

```python
retrieved_chunk_ids = []
retrieved_labels = []
retrieved_similarity_scores = []

if not retrieved_df.empty:
    if "chunk_id" in retrieved_df.columns:
        retrieved_chunk_ids = retrieved_df["chunk_id"].astype(str).tolist()

    if "chunk_final_label" in retrieved_df.columns:
        retrieved_labels = retrieved_df["chunk_final_label"].astype(str).tolist()

    if "similarity_score" in retrieved_df.columns:
        retrieved_similarity_scores = [
            float(x) for x in retrieved_df["similarity_score"].tolist()
        ]

avg_retrieved_similarity_score = (
    sum(retrieved_similarity_scores) / len(retrieved_similarity_scores)
    if retrieved_similarity_scores
    else 0.0
)
```

---

## 1.4 Update `classify_chunks_dataframe()` signature

Add these parameters:

```python
experiment_name: str = "",
model_family: str = "",
access_route: str = "",
```

Final signature should include at least:

```python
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
```

---

## 1.5 Improve checkpoint skip logic

Current code skips based only on `chunk_id`. Improve it so a row is skipped only when the same combination already exists:

```text
chunk_id + provider + llm_model_name
```

Implementation approach:

```python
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
        # Backward compatibility for old checkpoints.
        completed_keys = set(
            (str(chunk_id), provider, llm_model_name)
            for chunk_id in checkpoint_df["chunk_id"].astype(str)
        )
```

Inside the loop:

```python
row_key = (chunk_id, provider, llm_model_name)

if row_key in completed_keys:
    print(f"Skipping already completed row: {row_key}")
    continue
```

---

## 1.6 Update `classify_chunks_dataframe()` call to `classify_with_rag()`

Make sure the function passes:

```python
output = classify_with_rag(
    query_text=query_text,
    index_path=index_path,
    metadata_path=metadata_path,
    top_k=top_k,
    provider=provider,
    llm_model_name=llm_model_name,
)
```

---

## 1.7 Add prediction-row fields

When building `result_row`, include all of these columns:

```python
prediction = output["prediction"]
prompt_char_length = int(output.get("prompt_char_length", 0))
output_char_length = len(str(prediction))
estimated_input_tokens = round(prompt_char_length / 4)
estimated_output_tokens = round(output_char_length / 4)
estimated_total_tokens = estimated_input_tokens + estimated_output_tokens
```

Then:

```python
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

    "request_start_timestamp": output.get("request_start_timestamp", ""),
    "request_end_timestamp": output.get("request_end_timestamp", ""),
    "latency_seconds": output.get("latency_seconds", 0.0),

    "top_k": output.get("top_k", top_k),
    "retrieved_chunk_ids": "|".join(output.get("retrieved_chunk_ids", [])),
    "retrieved_labels": "|".join(output.get("retrieved_labels", [])),
    "retrieved_similarity_scores": "|".join(
        str(x) for x in output.get("retrieved_similarity_scores", [])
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
```

Keep checkpoint saving after every row.

---

## File 2: Replace or update `compare_models.py`

Rewrite `compare_models.py` to run exactly four models.

Use:

```python
from pathlib import Path
import pandas as pd

from src.rag.classify import classify_chunks_dataframe


TEST_PATH = Path("outputs/test_chunks.parquet")
INDEX_PATH = Path("outputs/faiss/train_chunks.index")
METADATA_PATH = Path("outputs/faiss/train_chunks_metadata.parquet")

OUTPUT_DIR = Path("outputs/model_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 3
MAX_ROWS = 5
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
```

Implementation requirements:

1. Load `outputs/test_chunks.parquet`.
2. Loop through `EXPERIMENTS`.
3. For each experiment, run `classify_chunks_dataframe()`.
4. Save individual prediction CSV:

```text
outputs/model_comparison/predictions_<experiment_name>.csv
```

5. Save checkpoint CSV:

```text
outputs/model_comparison/checkpoint_<experiment_name>.csv
```

6. Pass these metadata fields into `classify_chunks_dataframe()`:

```python
experiment_name=experiment_name,
model_family=experiment["model_family"],
access_route=experiment["access_route"],
```

7. At the end, concatenate all model dataframes and save:

```text
outputs/model_comparison/all_model_predictions.csv
```

8. Do not crash the whole comparison if one model produces API errors. The provider clients already convert failures into `UNCERTAIN`; preserve those rows.

Suggested `main()` structure:

```python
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
```

---

## File 3: Create `evaluate_model_comparison.py`

Create a new evaluator script. Do **not** replace `evaluate_predictions.py`.

Use:

```python
from pathlib import Path
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


PREDICTIONS_DIR = Path("outputs/model_comparison")
COMBINED_PREDICTIONS_PATH = PREDICTIONS_DIR / "all_model_predictions.csv"
SUMMARY_CSV_PATH = PREDICTIONS_DIR / "model_comparison_summary.csv"
SUMMARY_MD_PATH = PREDICTIONS_DIR / "model_comparison_summary.md"
```

### Label mapping

Use exactly:

```python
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
```

### Input loading

If `all_model_predictions.csv` exists, read it.

Otherwise, read all files matching:

```text
outputs/model_comparison/predictions_*.csv
```

and concatenate them.

### Per-experiment aggregation

Group by:

```python
experiment_name
```

For each group, compute all of these summary columns:

```text
experiment_name
provider
llm_model_name
model_family
access_route
top_k
total_rows
binary_evaluated_rows
accuracy
precision_risky
recall_risky
f1_risky
false_positive_rate
true_negative_count
false_positive_count
false_negative_count
true_positive_count
uncertain_count
uncertain_rate
json_failure_count
json_failure_rate
api_error_count
api_error_rate
avg_latency_seconds
min_latency_seconds
max_latency_seconds
median_latency_seconds
total_runtime_seconds
first_request_start_timestamp
last_request_end_timestamp
avg_input_prompt_chars
avg_output_chars
avg_retrieved_similarity_score
estimated_input_tokens
estimated_output_tokens
estimated_total_tokens
estimated_total_cost_usd
recommended_no_intervention_count
recommended_continue_monitoring_count
recommended_warn_user_count
recommended_warn_user_trusted_contact_count
notes
```

### Binary metrics

For binary metric calculation, include only rows where:

```python
true_mapped in {"SAFE", "RISKY"}
pred_mapped in {"SAFE", "RISKY"}
```

Use:

```python
zero_division=0
```

for precision/recall/F1.

Confusion matrix:

```python
labels = ["SAFE", "RISKY"]
cm = confusion_matrix(y_true, y_pred, labels=labels)

tn = cm[0][0]
fp = cm[0][1]
fn = cm[1][0]
tp = cm[1][1]
```

False positive rate:

```python
false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
```

If `binary_df` is empty, set all binary metrics/counts to `0.0` or `0`.

### Uncertain/API/JSON failure

Calculate:

```python
uncertain_count = number of pred_mapped == "UNCERTAIN"
uncertain_rate = uncertain_count / total_rows if total_rows > 0 else 0.0
```

API error:

```python
api_error_count = count of rows where raw_error is not empty
api_error_rate = api_error_count / total_rows
```

JSON failure:

```python
json_failure_count = rows where reason contains "non-JSON" OR raw_output is not empty
json_failure_rate = json_failure_count / total_rows
```

### Latency fields

Use `latency_seconds` from prediction files.

Compute:

```python
avg_latency_seconds
min_latency_seconds
max_latency_seconds
median_latency_seconds
total_runtime_seconds
```

For timestamps:

```python
first_request_start_timestamp = min request_start_timestamp
last_request_end_timestamp = max request_end_timestamp
```

If timestamps are missing, use empty string.

### Prompt/output/retrieval fields

Compute:

```python
avg_input_prompt_chars = average prompt_char_length
avg_output_chars = average output_char_length
avg_retrieved_similarity_score = average avg_retrieved_similarity_score
estimated_input_tokens = sum estimated_input_tokens
estimated_output_tokens = sum estimated_output_tokens
estimated_total_tokens = sum estimated_total_tokens
estimated_total_cost_usd = sum estimated_cost_usd
```

### Recommended action counts

Normalize `recommended_action` using lowercase and string containment.

Count these buckets:

```text
recommended_no_intervention_count
recommended_continue_monitoring_count
recommended_warn_user_count
recommended_warn_user_trusted_contact_count
```

Rules:

```python
if "trusted contact" in action:
    trusted_contact += 1
elif "warn user" in action:
    warn_user += 1
elif "continue monitoring" in action:
    continue_monitoring += 1
elif "no intervention" in action:
    no_intervention += 1
```

### Notes column

Add simple notes:

```text
""
```

If `api_error_count > 0`, note:

```text
API errors observed; inspect raw_error.
```

If `uncertain_rate > 0.5`, append:

```text
High uncertain rate.
```

### Outputs

Save full summary CSV:

```text
outputs/model_comparison/model_comparison_summary.csv
```

Save Markdown table:

```text
outputs/model_comparison/model_comparison_summary.md
```

The Markdown table should include only paper-ready columns:

```text
Model
Provider
Top-k
Total Rows
Accuracy
Precision/RISKY
Recall/RISKY
F1/RISKY
FPR
False Negatives
UNCERTAIN Rate
Avg Latency (s)
API Error Rate
```

Print the paper-ready table to console.

---

## File 4: Create `inspect_model_predictions.py`

Create a debugging helper script.

It should read:

```python
outputs/model_comparison/all_model_predictions.csv
```

If missing, raise a helpful error:

```text
Run python compare_models.py first.
```

For each `experiment_name`, print:

```text
1. predicted_label value counts
2. true_label vs predicted_label crosstab
3. recommended_action value counts
4. count of API error rows
5. count of UNCERTAIN rows
6. first 3 raw_error values if any
```

Keep this simple. This is only for debugging.

---

## File 5: Optional model-cost config

For now, keep cost fields as `0.0` because exact prices may change and should be manually verified later.

Inside `evaluate_model_comparison.py`, optionally include:

```python
MODEL_COSTS_PER_1M_TOKENS = {
    "gpt-4.1-mini": {"input": 0.0, "output": 0.0},
    "claude-haiku-4-5-20251001": {"input": 0.0, "output": 0.0},
    "deepseek-chat": {"input": 0.0, "output": 0.0},
    "qwen3.8-max": {"input": 0.0, "output": 0.0},
}
```

Do not invent prices.

---

# Precautionary Steps

Before editing:

1. Inspect current `src/rag/classify.py`.
2. Inspect current `compare_models.py`.
3. Inspect current `src/rag/llm_clients/model_router.py`.
4. Confirm that existing provider names are unchanged:

```text
gemini
openai
anthropic
deepseek
qwen
openrouter
```

During editing:

1. Do not break existing working Claude, DeepSeek, and Qwen clients.
2. Do not remove checkpointing.
3. Do not change retrieval logic.
4. Do not change prompt wording unless necessary.
5. Do not change dataset split files.
6. Do not delete existing outputs.
7. Do not commit `.env`.
8. Do not print full API keys.
9. Do not make network calls during code generation.
10. Keep code simple and readable.

After editing:

1. Delete stale model-comparison checkpoints only if they contain old schema columns and block reruns.
2. Do **not** delete the main FAISS index or dataset outputs.
3. Keep `MAX_ROWS = 5` for validation.
4. Do not set `MAX_ROWS = None` until all four models work and credits are available.

Potential issue:

OpenAI may return:

```text
credit_balance_exhausted
```

This is expected until credits are added. The comparison pipeline should still complete and summarize OpenAI as API-error/UNCERTAIN rows.

---

# Verification Commands

Run these commands after implementation:

```powershell
python compare_models.py
python evaluate_model_comparison.py
python inspect_model_predictions.py
```

Expected behavior:

```text
Claude: real SAFE/RISKY predictions
DeepSeek: real SAFE/RISKY predictions
Qwen: real SAFE/RISKY predictions
OpenAI: may be UNCERTAIN with raw_error until credits are added
```

Expected files:

```text
outputs/model_comparison/predictions_gpt_4_1_mini.csv
outputs/model_comparison/predictions_claude_haiku_4_5.csv
outputs/model_comparison/predictions_deepseek_chat.csv
outputs/model_comparison/predictions_qwen3_8_max.csv
outputs/model_comparison/checkpoint_gpt_4_1_mini.csv
outputs/model_comparison/checkpoint_claude_haiku_4_5.csv
outputs/model_comparison/checkpoint_deepseek_chat.csv
outputs/model_comparison/checkpoint_qwen3_8_max.csv
outputs/model_comparison/all_model_predictions.csv
outputs/model_comparison/model_comparison_summary.csv
outputs/model_comparison/model_comparison_summary.md
```

Each prediction file must include these columns:

```text
experiment_name
provider
llm_model_name
model_family
access_route
chunk_id
conversation_id
true_label
predicted_label
recommended_action
reason
evidence
raw_output
raw_error
query_text
request_start_timestamp
request_end_timestamp
latency_seconds
top_k
retrieved_chunk_ids
retrieved_labels
retrieved_similarity_scores
avg_retrieved_similarity_score
prompt_char_length
output_char_length
estimated_input_tokens
estimated_output_tokens
estimated_total_tokens
estimated_cost_usd
```

The summary file must include these columns:

```text
experiment_name
provider
llm_model_name
model_family
access_route
top_k
total_rows
binary_evaluated_rows
accuracy
precision_risky
recall_risky
f1_risky
false_positive_rate
true_negative_count
false_positive_count
false_negative_count
true_positive_count
uncertain_count
uncertain_rate
json_failure_count
json_failure_rate
api_error_count
api_error_rate
avg_latency_seconds
min_latency_seconds
max_latency_seconds
median_latency_seconds
total_runtime_seconds
first_request_start_timestamp
last_request_end_timestamp
avg_input_prompt_chars
avg_output_chars
avg_retrieved_similarity_score
estimated_input_tokens
estimated_output_tokens
estimated_total_tokens
estimated_total_cost_usd
recommended_no_intervention_count
recommended_continue_monitoring_count
recommended_warn_user_count
recommended_warn_user_trusted_contact_count
notes
```

Final console check:

```text
The evaluator should print a paper-ready table with one row per model.
```

---

# Acceptance Criteria

The implementation is complete only if:

1. `python compare_models.py` runs without crashing.
2. `python evaluate_model_comparison.py` runs without crashing.
3. `python inspect_model_predictions.py` runs without crashing.
4. The combined prediction CSV exists.
5. The summary CSV exists.
6. The summary Markdown table exists.
7. API failures are preserved in `raw_error` and counted in `api_error_rate`.
8. `latency_seconds`, `request_start_timestamp`, and `request_end_timestamp` are populated for every attempted API request.
9. Claude, DeepSeek, and Qwen remain functional.
10. OpenAI failure due to missing credits does not block the comparison run.

Keep the implementation precise, minimal, and production-like. Do not add unnecessary abstractions or unrelated files.
