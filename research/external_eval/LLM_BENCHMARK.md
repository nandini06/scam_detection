# Matched LLM benchmark — offline preparation only

Run locally, with an output directory outside the repository that does not
already exist:

```sh
python -m research.external_eval.llm_benchmark prepare \
  --icfd /private/icfd-31k --pilot /private/pilot300_reviewed.jsonl \
  --output-dir /private/llm-benchmark
```

The plan freezes 106 ICFD scenario-held-out calls (two per group, selected
by deterministic hash without inspecting labels at sampling time) and 249
previously reviewed eligible pilot challenge calls. ICFD: 33 source positives,
73 negatives. Pilot: 90 reviewed suspicion positives, 159 negatives.
There are 355 conversations and 710 requests per model (full history and
last eight turns of each). Both cohorts have been previously inspected, so
this is a matched exploratory benchmark, not a new independent test.
Train matched word TF-IDF/LR controls on 15,700 other ICFD calls, separately
for full and eight-turn contexts.

Private files: requests.jsonl contains opaque request IDs and system/user
messages, with no reference labels, source, category, or scenario metadata
added to the prompt. references.jsonl contains the matching private reference
metadata. local_baseline_responses.jsonl and local_baseline_metrics.json
contain local results. plan.json records counts and request hashes.
No API clients or automatic outbound transmission.

## Matching and scoring

For each candidate model, use exactly the same requests and exact model
revision/ID. Record decoding settings, execution time and provider usage;
no prompt retuning, selective reruns or treating uncertainty as legitimate.
Use a separate response JSONL for each model:
```json
{"request_id":"opaque id from the request file","raw":"{\"verdict\":\"SCAM\"}","input_tokens":100,"output_tokens":8,"latency_ms":250}
```
Numbers above are schema examples, not actual measurements. Record the raw
model text; usage fields optional and only populated when actually measured.
Missing replies, invalid JSON and explicit UNCERTAIN are reported separately,
counted as incorrect in strict accuracy, and as misses for positives. Macro-F1
over the two reference classes treats abstentions as false negatives for the
true class, never as false positives for the opposite class. Negative alert
rate and negative clearance rate are separate; uncertainty is not clearance.
Report coverage, positive alert recall, precision, paired correctness counts,
and usage/latency completeness. Do not compare partial runs without coverage.

```sh
python -m research.external_eval.llm_benchmark score \
  --references /private/llm-benchmark/references.jsonl \
  --responses /private/llm-benchmark/model-responses.jsonl \
  --model exact-model-id --output /private/model-metrics.json
```

## Measured local baseline (no API inference)

| Cohort | Context | Macro-F1 (%) | Recall (%) | Negative alert rate (%) |
|---|---|---:|---:|---:|
| ICFD | Full | 83.17 | 84.85 | 15.07 |
| ICFD | Last 8 | 80.15 | 81.82 | 17.81 |
| Pilot | Full | 40.17 | 1.11 | 0.00 |
| Pilot | Last 8 | 50.08 | 13.33 | 4.40 |

Full/short accuracy on the pilot is 64.26%/65.86% despite poor positive recall,
illustrating why accuracy alone is misleading. The 710 requests contain
152,842 whitespace-separated words including repeated system instructions.
This is **not** a token count or billing estimate. No LLM performance, cost,
or latency has been measured yet.

## Permission and billing gate

Keep all request files and references local. ICFD is gated and may not be
uploaded to external inference providers unless the dataset terms expressly
allow that processing and the user approves it. Pilot content and any other
source must also have appropriate authorization and privacy checks. When
hosted inference is permitted, choose exact models, confirm prices, calculate
a conservative request/token budget and get approval before sending data or
spending money. Use credentials securely configured as environment variables;
never commit or paste them into the repo. Local model inference is an
alternative. The benchmark itself does not transmit anything.


## Completed hosted experiment

The historical preparation-stage text above preceded hosted inference. See the [January 1, 2027 aggregate results](../results/llm/README.md) for actual measured performance, costs, context ablation, and limitations.
