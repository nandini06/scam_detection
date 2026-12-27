# Development-calibrated context expansion (exploratory)

```sh
python -m research.external_eval.context_calibration --icfd /private/icfd-31k \
  --external-positive /private/positive.json --pilot /private/pilot300_reviewed.jsonl \
  --output /private/context_calibration_results.json
```

Inside official ICFD training data, split disjoint scenarios into 11,800 train,
3,900 development and 5,300 holdout calls (118, 39, 53 groups). Fit separate
word TF-IDF logistic regression models for full and last 1/2/4/8 turns.
On development only, search fixed short-window and asymmetric margin thresholds,
minimizing total processed whitespace words while limiting recall degradation
and negative alert rate increase to two absolute percentage points versus full.
Fallback to full if no candidate saves words. Locked selected rule: last two
turns, expand when margin is between -0.5 and +0.5. Offline simulation computes
all scores to measure policies; reported word cost includes both passes when
expanded. It is not actual runtime/token cost or a streaming detector.

| Holdout policy | Macro-F1 (%) | Recall (%) | Negative alert rate (%) | Mean processed words |
|---|---:|---:|---:|---:|
| Full | 88.37 | 88.48 | 9.64 | 223.61 |
| Last 1 | 74.18 | 68.47 | 18.73 | 12.13 |
| Last 2 | 78.82 | 77.26 | 17.12 | 25.70 |
| Last 4 | 85.26 | 84.05 | 11.61 | 61.05 |
| Last 8 | 88.44 | 87.99 | 9.29 | 134.70 |
| Adaptive | 85.07 | 83.08 | 11.34 | 78.82 |

Adaptive uses 64.75% fewer words than full, but loses 5.40 percentage points
of recall on the scenario holdout (exceeding the development target); 23.17%
of calls escalate. Fixed eight-turn is a strong control here with 39.76%
fewer words and a 0.49-point recall reduction. On previously examined external
positive-only samples, full/adaptive recall is 40%/65% (YouTube, n=20) and
27.59%/39.08% (UCI, n=174). No specificity estimate from these samples.
Previously examined synthetic pilot: full/adaptive recall 1.11%/58.89%, with
negative alert rates 0%/27.67%; neither is robust. The external and grouped
holdout cohorts have already informed research decisions, so do not call them
untouched final tests. Official validation/test/cross-domain remain unused by
this command. Results are exploratory and do not establish generalization,
actual LLM token savings, latency, or early detection. Retain full-context
and fixed-eight controls; do not deploy or select on the holdout.
