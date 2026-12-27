# Exploratory offline context-selection experiment

One ICFD-trained word-TF-IDF logistic regression, held fixed for all policies.
At the last observed turn of every external conversation compare last 1/2/4/8
turns, full text, fixed-budget recent context, fixed-budget lexical retrieval,
and an uncertainty-gated expansion policy. No LLM calls. Defaults (256 words,
absolute decision margin 0.5) are initial design choices, not tuned on external
data. Compare against the recent and retrieval budget controls before claiming
any benefit. The margin is not calibrated probability.

```bash
python -m research.external_eval.context --icfd /private/icfd-31k --external-positive /private/positive.json --pilot /private/pilot300_reviewed.jsonl --output /private/context-results.json
```

Word counts are a proxy, not model tokens or billing costs; adaptive counts BOTH
passes. Report mean calls and word usage alongside reference-specific quality.
This experiment is full-call classification with restricted context, not early
detection. Full-text training can cause a context-length distribution mismatch.
For early detection, use only the prefix available at each time and independently
validate evidence-onset labels. Do not assign final-call labels to every prefix.
Streaming ICFD prefix labels and source final labels need reconciliation.
This draft does not establish a novel method or superiority; next steps include
paired evaluation on validation data, actual tokenizer budgets, transformer/LLM
comparisons with appropriate data permissions, and onset-annotated experiments.
