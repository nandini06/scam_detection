# Matched lexical and semantic scenario holdout

Run from the repository root (private inputs already prepared according to README and SEMANTIC.md):

```sh
python -m research.external_eval.semantic_group --icfd /private/icfd-31k \
  --external-positive /private/positive.json --pilot /private/pilot300_reviewed.jsonl \
  --per-group 10 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  --output /private/semantic_group_results.json
```

First split the official training conversations into disjoint scenario groups,
then deterministically sample ten conversations per group without using their
labels. Identical samples and full transcript text for all four classifiers:
1,570 training conversations (474 reference positives; 157 groups), 530 holdout
(167 positives; 53 groups). `--per-group 0` uses the full grouped split.
No official validation/test/cross-domain metrics computed. Encoder revision
pinned; CPU, torch 2.6.0+cpu, transformers 4.49.0. No paid API calls.

## Preliminary measured results (%)

| Method | ICFD holdout macro-F1 | ICFD recall | ICFD negative alert rate | YouTube recall (20 positives) | UCI recall (174 positives) |
|---|---:|---:|---:|---:|---:|
| Word TF-IDF LR | 87.12 | 88.62 | 11.57 | 35.00 | 34.48 |
| Character TF-IDF LR | 84.63 | 85.63 | 13.50 | 20.00 | 14.37 |
| Word TF-IDF SVM | 87.13 | 82.63 | 8.26 | 10.00 | 35.06 |
| Frozen MiniLM LR | 80.93 | 88.62 | 20.66 | 70.00 | 48.85 |

Semantic embeddings improve recall on both previously examined positive-only
external cohorts, but do not improve in-source macro-F1 and increase negative
alerts on ICFD. External specificity and precision are unknown. The previously
reviewed synthetic challenge subset (249 conversations, 90 positive) remains
difficult: macro-F1 43.90, 43.22, 41.34, and 40.82 respectively. These are
exploratory results, not a final independent test. ICFD source labels describe
synthetic scenarios and do not establish real-world fraud; external cohorts
have their own selection and label limitations. Sampling is scenario-balanced
rather than representative; no confidence intervals or repeated seeds yet.
Avoid tuning against these results. Raw inputs remain local.
