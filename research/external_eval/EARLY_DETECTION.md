# Causal-prefix screening at a call-level false-alert budget

```sh
python -m research.external_eval.early_detection --icfd /private/icfd-31k \
  --pilot /private/pilot300_reviewed.jsonl \
  --output /private/early_detection_results.json
```

The experiment uses 11,800 training, 3,900 calibration, and 5,300 grouped
holdout calls (118, 39 and 53 distinct scenarios) from ICFD's official
training split. No official validation/test/cross-domain calls used.
Compare word TF-IDF + LR trained on complete calls, prefixes at 25/50/75/100%
of turns, and the same prefix training with a maximum eight-turn window.
Every training example inherits its conversation's eventual source verdict,
not a verified instantaneous scam label. Every evaluation score uses only
turns seen so far. A first alert is sticky for cumulative screening metrics.
The threshold for each model is set from maximum scores across negative
development call trajectories, allowing at most 5% of development negatives
to ever alert; it is not selected on the holdout. A prefix of fraction f
includes ceil(f * number of turns) turns. Length is only used in retrospective
aggregation and to choose training examples, never to score a live prefix.

## Grouped holdout (1,649 positive, 3,651 negative)

Percentages of reference-positive calls alerted by each prefix checkpoint,
and reference-negative calls ever alerted by the end:

| Model | 25% | 50% | 75% | End | Negative ever-alert |
|---|---:|---:|---:|---:|---:|
| Full-call trained | 7.34 | 31.35 | 55.12 | 64.71 | 6.52 |
| Prefix trained | 9.58 | 26.50 | 37.17 | 40.02 | 4.98 |
| Prefix trained, last 8 | 8.61 | 26.99 | 46.57 | 56.82 | 4.52 |

All three hit the 5% negative-call budget on development (2,700 negatives).
The full-trained model exceeds the target on holdout. The prefix-trained
eight-turn model stays below it but misses 43.18% of source-positive calls.
No model alerts on any of 249 previously reviewed pilot challenge calls
(90 reference positives), i.e. zero recall under these thresholds. This is a
substantial negative transfer result, not evidence of a reliable detector.

Median first-alert turn fractions among **detected positives only** on ICFD
are 57.14%, 46.15%, and 57.89%, respectively. These cannot be compared as
unconditional time-to-detection because missed calls are excluded. Report
cumulative recall with denominators including misses as the primary measure.

## Limitations

- This is retrospective screening against eventual synthetic reference
  verdicts, not scoring against evidence onset or measuring wall-clock delay.
- A preliminary inspection of the official training source JSONL found 52
  final-negative calls with an intermediate YES verdict; such differences
  may reflect ambiguity or labeling inconsistency. Timestamp and intermediate
  verdict fields also require validation before a timestamp-based study.
- The holdout and pilot were previously examined; do not label them an
  untouched final test or tune on them. No uncertainty intervals yet.
- No paid inference APIs, private transcripts or case-level predictions
  included. No claims about deployment safety, token cost or actual latency.
