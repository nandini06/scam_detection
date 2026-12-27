# Offline experiments

From repository root, using private paths outside the repository:

```bash
python -m research.external_eval.evaluate --icfd /private/icfd-31k --pilot /private/pilot300_reviewed.jsonl --external-positive /private/positive.json --train-on icfd --output /private/icfd-transfer-validation.json
python -m research.external_eval.evaluate --icfd /private/icfd-31k --train-on icfd-group --output /private/group-holdout.json
```

Use `--include-official-test` only for a fixed configuration. Default is
validation; group holdout uses the first seeded StratifiedGroupKFold fold of
official training only. Original test/validation/domain sets are fraud-intended
and extremely imbalanced on final verdict. Keep them separate. Report counts
and recall on positive-only cohorts, flag rate on unlabeled calls, and conventional
two-class metrics only on labeled samples with both classes. CallCenterEN
S/L is an observed-suspicion label on a selected review stratum, not fraud ground
truth or a population false-positive estimate. For CallCenterEN append
`--callcenter /private/a.zip /private/b.zip --callcenter-review /private/review.csv`.
Structure is skipped on undiarized calls. No paid APIs. No per-call outputs.
Do not tune on external results or present previously inspected sets as untouched.
No claims of real-world deployment, token or latency gains.

Tests: `python -m unittest discover -s tests -p 'test_external*.py' -v`.
