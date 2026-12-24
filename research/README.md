# Offline dataset audit and review

This independent research preprocessing audit is intentionally separated from the
legacy ingestion/chunking pipeline and its archived outputs. It makes no model
requests, requires no API keys, and does not modify either raw dataset or archived
predictions. Python 3.10+ standard library only.

## Run

From the repository root:

```sh
python research/dataset_audit.py
python -m unittest discover -s tests -p 'test_dataset_audit.py' -v
```

If repeating an audit, set `--out-dir research_artifacts/run2` or another new empty
directory; existing review files are never overwritten. Generated review artifacts
are local and should not be committed. Use `--window-size` and `--near-threshold`
to inspect alternative candidates (the default 3-exchange, 0.85 shingle-Jaccard
protocol is not tuned to model outcomes).

## Outputs and treatment

- `audit.json`: source SHA-256 hashes, original vs modified cell comparison,
  label counts, repeated key counts, quarantine IDs, and duplicate-match counts.
- `row_audit.csv`: all original raw fields, stable source row IDs, proposed
  labels, and reasons for review.
- `annotation_review.csv`: unresolved labels and empty text; annotate independently
  using transcript context and a written definition of the endpoint risk target.
- `conversation_review.csv`: each conversation ID with repeated or nonconsecutive
  steps, source order and row IDs. Resolve true episode order/boundaries or leave
  quarantined. Do not sort repeated steps into an artificial exchange sequence.
- `candidate_windows.csv`: provisional examples for unambiguous conversation order.
  The endpoint's proposed label is the target. Previous unresolved labels do not
  enter the prompt, and unresolved endpoint labels are not supervised examples.
  IDs use source row positions rather than non-unique original step ranges.
- `duplicate_review.csv`: exact normalized and near-match 3-token-shingle Jaccard
  pairs across eligible-order conversation IDs, including unresolved endpoints.
  Review conversation-level scenario relationships and group related IDs into
  the same split before rebuilding the retrieval index.

## Proposed labeling policy — not approved ground truth

Trim whitespace and case-normalize. Map explicit neutral, legitimate and safe
labels to SAFE; map explicit scam and suspicious variants to RISKY. The
`scam_response` category is **unresolved**, as the response may be safe in
isolation but may occur in a risky interaction. Unknown and malformed fields are
not assigned SAFE. These are candidate rules; confirm target semantics, review
independently, document disagreements, and freeze them before inference.

The current data card describes synthetic calls and a CC0 license. The archived
file has 650 rows across 65 IDs, whereas the card describes 60 calls. The
BETTER30/BETTER31 comparison establishes the modifications to the checked-in
artifact, not the exact historical Kaggle version or collection method.

## Release gate

This command intentionally does not generate a final train/validation/test split.
The input labels and order/duplicate decisions must first be approved, frozen
and audited. Then create a scenario-grouped split (consider a fresh independent
holdout because legacy predictions have already been examined), verify no exact
normalized windows cross split boundaries, and rerun baseline/retrieval models.
The candidate duplicate search excludes quarantined IDs until their order is
resolved and is not a guarantee against paraphrase or template leakage.

Archived `outputs/` are historical results and must not be mixed with new results.
