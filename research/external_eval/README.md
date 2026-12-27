# External conversation evaluation

The existing `research/` preparation remains unchanged. These adapters provide a
conversation-level schema for independent datasets. Input paths are private and
supplied at runtime. Never commit raw external transcripts, gated data,
review annotations, credentials, model weights or per-call predictions.

Install dependencies from `research/external_eval/requirements.txt`.
Loaders:
- ICFD-31k v1.0: original dataset root, all shards checked against manifest.
  Official splits are retained; source final verdict is distinct from scenario
  intent and prefix labels. Scenario group = source batch + scenario ID.
- Reviewed pilot: private `pilot300_reviewed.jsonl`, challenging eligible cohort.
- UC Irvine / YouTube: private prepared `positive.json` created by the earlier
  transcript audit. Controlled attack and recorded scambait labels are separate.
- CallCenterEN: original archive paths; optional private human review CSV.
  Exact normalized duplicates are collapsed; empty calls removed. S/L labels
  are reviewer suspicion proxies; U/X and unreviewed calls are unlabeled.
  No speaker boundaries are reconstructed.

Content is limited to utterance text, with neutral speaker handling. IDs, labels,
scenario descriptions, rationales and tags are never concatenated as model input.
Exact-text and scenario-group overlap checks do not establish semantic
deduplication. ICFD usage must remain defensive and comply with its access terms.
Keep generated output outside the repository.

Run unit tests: `python -m unittest discover -s tests -p 'test_external_data.py' -v`.
