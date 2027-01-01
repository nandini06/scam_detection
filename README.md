# Scam detection research

Research code for transcript-based scam detection, early warning, and cross-dataset generalization.

## Current workflow

| Location | Purpose |
| --- | --- |
| [research/](research/README.md) | Dataset audit, preparation and conventional baselines |
| [research/external_eval/](research/external_eval/README.md) | Cross-source evaluation, semantic baselines and early detection |
| [LLM benchmark](research/external_eval/LLM_BENCHMARK.md) | Build and score a frozen hosted-model benchmark |
| [Hosted inference](research/external_eval/HOSTED_INFERENCE.md) | Budget-controlled OpenAI, Claude and DeepSeek inference |
| [tests/](tests/) | Offline regression tests |
| [legacy/](legacy/README.md) | Historical RAG, comparisons and manual API probes |
| data/raw/ | Original checked-in datasets |
| outputs/ | Historical experiment outputs (not current benchmark results) |

Install the evaluation dependencies using `python -m pip install -r research/external_eval/requirements.txt`. Run the offline regression tests from the repository root:

```sh
python -m unittest discover -s tests -v
```

See the linked research documents for the dataset audit, experiment commands and benchmark preparation. Start with the hosted inference dry run (no API calls); only execute paid requests after reviewing the budget and permissions. The private benchmark and all hosted responses/ledgers must stay outside the repository. API keys belong in local environment variables, never in source files.

Historical scripts and artifacts are preserved for reproducibility. Do not mix archived scores with the current benchmark or run the manual probes as automated tests.


## Measured results

See [research results](research/results/README.md) for the completed matched LLM benchmark and earlier offline evaluation summaries.
