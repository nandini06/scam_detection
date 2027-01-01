# Historical experiments

This directory archives the original root-level RAG pipeline, comparison utilities, API diagnostics and experiment preparation documents. The active research pipeline is under [research/](../research/).

The moved scripts are unchanged; their historical support modules remain in `src/`, and historical data and outputs remain in their original locations. Run legacy scripts from the repository root as modules, for example:

```sh
python -m legacy.ingest
python -m legacy.analyze_errors
```

These commands are examples of invocation, not a recommended rerun of the historical pipeline. Historical scripts may assume existing model dependencies, files, provider configurations and keys. Running them can overwrite historical outputs or perform API calls.

Manual diagnostics and model probes are in `legacy/manual/`. Former root `test_*.py` files are named `probe_*.py` so generic test discovery does not accidentally execute them. Some probes make network requests at import time. Do not import or run them during automated testing; they do not have the active runner's budget controls. The old developer prompt and patch are archived in `legacy/docs/`.

For new paid experiments, use only the documented budget-controlled [hosted inference runner](../research/external_eval/HOSTED_INFERENCE.md).
