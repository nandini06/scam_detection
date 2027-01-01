# Hosted inference (local execution only)

This runner targets GPT-6.2 Sol, Claude Sonnet 5.6 and DeepSeek V4.1
Flash. It uses the requests/references prepared by LLM_BENCHMARK.md.
The adapters have mock response tests; live API compatibility is unverified.
No API calls are made by the tests or default invocation.

Keep the benchmark, ledger and output files outside Git. Use API keys only in
local process environment variables: OPENAI_API_KEY, ANTHROPIC_API_KEY,
DEEPSEEK_API_KEY. Do not commit or share them. Keep auto-reload disabled and
check the provider billing console. Pricing assumptions (standard uncached
short context and peak DeepSeek rates) must be rechecked before execution:
https://developers.openai.com/api/docs/models/gpt-6.2-sol
https://platform.claude.com/docs/en/models/sonnet-5-6/overview
https://api-docs.deepseek.com/quick_start/pricing/

Dry run (no network):

```sh
python -m research.external_eval.hosted_inference --provider openai --benchmark-dir /private/llm-benchmark --output-dir /private/llm-responses
```

Repeat with claude and deepseek. After approval for a five-request smoke test,
append --execute --limit 5. These requests use only the reviewed pilot,
deterministically ordered and with no reference label sent. Examine validity,
usage and latency before approving the full run; do not tune to test labels.

After reviewing smoke-test costs and obtaining full-run approval, append
--execute --limit 710 --full-run-approved. To include ICFD append
--include-icfd only if the person running this has verified that the dataset
terms and applicable provider data-handling terms permit the hosted processing.
ICFD license permits academic defensive benchmarking; hosted processing
is not explicitly addressed. See:
https://github.com/SPELLAILab/ICFD-31k/blob/main/LICENSE-DATA.md
Do not send other restricted data. Use only minimum required excerpt text.

The script checks conservative estimated request cost before every call, with
provider caps $4 / $4 / $1, max 256 output tokens, no tools, no automatic
retries, no redirects, and a pre-request durable reservation. It stops on
uncertain billing, and uses completed responses from a persistent ledger.
Always reuse the same output directory; do not delete or reset ledgers.
A crashed process may leave a lock; reconcile billing before removing it.
The byte-based input bound and usage-price calculation are estimates, not
provider-enforced hard limits. Actual invoice amounts can vary; use provider
account controls and verify balances separately. No promise that all 710
requests will complete within the caps. If the budget is reached, report
coverage or reduce the matched benchmark in a documented manner.

The output JSONL is compatible with llm_benchmark score. Run comparisons only
after checking completion, provider-returned model IDs, and measured usage.
Invalid or truncated responses must not silently be treated as legitimate.
