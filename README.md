# Conversational Scam Detection

This project explores whether retrieval-augmented language models can identify scam-like behavior as a conversation develops. It is designed around a practical question: can a system surface risky patterns, explain what triggered the decision, and abstain when the evidence is weak?

The repository contains the full experimental pipeline, from transcript cleaning and speaker-aware chunking to FAISS retrieval, multi-provider inference, and evaluation.

## How it works

1. Clean and reconstruct annotated call transcripts.
2. Build overlapping three-turn conversation chunks.
3. Split by conversation ID, so chunks from one conversation cannot appear in multiple splits.
4. Embed the training chunks with `all-MiniLM-L6-v2` and index them in FAISS.
5. Retrieve the three most similar training chunks for each test chunk.
6. Ask an LLM to return `SAFE`, `RISKY`, or `UNCERTAIN`, together with evidence and a recommended action.
7. Compare providers on detection quality, abstention behavior, false positives, and recorded latency.

## Current experiment

The configured dataset is [`data/raw/BETTER31.csv`](data/raw/BETTER31.csv), from Kaggle's [Call Transcripts Scam Determinations](https://www.kaggle.com/datasets/mealss/call-transcripts-scam-determinations) dataset. It contains 650 annotated rows across 65 conversations.

The split is performed at the conversation level:

| Split | Conversations | Chunks |
| --- | ---: | ---: |
| Train | 45 | 354 |
| Validation | 10 | 91 |
| Test | 10 | 75 |

There is no conversation-ID overlap between the three splits. The committed split IDs are available in [`outputs/split_conversation_ids.json`](outputs/split_conversation_ids.json).

The dataset page does not clearly state a license. Check its current terms before redistributing the raw files or using them outside this experiment.

## Model comparison

The table below reports the committed 75-chunk test run with `top_k=3`.

| Model family | Selective accuracy | Coverage | Full-set accuracy | RISKY recall | False-positive rate | UNCERTAIN rate | Average latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenAI GPT | 87.7% | 86.7% | 76.0% | 93.8% | 18.2% | 13.3% | 2.20 s |
| Anthropic Claude | 80.6% | 96.0% | 77.3% | 91.2% | 28.9% | 4.0% | 2.64 s |
| DeepSeek | 81.3% | 100.0% | 81.3% | 94.4% | 30.8% | 0.0% | 2.54 s |
| Qwen | 81.7% | 94.7% | 77.3% | 94.1% | 29.7% | 5.3% | 72.01 s |

Selective accuracy excludes `UNCERTAIN` predictions. Coverage shows how often the model made a binary decision. Full-set accuracy counts abstentions as incorrect, which makes comparisons with different abstention rates easier to interpret.

No provider dominates every measure. OpenAI has the strongest selective accuracy and lowest false-positive rate in this run, while DeepSeek has full coverage and the highest full-set accuracy. Qwen's average includes one unusually slow request, so the recorded latency should not be treated as a general provider benchmark.

Detailed predictions and generated summaries are in [`outputs/model_comparison`](outputs/model_comparison).

## Run the pipeline

Use Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add only the provider keys you plan to use. Then run the data and retrieval stages:

```bash
python ingest.py
python chunk_data.py
python split_data.py
python embed_chunks.py
python build_faiss_index.py
```

Run all four configured provider experiments and rebuild the comparison:

```bash
python compare_models.py
python evaluate_model_comparison.py
```

`compare_models.py` makes paid external API calls and may take a long time. For a smaller smoke test, adjust `MAX_ROWS` and `DELAY_SECONDS` in the runner before starting it. Existing prediction files are committed, so the evaluation can be regenerated without making API calls.

Run the local tests with:

```bash
python -m unittest discover -s tests
```

## Repository map

```text
src/ingestion/       transcript cleaning and conversation reconstruction
src/chunking/        speaker-aware rolling-window chunk creation
src/rag/             embeddings, retrieval, prompts, and classification
src/rag/llm_clients/ provider adapters and response normalization
data/raw/            source transcript snapshots
outputs/             splits, indexes, predictions, and evaluation artifacts
```

The root scripts are intentionally explicit: each one runs a stage of the experiment or a single-provider probe. Reusable logic lives under `src/`.

## Limits of the current results

- The held-out set contains only 10 conversations and 75 chunks. Results are directional, not evidence of production performance.
- Metrics are calculated per chunk, not per complete call or end user.
- The labels and transcript annotations come from one dataset and have not been independently re-annotated.
- Latency was recorded during one run and depends on provider load, network conditions, and rate limits.
- Token counts are estimates and cost fields are currently placeholders; this repository does not make a measured cost claim.
- This is an offline research pipeline. It does not implement a real-time service, user interface, or on-device privacy mechanism.

The next useful step is conversation-level evaluation: aggregate chunk decisions over time and measure how early a risky conversation can be detected without increasing false alarms.
