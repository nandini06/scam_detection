# Frozen semantic baseline

Use a frozen `sentence-transformers/all-MiniLM-L6-v2` encoder plus a
class-balanced LR classifier. This is a semantic baseline; it is not a fine-tuned
DistilBERT/DeBERTa classifier. Split every transcript into consecutive
non-overlapping tokenizer-ID chunks, preserving all content tokens, mean-pool
using the attention mask, normalize each vector, then average with content-token
weights and normalize again. Train the LR head only on the specified cohort.
No source/label metadata or external-service prompt submission.

In a private virtual environment (CPU example):
```bash
python -m pip install -r research/external_eval/requirements.txt
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.49.0
python -m research.external_eval.semantic --train-on pilot --pilot /private/pilot300_reviewed.jsonl --external-positive /private/positive.json --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --output /private/semantic-pilot.json
```

For ICFD train -> external transfer, use `--train-on icfd --icfd /private/icfd-31k`
and the same external inputs. CPU runs over 21,000 training calls can be slow;
use an authorized GPU environment with `--device cuda` if available.
The official test is opt-in, never use it for tuning. Report positive-only
recall separately from two-class metrics. These are aggregate outputs only.
Model hub downloads retrieve public pretrained weights; dataset text remains
local. No inference APIs. No trained weights or datasets are checked in.
Use only dataset inputs permitted by their licenses.
