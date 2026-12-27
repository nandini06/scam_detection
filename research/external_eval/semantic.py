"""Frozen sentence-transformer embeddings with train-only logistic regression."""
from __future__ import annotations

import argparse
import json
import platform
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from .data import load_external_positive, load_icfd, load_pilot
from .evaluate import check_overlap, evaluate_predictions


def chunk_ids(ids, max_content):
    if max_content <= 0 or not ids:
        raise ValueError("Need nonempty token IDs and positive chunk size")
    return [ids[i:i+max_content] for i in range(0, len(ids), max_content)]


def aggregate(vectors, weights):
    """Token-count-weighted average of L2-normalized chunk vectors."""
    x = np.asarray(vectors, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    if x.ndim != 2 or len(x) != len(w) or not len(w) or np.any(w <= 0):
        raise ValueError("Invalid embeddings or weights")
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    v = np.average(x, axis=0, weights=w)
    return v / max(float(np.linalg.norm(v)), 1e-12)


class FrozenEncoder:
    """Native tokenizer chunks; attention-mask mean pooling, no silent truncation."""

    def __init__(self, model, revision, device, max_length=256, batch_size=32):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(model, revision=revision, trust_remote_code=False).to(device)
        self.model.eval()
        self.device = device
        self.max_length = min(max_length, int(self.model.config.max_position_embeddings),
                              int(self.tokenizer.model_max_length))
        self.content_budget = self.max_length - self.tokenizer.num_special_tokens_to_add(pair=False)
        if self.content_budget <= 0 or batch_size <= 0:
            raise ValueError("Invalid max length or batch size")
        self.batch_size = batch_size
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision

    def encode(self, texts):
        embeddings = []
        for start in range(0, len(texts), 64):
            subset = texts[start:start+64]
            records = []
            owners = []
            weights = []
            for i, text in enumerate(subset):
                ids = self.tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
                for chunk in chunk_ids(ids, self.content_budget):
                    records.append(self.tokenizer.prepare_for_model(chunk, add_special_tokens=True,
                                                                     truncation=False, return_attention_mask=True))
                    owners.append(i)
                    weights.append(len(chunk))
            vectors = []
            for j in range(0, len(records), self.batch_size):
                batch = self.tokenizer.pad(records[j:j+self.batch_size], return_tensors="pt")
                batch = {k: v.to(self.device) for k, v in batch.items()}
                with self.torch.inference_mode():
                    hidden = self.model(**batch).last_hidden_state
                    mask = batch["attention_mask"].unsqueeze(-1)
                    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                vectors.extend(pooled.cpu().numpy())
            for i in range(len(subset)):
                selected = [k for k, o in enumerate(owners) if o == i]
                embeddings.append(aggregate([vectors[k] for k in selected], [weights[k] for k in selected]))
        return np.stack(embeddings)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--icfd", type=Path)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--external-positive", type=Path)
    p.add_argument("--train-on", choices=["pilot", "icfd"], required=True)
    p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--revision", required=True, help="Pinned model commit SHA")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--include-official-test", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    import torch
    import transformers
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    icfd = load_icfd(args.icfd) if args.icfd else []
    pilot = load_pilot(args.pilot) if args.pilot else []
    train = [c for c in icfd if c.split == "train"] if args.train_on == "icfd" else pilot
    if not train or {c.label for c in train} != {0, 1}:
        p.error("Training cohort must contain both classes")
    groups = defaultdict(list)
    if args.train_on == "icfd" and pilot:
        groups["pilot_previously_reviewed"] = pilot
    for c in icfd:
        if c.split == "validation" or (args.include_official_test and c.split in ("test", "cross_domain")):
            groups["icfd_" + c.split].append(c)
    if args.external_positive:
        for c in load_external_positive(args.external_positive):
            groups[c.source].append(c)
    if not groups:
        p.error("Supply an evaluation cohort")
    encoder = FrozenEncoder(args.model, args.revision, args.device, batch_size=args.batch_size)
    classifier = LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=2000)
    classifier.fit(encoder.encode([c.text for c in train]), [c.label for c in train])
    results = []
    for cohort, calls in groups.items():
        check_overlap(train, calls)
        x = encoder.encode([c.text for c in calls])
        results.append({"cohort": cohort, **evaluate_predictions(calls, classifier.predict(x),
                                                                  classifier.decision_function(x))})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump({"model": args.model, "revision": encoder.revision, "train_on": args.train_on,
                   "train_n": len(train), "device": args.device, "max_length": encoder.max_length,
                   "python": platform.python_version(), "torch": torch.__version__,
                   "transformers": transformers.__version__, "metrics": results}, f, indent=2)


if __name__ == "__main__":
    main()
