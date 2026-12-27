"""Matched ICFD scenario-held-out comparison of lexical and frozen semantic heads."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from .data import load_external_positive, load_icfd, load_pilot
from .evaluate import build, check_overlap, evaluate_predictions
from .semantic import FrozenEncoder


def group_sample(calls, per_group, seed=42):
    """Sample a fixed number per scenario without using scores or labels."""
    if per_group < 0:
        raise ValueError("per_group must be nonnegative")
    groups = defaultdict(list)
    for c in calls:
        groups[c.group].append(c)
    def key(c):
        return hashlib.sha256(f"{seed}:{c.uid}".encode()).hexdigest()
    return [c for g in sorted(groups) for c in
            sorted(groups[g], key=key)[:per_group or None]]


def split_calls(calls):
    """Split full official training cohort before any subsampling."""
    train = [c for c in calls if c.split == "train"]
    y = [c.label for c in train]
    i, j = next(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
                .split(train, y, [c.group for c in train]))
    a, b = [train[k] for k in i], [train[k] for k in j]
    if {c.group for c in a} & {c.group for c in b}:
        raise ValueError("Scenario leakage")
    check_overlap(a, b)
    return a, b


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--icfd", type=Path, required=True)
    p.add_argument("--external-positive", type=Path)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--per-group", type=int, default=10,
                   help="Fixed conversations per scenario; 0 uses all")
    p.add_argument("--revision", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    import torch
    import transformers
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    calls = load_icfd(args.icfd)
    a, b = split_calls(calls)
    train, holdout = group_sample(a, args.per_group), group_sample(b, args.per_group)
    if {c.label for c in train} != {0, 1} or {c.label for c in holdout} != {0, 1}:
        p.error("Both sampled cohorts must contain both classes")
    groups = {"icfd_group_holdout": holdout}
    if args.external_positive:
        for c in load_external_positive(args.external_positive):
            groups.setdefault(c.source, []).append(c)
    if args.pilot:
        groups["pilot_previously_reviewed"] = load_pilot(args.pilot)
    for c in groups.values():
        check_overlap(train, c)
    results = []
    for name, model in [("word_lr", build("word", "lr")), ("char_lr", build("char", "lr")),
                        ("word_svm", build("word", "svm"))]:
        model.fit([c.text for c in train], [c.label for c in train])
        for cohort, rows in groups.items():
            x = [c.text for c in rows]
            results.append({"model": name, "cohort": cohort,
                            **evaluate_predictions(rows, model.predict(x), model.decision_function(x))})
    print("Lexical baselines finished.", flush=True)
    encoder = FrozenEncoder("sentence-transformers/all-MiniLM-L6-v2", args.revision, args.device)
    def encode(rows, tag):
        parts = []
        for i in range(0, len(rows), 128):
            parts.append(encoder.encode([c.text for c in rows[i:i+128]]))
            print(f"{tag}: {min(i+128, len(rows))}/{len(rows)}", flush=True)
        return np.vstack(parts)
    start = time.monotonic()
    x = encode(train, "train")
    head = LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=2000)
    head.fit(x, [c.label for c in train])
    for cohort, rows in groups.items():
        x = encode(rows, cohort)
        results.append({"model": "minilm_lr", "cohort": cohort,
                        **evaluate_predictions(rows, head.predict(x), head.decision_function(x))})
    result = {"protocol": "first seeded scenario holdout from official training",
              "per_group": args.per_group, "training_n": len(train), "holdout_n": len(holdout),
              "train_groups": len({c.group for c in train}), "holdout_groups": len({c.group for c in holdout}),
              "train_positive": sum(c.label for c in train), "holdout_positive": sum(c.label for c in holdout),
              "encoder_revision": encoder.revision, "device": args.device, "torch": torch.__version__,
              "transformers": transformers.__version__, "semantic_elapsed_seconds": time.monotonic()-start,
              "metrics": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
