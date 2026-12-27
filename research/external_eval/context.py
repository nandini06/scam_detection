"""Causal fixed and adaptive context selection; no labels or future turns used."""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import Call, load_external_positive, load_icfd, load_pilot
from .evaluate import build, check_overlap, evaluate_predictions


def fixed(turns: tuple[str, ...], window: int | None) -> str:
    if not turns or (window is not None and window <= 0):
        raise ValueError("Need nonempty prefix and positive window")
    return " ".join(turns if window is None else turns[-window:])


def bounded_recent(turns: tuple[str, ...], budget: int) -> str:
    if budget <= 0 or not turns:
        raise ValueError("Need nonempty prefix and positive budget")
    return " ".join(" ".join(turns).split()[-budget:])


def retrieve_context(turns: tuple[str, ...], budget: int) -> str:
    """Retain last two turns, then select earlier whole turns by lexical overlap.

    The budget is a whitespace-word proxy. If recent speech alone exceeds the
    budget, keep its suffix. Ties prefer more recent turns. Retained turns stay
    in chronological order. No future or label-derived content enters the query.
    """
    if budget <= 0 or not turns:
        raise ValueError("Need nonempty prefix and positive budget")
    recent = " ".join(turns[-2:])
    remaining = budget - len(recent.split())
    if remaining <= 0:
        return bounded_recent(turns[-2:], budget)
    query = set(re.findall(r"\w+", recent.lower()))
    def rank(i):
        candidate = set(re.findall(r"\w+", turns[i].lower()))
        union = query | candidate
        return (len(query & candidate) / len(union) if union else 0, i)
    selected = []
    for i in sorted(range(max(0, len(turns)-2)), key=rank, reverse=True):
        size = len(turns[i].split())
        if size <= remaining:
            selected.append(i)
            remaining -= size
    return " ".join([turns[i] for i in sorted(selected)] + list(turns[-2:]))


def adaptive(model, turns, *, budget=256, margin=0.5):
    """Expand when a lexical verifier's absolute decision margin is small."""
    if margin < 0:
        raise ValueError("Margin must be nonnegative")
    first = bounded_recent(turns[-2:], budget)
    score = float(model.decision_function([first])[0])
    cost = len(first.split())
    expanded = False
    if abs(score) < margin:
        second = retrieve_context(turns, budget)
        if second != first:
            score = float(model.decision_function([second])[0])
            cost += len(second.split())
            expanded = True
    return score, cost, expanded


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--icfd", type=Path, required=True)
    p.add_argument("--external-positive", type=Path, required=True)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--budget", type=int, default=256)
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.budget <= 0 or args.margin < 0:
        p.error("Budget must be positive and margin nonnegative")
    train = [r for r in load_icfd(args.icfd) if r.split == "train"]
    model = build("word", "lr").fit([r.text for r in train], [r.label for r in train])
    groups = defaultdict(list)
    for r in load_external_positive(args.external_positive):
        groups[r.source].append(r)
    if args.pilot:
        groups["pilot_previously_reviewed"] = load_pilot(args.pilot)
    policies = {f"last_{k}": lambda turns, k=k: fixed(turns, k) for k in (1, 2, 4, 8)}
    policies["full"] = lambda turns: fixed(turns, None)
    policies["recent_budget"] = lambda turns: bounded_recent(turns, args.budget)
    policies["retrieval_budget"] = lambda turns: retrieve_context(turns, args.budget)
    results = []
    for cohort, calls in groups.items():
        check_overlap(train, calls)
        for name, fn in policies.items():
            texts = [fn(c.turns) for c in calls]
            scores = model.decision_function(texts)
            pred = scores > 0
            results.append({"cohort": cohort, "policy": name, "mean_input_words": float(np.mean([len(t.split()) for t in texts])),
                            "mean_calls": 1.0, **evaluate_predictions(calls, pred, scores)})
        values = [adaptive(model, c.turns, budget=args.budget, margin=args.margin) for c in calls]
        scores, costs, expanded = zip(*values)
        results.append({"cohort": cohort, "policy": "adaptive_margin", "word_budget_per_call": args.budget,
                        "margin": args.margin, "mean_input_words": float(np.mean(costs)),
                        "mean_calls": 1.0 + float(np.mean(expanded)),
                        **evaluate_predictions(calls, np.asarray(scores)>0, scores)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
