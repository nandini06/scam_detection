"""Causal-prefix screening against eventual conversation labels.

This is a retrospective simulation, not ground truth for the first fraudulent turn.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .data import load_icfd, load_pilot
from .evaluate import build, check_overlap
from .semantic_group import split_calls

FRACTIONS = (.25, .50, .75, 1.0)


def prefix_end(n, fraction):
    if n < 1 or not 0 < fraction <= 1:
        raise ValueError("Invalid prefix length or fraction")
    return max(1, math.ceil(n * fraction))


def context_at(turns, end, window=None):
    if not 1 <= end <= len(turns) or (window is not None and window < 1):
        raise ValueError("Invalid context")
    return " ".join(turns[max(0, end-window) if window else 0:end])


def train_model(calls, prefix_training, window=None):
    # Four observations per call, with equal call weight. The target is the
    # eventual verdict, not an annotation of the current prefix's intent.
    texts, labels = [], []
    for c in calls:
        ends = [prefix_end(len(c.turns), f) for f in FRACTIONS] if prefix_training else [len(c.turns)]
        for end in ends:
            texts.append(context_at(c.turns, end, window))
            labels.append(c.label)
    return build("word", "lr").fit(texts, labels)


def score_calls(model, calls, window=None, batch_size=128):
    scores = []
    for start in range(0, len(calls), batch_size):
        rows = calls[start:start+batch_size]
        contexts = [context_at(c.turns, i, window) for c in rows for i in range(1, len(c.turns)+1)]
        all_scores = model.decision_function(contexts)
        offset = 0
        for c in rows:
            n = len(c.turns)
            scores.append(np.asarray(all_scores[offset:offset+n], dtype=float))
            offset += n
    return scores


def threshold_for_budget(labels, scores, budget=.05):
    """Minimum observed threshold allowing at most floor(budget*N) negative alerts.

    An alert requires score strictly greater than threshold. Ties are
    conservatively excluded. Threshold uses entire negative-call trajectories.
    """
    if not 0 <= budget < 1:
        raise ValueError("Budget must be in [0,1)")
    neg = sorted((float(np.max(s)) for y, s in zip(labels, scores) if y == 0),
                 reverse=True)
    if not neg or not np.all(np.isfinite(neg)):
        raise ValueError("Need finite scores from negative development calls")
    return neg[math.floor(budget * len(neg))]


def first_alert(scores, threshold):
    hits = np.flatnonzero(np.asarray(scores) > threshold)
    return int(hits[0]) + 1 if len(hits) else None


def metrics(calls, scores, threshold):
    if len(calls) != len(scores) or any(len(c.turns) != len(s) for c, s in zip(calls, scores)):
        raise ValueError("Score alignment mismatch")
    if any(c.label not in (0, 1) for c in calls):
        raise ValueError("Binary labeled calls required")
    hits = [first_alert(s, threshold) for s in scores]
    pos = [(len(c.turns), h) for c, h in zip(calls, hits) if c.label == 1]
    neg = [(len(c.turns), h) for c, h in zip(calls, hits) if c.label == 0]
    def rates(rows):
        return {str(f): sum(h is not None and h <= prefix_end(n, f) for n,h in rows)/len(rows)
                if rows else None for f in FRACTIONS}
    detected = [h/n for n,h in pos if h is not None]
    detected_turns = [h for _,h in pos if h is not None]
    return {"n": len(calls), "positive": len(pos), "negative": len(neg),
            "cumulative_positive_alert_rate": rates(pos), "cumulative_negative_alert_rate": rates(neg),
            "median_first_alert_turn_fraction_detected_only": float(np.median(detected)) if detected else None,
            "median_first_alert_turn_detected_only": float(np.median(detected_turns)) if detected_turns else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--icfd", type=Path, required=True)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    outer, holdout = split_calls(load_icfd(args.icfd))
    i,j = next(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=43)
               .split(outer, [c.label for c in outer], [c.group for c in outer]))
    train, dev = [outer[k] for k in i], [outer[k] for k in j]
    for a,b in ((train, dev), (train, holdout), (dev, holdout)):
        check_overlap(a,b)
        if {c.group for c in a} & {c.group for c in b}:
            raise ValueError("Scenario overlap")
    cohorts = {"development": dev, "group_holdout": holdout}
    if args.pilot:
        cohorts["pilot_previously_reviewed"] = load_pilot(args.pilot)
        check_overlap(train, cohorts["pilot_previously_reviewed"])
    results = []
    for name, prefix_training, window in (
        ("full_trained", False, None),
        ("prefix_trained", True, None),
        ("prefix_trained_last8", True, 8),
    ):
        print(f"Training {name}", flush=True)
        model = train_model(train, prefix_training, window)
        dev_scores = score_calls(model, dev, window)
        threshold = threshold_for_budget([c.label for c in dev], dev_scores)
        for cohort, rows in cohorts.items():
            scores = dev_scores if cohort == "development" else score_calls(model, rows, window)
            results.append({"model": name, "cohort": cohort, "threshold": threshold,
                            **metrics(rows, scores, threshold)})
        print(f"Finished {name}", flush=True)
    result = {"protocol": "Causal prefix classification of eventual reference verdict; "
              "strict threshold calibrated on negative development call maxima",
              "negative_alert_budget": .05, "train_n": len(train), "dev_n": len(dev),
              "holdout_n": len(holdout), "fractions": FRACTIONS,
              "train_groups": len({c.group for c in train}),
              "dev_groups": len({c.group for c in dev}),
              "holdout_groups": len({c.group for c in holdout}), "metrics": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
