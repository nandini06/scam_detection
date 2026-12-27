"""Offline cross-source and scenario-holdout experiment CLI."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .data import Call, digest, load_callcenter, load_external_positive, load_icfd, load_pilot


def features(call: Call) -> list[float]:
    a = np.asarray([len(t.split()) for t in call.turns])
    return [len(a), float(a.sum()), float(a.mean()), float(a.std())]


def inputs(calls, kind):
    return [features(c) if kind == "structure" else c.text for c in calls]


def build(kind, algorithm):
    vector = {
        "word": lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=150000),
        "char": lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                       min_df=2, max_features=150000),
        "structure": StandardScaler,
    }[kind]()
    classifier = (LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=2000)
                  if algorithm == "lr" else LinearSVC(class_weight="balanced", random_state=42))
    return make_pipeline(vector, classifier)


def evaluate_predictions(calls, pred, scores):
    """Only compute two-class metrics when both reference classes are present."""
    indexes = [i for i, c in enumerate(calls) if c.label is not None]
    y = [calls[i].label for i in indexes]
    p = [int(pred[i]) for i in indexes]
    result = {"n": len(calls), "alerts": int(sum(pred)), "alert_rate": float(np.mean(pred)),
              "labeled": len(y), "reference_positive": sum(y), "reference_negative": len(y) - sum(y)}
    if y:
        tn, fp, fn, tp = map(int, confusion_matrix(y, p, labels=[0, 1]).ravel())
        result.update(tn=tn, fp=fp, fn=fn, tp=tp, recall=tp/(tp+fn) if tp+fn else None,
                      labeled_negative_alert_rate=fp/(fp+tn) if fp+tn else None)
        if tn+fp and tp+fn:
            result.update(macro_f1=float(f1_score(y, p, average="macro")),
                          balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,
                          roc_auc=float(roc_auc_score(y, [scores[i] for i in indexes])))
    return result


def check_overlap(train, test):
    if {c.uid for c in train} & {c.uid for c in test} or {digest(c.text) for c in train} & {digest(c.text) for c in test}:
        raise ValueError("Training/evaluation overlap")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--icfd", type=Path)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--external-positive", type=Path)
    p.add_argument("--callcenter", type=Path, nargs="*")
    p.add_argument("--callcenter-review", type=Path)
    p.add_argument("--train-on", choices=["icfd", "pilot", "icfd-group"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", action="append", choices=["word:lr", "word:svm", "char:lr", "structure:lr"])
    p.add_argument("--include-official-test", action="store_true")
    args = p.parse_args()
    icfd = load_icfd(args.icfd) if args.icfd else []
    pilot = load_pilot(args.pilot) if args.pilot else []
    groups = defaultdict(list)
    train = [c for c in icfd if c.split == "train"] if args.train_on.startswith("icfd") else pilot
    if args.train_on == "icfd-group":
        y = [c.label for c in train]
        i, j = next(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
                    .split(train, y, [c.group for c in train]))
        groups["icfd_group_holdout"] = [train[k] for k in j]
        train = [train[k] for k in i]
        assert not {c.group for c in train} & {c.group for c in groups["icfd_group_holdout"]}
    if not train or {c.label for c in train} != {0, 1}:
        p.error("Supply a training cohort with both classes")
    for c in icfd:
        if c.split == "validation" or (args.include_official_test and c.split in ("test", "cross_domain")):
            groups["icfd_" + c.split].append(c)
    if args.train_on != "pilot" and pilot:
        groups["pilot_previously_reviewed"] = pilot
    if args.external_positive:
        for c in load_external_positive(args.external_positive):
            groups[c.source].append(c)
    if args.callcenter:
        groups["callcenter"] = load_callcenter(args.callcenter, args.callcenter_review)
    if not groups:
        p.error("No evaluation cohort")
    results = []
    for spec in args.model or ["word:lr", "word:svm", "char:lr", "structure:lr"]:
        kind, alg = spec.split(":")
        model = build(kind, alg)
        model.fit(inputs(train, kind), [c.label for c in train])
        for cohort, calls in groups.items():
            check_overlap(train, calls)
            # Undiarized calls have no meaningful structural turn features.
            if kind == "structure" and cohort == "callcenter":
                continue
            x = inputs(calls, kind)
            pred = model.predict(x)
            scores = model.decision_function(x)
            results.append({"train_on": args.train_on, "train_n": len(train), "model": spec,
                            "cohort": cohort, "references": sorted({c.reference for c in calls}),
                            **evaluate_predictions(calls, pred, scores)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
