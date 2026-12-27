"""Calibrate a two-stage context policy using only scenario-disjoint development calls."""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .data import load_icfd, load_external_positive, load_pilot
from .evaluate import build, evaluate_predictions, check_overlap
def split_calls(calls):
    train = [c for c in calls if c.split == "train"]
    i,j = next(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
               .split(train, [c.label for c in train], [c.group for c in train]))
    return [train[k] for k in i], [train[k] for k in j]


def short_text(calls, window):
    return [" ".join(c.turns[-window:]) for c in calls]


def policy_scores(short, full, neg_margin, pos_margin, short_words, full_words):
    """Score a short context first; expand uncertain decisions to full history."""
    short, full = np.asarray(short), np.asarray(full)
    escalate = ~((short <= -neg_margin) | (short >= pos_margin))
    return np.where(escalate, full, short), np.asarray(short_words) + escalate*np.asarray(full_words), escalate


def rates(labels, scores):
    y, p = np.asarray(labels), np.asarray(scores) > 0
    if set(y) != {0, 1}:
        raise ValueError("Calibration requires both reference classes")
    return float(p[y == 1].mean()), float(p[y == 0].mean())


def choose_policy(y, short_scores, full, short_words, full_words, tolerance=.02):
    """Search a fixed grid on development only; prefer full if no savings."""
    recall, fpr = rates(y, full)
    best = {"window": None, "mean_words": float(np.mean(full_words)),
            "dev_recall": recall, "dev_negative_alert_rate": fpr}
    for window in sorted(short_scores):
        for nm, pm in product([.25,.5,1.,2.,4.,8.], repeat=2):
            s, cost, _ = policy_scores(short_scores[window], full, nm, pm,
                                       short_words[window], full_words)
            rec, fp = rates(y, s)
            if rec >= recall-tolerance and fp <= fpr+tolerance and cost.mean() < best["mean_words"]:
                best = {"window": window, "negative_margin": nm, "positive_margin": pm,
                        "mean_words": float(cost.mean()), "dev_recall": rec, "dev_negative_alert_rate": fp}
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--icfd", type=Path, required=True)
    p.add_argument("--external-positive", type=Path)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    outer, holdout = split_calls(load_icfd(args.icfd))
    i,j = next(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=43)
               .split(outer, [c.label for c in outer], [c.group for c in outer]))
    train, dev = [outer[k] for k in i], [outer[k] for k in j]
    cohorts = {"development": dev, "group_holdout": holdout}
    if args.external_positive:
        for c in load_external_positive(args.external_positive):
            cohorts.setdefault(c.source, []).append(c)
    if args.pilot:
        cohorts["pilot_previously_reviewed"] = load_pilot(args.pilot)
    for a,b in [(train,dev),(train,holdout),(dev,holdout)]:
        check_overlap(a,b)
        if {c.group for c in a}&{c.group for c in b}:
            raise ValueError("Scenario overlap")
    for name, rows in cohorts.items():
        check_overlap(train,rows)
    # Train each classifier on the same context representation used at inference.
    full_model = build("word","lr").fit([c.text for c in train],[c.label for c in train])
    short_models = {k: build("word","lr").fit(short_text(train,k),[c.label for c in train])
                    for k in (1,2,4,8)}
    def prepare(rows):
        full_text=[c.text for c in rows]; full=full_model.decision_function(full_text)
        fw=np.array([len(t.split()) for t in full_text])
        ss,sw={},{}
        for k,m in short_models.items():
            t=short_text(rows,k);ss[k]=m.decision_function(t);sw[k]=np.array([len(x.split()) for x in t])
        return full,fw,ss,sw
    full,fw,ss,sw=prepare(dev)
    selected = choose_policy([c.label for c in dev],ss,full,sw,fw)
    results=[]
    for name, rows in cohorts.items():
        full,fw,ss,sw=prepare(rows)
        def add(policy,s,cost,passes):
            results.append({"cohort":name,"policy":policy,"mean_words":float(np.mean(cost)),
                            "mean_passes":float(np.mean(passes)),
                            **evaluate_predictions(rows,np.asarray(s)>0,s)})
        add("full",full,fw,1)
        for k in ss:
            add(f"last_{k}",ss[k],sw[k],1)
        k=selected["window"]
        if k is None:
            add("adaptive_selected",full,fw,1)
        else:
            s,cost,escalate=policy_scores(ss[k],full,selected["negative_margin"],
                                           selected["positive_margin"],sw[k],fw)
            add("adaptive_selected",s,cost,1+escalate)
    result={"protocol":"3-way scenario-disjoint split of official train; context-specific lexical models; no official test tuning",
            "train_n":len(train),"development_n":len(dev),"holdout_n":len(holdout),
            "train_groups":len({c.group for c in train}),"dev_groups":len({c.group for c in dev}),
            "holdout_groups":len({c.group for c in holdout}),"dev_tolerance":.02,
            "selected":selected,"metrics":results}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as f:json.dump(result,f,indent=2)


if __name__=="__main__":
    main()
