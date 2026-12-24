"""Run fixed, training-only classical baselines on prepared cohorts.

No model APIs or embedding downloads. The lexical kNN baseline is not FAISS RAG.
Use --split validation before final test scoring; no parameter tuning here.
"""
from __future__ import annotations

import argparse
import csv
import json
import hashlib
import re
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

LABELS = ("SAFE", "RISKY")
MARKERS = re.compile(r"\[Exchange \d+ - (current|response)\]")
COHORTS = ("primary_3", "context_1", "context_3", "context_5")


def metrics(gold, predicted):
    if not gold or len(gold) != len(predicted):
        raise ValueError("Invalid aligned predictions")
    tp = sum(a == b == "RISKY" for a,b in zip(gold,predicted))
    tn = sum(a == b == "SAFE" for a,b in zip(gold,predicted))
    fp = sum(a == "SAFE" and b == "RISKY" for a,b in zip(gold,predicted))
    fn = sum(a == "RISKY" and b == "SAFE" for a,b in zip(gold,predicted))
    if tp+tn+fp+fn != len(gold):
        raise ValueError("Expected binary labels")
    ratio = lambda a,b: a/b if b else None
    return {"n":len(gold),"tp":tp,"tn":tn,"fp":fp,"fn":fn,
            "accuracy":ratio(tp+tn,len(gold)),"precision":ratio(tp,tp+fp),
            "recall":ratio(tp,tp+fn),"f1":ratio(2*tp,2*tp+fp+fn),
            "false_positive_rate":ratio(fp,fp+tn),"coverage":1.0}


def clean(text):
    return MARKERS.sub(r"\1:", text)


def evaluate(train, targets):
    if not train or not targets:
        raise ValueError("Train and evaluation cohorts must not be empty")
    train = sorted(train,key=lambda x:x["endpoint_id"])
    targets = sorted(targets,key=lambda x:x["endpoint_id"])
    y = [w["proposed_label"] for w in train]
    gold = [w["proposed_label"] for w in targets]
    if set(y) != set(LABELS) or set(gold) != set(LABELS):
        raise ValueError("Both classes required in every cohort")
    # Leakage checks are repeated independently at evaluation.
    for key in ("conversation_id","scenario_group","duplicate_text","endpoint_id"):
        if set(w[key] for w in train) & set(w[key] for w in targets):
            raise ValueError(f"Leakage between train and targets: {key}")
    vectorizer = TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
    a = vectorizer.fit_transform([clean(w["chunk_text"]) for w in train])
    b = vectorizer.transform([clean(w["chunk_text"]) for w in targets])
    classifier = LogisticRegression(C=1,max_iter=1000,random_state=42)
    classifier.fit(a,y)
    majority = min(LABELS,key=lambda label:(-Counter(y)[label],label))
    predictions = {"majority": [majority]*len(targets),
                   "tfidf_logistic": classifier.predict(b).tolist()}
    # The TF-IDF vectors are L2 normalized; dot product is cosine similarity.
    similarity = (b @ a.T).toarray()
    for k in (1,3):
        if len(train) < k:
            raise ValueError(f"Need {k} training samples for kNN")
        result = []
        for scores in similarity:
            indices = np.argsort(-scores,kind="stable")[:k]
            vote = Counter(y[i] for i in indices)
            result.append(min(LABELS,key=lambda label:(-vote[label],label)))
        predictions[f"tfidf_knn{k}"] = result
    records = []
    for model,preds in predictions.items():
        for w,pred in zip(targets,preds):
            records.append({"model":model,"endpoint_id":w["endpoint_id"],
                            "conversation_id":w["conversation_id"],"gold":w["proposed_label"],
                            "predicted":pred})
    return {m:metrics(gold,preds) for m,preds in predictions.items()},records


def run(prepared, out, split):
    manifest = json.loads((prepared/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "conservative_policy_operator_accepted":
        raise ValueError("Prepared cohort manifest not accepted")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory not empty: {out}")
    results, rows = {}, []
    for name in COHORTS:
        path = prepared/f"{name}.csv"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["cohort_sha256"][name]:
            raise ValueError(f"Prepared cohort checksum does not match manifest: {name}")
        with path.open(encoding="utf-8",newline="") as f:
            data = list(csv.DictReader(f))
        train = [w for w in data if w["split"]=="train"]
        targets = [w for w in data if w["split"]==split]
        if len(targets) != manifest["cohorts"][name][split]["endpoints"]:
            raise ValueError("Prepared data disagree with manifest counts")
        summary, predictions = evaluate(train,targets)
        results[name] = summary
        rows.extend(dict(r,cohort=name,split=split) for r in predictions)
    out.mkdir(parents=True,exist_ok=True)
    report = {"split":split,"seed":manifest["seed"],"source_sha256":manifest["source_sha256"],
              "scenario_map_sha256":manifest["scenario_map_sha256"],
              "sklearn_version":sklearn.__version__,"numpy_version":np.__version__,
              "configuration":{"ngrams":[1,2],"sublinear_tf":True,"logistic_C":1,
                               "logistic_max_iter":1000,"random_state":42},
              "results":results}
    (out/"baseline_metrics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    with (out/"baseline_predictions.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["cohort","split","model","endpoint_id","conversation_id","gold","predicted"])
        writer.writeheader();writer.writerows(rows)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared",type=Path,default=Path("research_artifacts/prepared_v1"))
    p.add_argument("--out-dir",type=Path,default=Path("research_artifacts/baselines_validation_v1"))
    p.add_argument("--split",choices=["validation","test"],default="validation")
    args=p.parse_args()
    print(json.dumps(run(args.prepared,args.out_dir,args.split),indent=2))


if __name__=="__main__":
    main()
