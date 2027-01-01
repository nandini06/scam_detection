"""Reproduce matched LLM results from aggregate-only input; no network or private data."""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path

MODELS = ("openai", "claude", "deepseek", "tfidf")
COHORTS = ("pilot", "icfd")
CONTEXTS = ("full", "last8")
NAMES = {"openai": "GPT-6.2 Sol", "claude": "Claude Sonnet 5.6",
         "deepseek": "DeepSeek Flash", "tfidf": "TF-IDF + LR"}
VERDICTS = ("SCAM", "LEGITIMATE", "UNCERTAIN", "INVALID", "MISSING")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact_p(full_only, short_only):
    """Two-sided exact McNemar p-value (nominal, independent pairs assumption)."""
    n = full_only + short_only
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(full_only, short_only)+1)) / 2**n)


def holm(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    out = [0.] * len(values)
    running = 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., (len(values)-rank)*values[i]))
        out[i] = running
    return out


def wilson(k, n):
    """Nominal 95% Wilson interval; not adjusted for scenario dependence."""
    if not n:
        return None, None
    z = 1.959963984540054
    p = k/n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n))/denominator
    radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/denominator
    return max(0., center-radius), min(1., center+radius)


def analyze(directory):
    directory = Path(directory)
    manifest = json.loads((directory/"manifest.json").read_text())
    plan = manifest["benchmark_plan"]
    rows, pairs, usage = [], [], []
    for key in MODELS:
        path = directory/(key+".metrics.json")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == manifest["aggregate_sha256"][path.name],
                f"Input hash mismatch: {key}")
        obj = json.loads(path.read_text())
        cells = {(r["cohort"], r["context"]): r for r in obj["metrics"]}
        require(len(cells) == len(obj["metrics"]) == 4 and
                set(cells) == {(c,v) for c in COHORTS for v in CONTEXTS}, "Unexpected cells")
        for (c,v), r in cells.items():
            n, pos, neg = r["n"], r["positive"], r["negative"]
            counts = {k:r["verdict_counts"].get(k,0) for k in VERDICTS}
            tp, tn, fp = r["tp"], r["tn"], r["fp"]
            wrong_clear = counts["LEGITIMATE"]-tn
            pos_unresolved = pos-tp-wrong_clear
            neg_unresolved = neg-tn-fp
            require(n == plan["calls_by_cohort"][c] and pos == plan["reference_labels"][c]["1"]
                    and neg == plan["reference_labels"][c]["0"] and n == pos+neg, "Reference mismatch")
            require(set(r["verdict_counts"]) <= set(VERDICTS) and sum(counts.values()) == n
                    and min(*counts.values(),tp,tn,fp,wrong_clear,pos_unresolved,neg_unresolved) >= 0
                    and counts["SCAM"] == tp+fp
                    and pos_unresolved+neg_unresolved == sum(counts[k] for k in VERDICTS[2:]), "Count mismatch")
            require(counts["MISSING"] == 0, "Incomplete run")
            f1 = (2*tp/(tp+fp+pos)+2*tn/(tn+wrong_clear+neg))/2
            for field,value in {"strict_accuracy":(tp+tn)/n,"coverage":(counts["SCAM"]+counts["LEGITIMATE"])/n,
                                "macro_f1_abstention_penalized":f1,"positive_alert_recall":tp/pos,
                                "negative_alert_rate":fp/neg,"negative_clear_rate":tn/neg}.items():
                require(math.isclose(r[field],value,abs_tol=1e-12),f"Metric mismatch: {field}")
            for field in ("input_tokens","output_tokens","latency_ms"):
                require(r[field]["observed_n"] == (n if key != "tfidf" else 0), "Usage count mismatch")
            recall_lo,recall_hi = wilson(tp,pos)
            fp_lo,fp_hi = wilson(fp,neg)
            rows.append(dict(model=key,model_id=obj["model"],cohort=c,context=v,n=n,positive=pos,negative=neg,
                             tp=tp,tn=tn,fp=fp,positive_wrong_clear=wrong_clear,
                             positive_unresolved=pos_unresolved,negative_unresolved=neg_unresolved,
                             uncertain=counts["UNCERTAIN"],invalid=counts["INVALID"],missing=counts["MISSING"],
                             accuracy=r["strict_accuracy"],macro_f1=f1,recall=tp/pos,negative_alert=fp/neg,
                             negative_clear=tn/neg,coverage=r["coverage"],recall_ci_low=recall_lo,
                             recall_ci_high=recall_hi,negative_alert_ci_low=fp_lo,negative_alert_ci_high=fp_hi,
                             input_tokens=r["input_tokens"]["sum"],output_tokens=r["output_tokens"]["sum"],
                             median_latency_ms=r["latency_ms"]["median"]))
        for c in COHORTS:
            p = obj["paired_correctness"][c]
            b, f, s, z = (p.get(k,0) for k in ("both_correct","full_only","last8_only","neither_correct"))
            n = cells[c,"full"]["n"]
            require(b+f+s+z == n and min(b,f,s,z)>=0,"Invalid pair totals")
            require(b+f == cells[c,"full"]["tp"]+cells[c,"full"]["tn"] and
                    b+s == cells[c,"last8"]["tp"]+cells[c,"last8"]["tn"],"Pair/accuracy mismatch")
            pairs.append(dict(model=key,cohort=c,n=n,both_correct=b,full_only=f,last8_only=s,
                              neither_correct=z,accuracy_delta=(f-s)/n,p_nominal=exact_p(f,s)))
        if key != "tfidf":
            total_in = sum(r["input_tokens"]["sum"] for r in cells.values())
            total_out = sum(r["output_tokens"]["sum"] for r in cells.values())
            run = manifest["hosted_run"][key]
            n = sum(r["n"] for r in cells.values())
            require(n == run["completed"] == plan["requests_per_model"], "Completion mismatch")
            cost=(Decimal(total_in)*Decimal(run["input_rate_per_million"])+
                  Decimal(total_out)*Decimal(run["output_rate_per_million"]))/Decimal(1_000_000)
            require(cost == Decimal(run["estimated_cost_usd"]), "Cost mismatch")
            usage.append(dict(model=key,requests=n,input_tokens=total_in,output_tokens=total_out,
                              estimated_cost_usd=str(cost)))
    for p,adj in zip(pairs,holm([p["p_nominal"] for p in pairs])):
        p["p_holm_nominal"]=adj
    return rows,pairs,usage


def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def figures(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    table={(r["model"],r["cohort"],r["context"]):r for r in rows}
    colors=["#215b8e","#d35738"]
    with plt.rc_context({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"ps.fonttype":42}):
        fig, axes = plt.subplots(1,2,figsize=(8.0,3.1),sharey=True,layout="constrained")
        x=np.arange(len(MODELS))
        for ax,cohort in zip(axes,COHORTS):
            for i,variant in enumerate(CONTEXTS):
                rates=[100*table[m,cohort,variant]["recall"] for m in MODELS]
                ax.bar(x+(i-.5)*.34,rates,.34,color=colors[i],label=("Full" if i==0 else "Last 8"),
                       edgecolor="black",linewidth=.3)
            ax.set_title("Reviewed pilot (90 positives)" if cohort=="pilot" else "ICFD (33 positives)")
            ax.set_xticks(x,["GPT","Claude","DeepSeek","TF-IDF"],rotation=20,ha="right")
            ax.set_ylim(0,105); ax.grid(axis="y",alpha=.2); ax.set_axisbelow(True)
        axes[0].set_ylabel("Positive alert recall (%)")
        axes[1].legend(loc="lower right",frameon=False)
        fig.savefig(output/"context_recall.pdf",bbox_inches="tight")
        plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(8,3.2),sharey=True,layout="constrained")
        for ax,cohort in zip(axes,COHORTS):
            for i,m in enumerate(MODELS):
                r=table[m,cohort,"full"]
                parts=[r["tp"]/r["positive"],r["positive_wrong_clear"]/r["positive"],r["positive_unresolved"]/r["positive"]]
                bottom=0
                for v,color,label in zip(parts,["#26734d","#b74040","#a5a5a5"],["Alert","Wrong clearance","Unresolved"]):
                    ax.bar(i,100*v,bottom=100*bottom,color=color,edgecolor="white",label=label if i==0 else None)
                    bottom+=v
            ax.set_title("Reviewed pilot" if cohort=="pilot" else "ICFD")
            ax.set_xticks(x,["GPT","Claude","DeepSeek","TF-IDF"],rotation=20,ha="right")
            ax.set_ylim(0,100)
        axes[0].set_ylabel("Reference-positive calls (%)")
        axes[1].legend(loc="lower right",frameon=True,fontsize=8)
        fig.savefig(output/"positive_outcomes.pdf",bbox_inches="tight")
        plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path(__file__).parent/"llm")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--figures",action="store_true")
    a=p.parse_args()
    rows,pairs,usage=analyze(a.input)
    a.output.mkdir(parents=True,exist_ok=True)
    for name,data in (("metrics",rows),("paired_context",pairs),("usage",usage)):
        write_csv(a.output/(name+".csv"),data)
    if a.figures:
        figures(rows,a.output)
    print(f"Verified {len(rows)} metric cells, {len(pairs)} paired comparisons, {sum(r['requests'] for r in usage)} hosted predictions.")

if __name__=="__main__":
    main()
