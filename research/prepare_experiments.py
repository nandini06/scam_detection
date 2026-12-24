"""Prepare deterministic, leakage-audited cohorts without network/model calls.

Run from repo root after examining the scenario map and label policy:
    python research/prepare_experiments.py --accept-conservative-policy
The original data and archived outputs are never modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .dataset_audit import (audit_rows, candidate_windows, digest, duplicate_candidates, load_csv, write_csv)
else:
    from dataset_audit import (audit_rows, candidate_windows, digest, duplicate_candidates, load_csv, write_csv)

SPLITS = ("train", "validation", "test")
RATIOS = (.70, .15, .15)
LABELS = ("SAFE", "RISKY")
SIZES = (1, 3, 5)
FIELDS = ["chunk_id", "conversation_id", "endpoint_id", "start_step", "end_step",
          "num_exchange_rows", "row_ids", "chunk_text", "proposed_label",
          "supervised_eligible", "duplicate_text", "scenario_family", "scenario_group",
          "split"]


class Union:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def merge(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)

    def components(self):
        groups = defaultdict(list)
        for x in self.parent:
            groups[self.find(x)].append(x)
        return {k: sorted(v) for k, v in sorted(groups.items())}


def load_families(path, conversation_ids, quarantined):
    data = json.loads(path.read_text(encoding="utf-8"))
    family_of = {}
    for family, members in data["families"].items():
        if not family or not members:
            raise ValueError("Empty scenario family")
        for cid in map(str, members):
            if cid in family_of:
                raise ValueError(f"Duplicate family assignment: {cid}")
            family_of[cid] = family
    declared = set(map(str, data["quarantined_conversation_ids"]))
    if declared != quarantined or set(family_of) != conversation_ids - quarantined:
        raise ValueError("Scenario family map does not agree with current source/quarantine")
    return family_of


def exact_dedup(cohorts, endpoints):
    """Across aligned cohorts, drop redundant exact texts consistently.

    When identical text has conflicting labels anywhere in a connected component,
    exclude every member; never choose a preferred label. A component with
    agreement retains the lowest source row ID. Connected matches across lengths
    are intentionally conservative.
    """
    endpoints = set(endpoints)
    union = Union(endpoints)
    for cohort in cohorts:
        by_text = defaultdict(list)
        for eid in sorted(endpoints):
            text = cohort[eid]["duplicate_text"]
            if not text:
                raise ValueError(f"Empty normalized window: {eid}")
            by_text[text].append(eid)
        for matches in by_text.values():
            for eid in matches[1:]:
                union.merge(matches[0], eid)
    retained, dropped = set(), []
    first = cohorts[0]
    for members in union.components().values():
        labels = {first[e]["proposed_label"] for e in members}
        if len(labels) > 1:
            dropped.extend({"endpoint_id": e, "reason": "exact_text_label_conflict",
                            "retained_endpoint_id": ""} for e in members)
        else:
            retained.add(members[0])
            dropped.extend({"endpoint_id": e, "reason": "redundant_exact_text",
                            "retained_endpoint_id": members[0]} for e in members[1:])
    return retained, sorted(dropped, key=lambda x: x["endpoint_id"])


def group_conversations(family_of, pairs):
    """Union all same-family IDs and every flagged exact/near match."""
    union = Union(family_of)
    batches = defaultdict(list)
    for cid, family in sorted(family_of.items()):
        batches[family].append(cid)
    for members in batches.values():
        for cid in members[1:]:
            union.merge(members[0], cid)
    for pair in pairs:
        union.merge(pair["conversation_a"], pair["conversation_b"])
    group_of, members_of = {}, {}
    for members in union.components().values():
        name = "+".join(sorted({family_of[cid] for cid in members}))
        members_of[name] = members
        for cid in members:
            group_of[cid] = name
    return group_of, members_of


def stratified_group_assignment(windows, group_of, seed=42, trials=20000):
    """Select from seeded assignments by size/class balance only (no predictions)."""
    if trials < 1:
        raise ValueError("trials must be positive")
    counts = defaultdict(Counter)
    for w in windows:
        counts[group_of[w["conversation_id"]]][w["proposed_label"]] += 1
    groups = sorted(counts)
    if len(groups) < 6:
        raise ValueError("At least six active groups required for three splits")
    total = Counter(w["proposed_label"] for w in windows)
    if any(not total[label] for label in LABELS):
        raise ValueError("Both binary labels are required")
    rng = random.Random(seed)
    best = None
    for _ in range(trials):
        choices = rng.choices(SPLITS, weights=RATIOS, k=len(groups))
        if any(choices.count(s) < 2 for s in SPLITS):
            continue
        sums = {s: Counter() for s in SPLITS}
        for group, split in zip(groups, choices):
            sums[split].update(counts[group])
        if any(not sums[s][label] for s in SPLITS for label in LABELS):
            continue
        # Relative squared error against class-specific split targets.
        score = sum(((sums[s][label] - total[label] * ratio) /
                     max(1, total[label] * ratio)) ** 2
                    for s, ratio in zip(SPLITS, RATIOS) for label in LABELS)
        candidate = (score, tuple(choices))
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise ValueError("No balanced grouped split found; inspect scenario families")
    return dict(zip(groups, best[1])), best[0]


def verify_cohort(records):
    """No IDs, groups or exact normalized text can cross split boundaries."""
    if len({w["endpoint_id"] for w in records}) != len(records):
        raise ValueError("Repeated endpoint")
    for key in ("conversation_id", "scenario_group", "duplicate_text"):
        seen = {}
        for w in records:
            if key == "duplicate_text" and not w[key]:
                raise ValueError("Empty normalized text")
            if w[key] in seen and seen[w[key]] != w["split"]:
                raise ValueError(f"Cross-split leakage in {key}: {w[key]}")
            seen[w[key]] = w["split"]


def cohort_stats(records):
    return {s: {"endpoints": sum(w["split"] == s for w in records),
                "labels": dict(Counter(w["proposed_label"] for w in records if w["split"] == s)),
                "conversation_ids": len({w["conversation_id"] for w in records if w["split"] == s}),
                "groups": len({w["scenario_group"] for w in records if w["split"] == s})}
            for s in SPLITS}


def prepare(raw_path, families_path, out, seed=42, trials=20000):
    raw = load_csv(raw_path)
    rows, quarantined, raw_summary = audit_rows(raw)
    ids = {r["CONVERSATION_ID"] for r in rows}
    family_of = load_families(families_path, ids, quarantined)
    all_windows = {size: candidate_windows(rows, quarantined, size) for size in SIZES}
    eligible = {size: {w["endpoint_id"]: w for w in ws
                       if w["num_exchange_rows"] == size and w["supervised_eligible"]}
                for size, ws in all_windows.items()}
    primary_all = set(eligible[3])
    matched_all = set.intersection(*(set(eligible[s]) for s in SIZES))
    # Group across all 3-exchange audit candidates (including ambiguous endpoints),
    # plus the matched 1- and 5-exchange query candidates.
    pairs = []
    for size in SIZES:
        candidates = (all_windows[3] if size == 3 else
                      [eligible[size][e] for e in sorted(matched_all)])
        pairs.extend(dict(p, window_size=size) for p in duplicate_candidates(candidates))
    group_of, members_of = group_conversations(family_of, pairs)
    primary, primary_drop = exact_dedup([eligible[3]], primary_all)
    matched, matched_drop = exact_dedup([eligible[s] for s in SIZES], primary & matched_all)
    assignment, objective = stratified_group_assignment(
        [eligible[3][e] for e in sorted(primary)], group_of, seed, trials)
    cohorts = {"primary_3": (3, primary),
               **{f"context_{s}": (s, matched) for s in SIZES}}
    built = {}
    for name, (size, endpoints) in cohorts.items():
        data = []
        for eid in sorted(endpoints):
            w = dict(eligible[size][eid])
            cid = w["conversation_id"]
            group = group_of[cid]
            w.update(scenario_family=family_of[cid], scenario_group=group, split=assignment[group])
            data.append(w)
        verify_cohort(data)
        if any(not any(w["split"] == s and w["proposed_label"] == label for w in data)
               for s in SPLITS for label in LABELS):
            raise ValueError(f"{name}: one split lacks a class; inspect grouping before inference")
        built[name] = data
    # Verify aligned matched cohort memberships, labels and splits exactly.
    alignment = lambda name: [(w["endpoint_id"], w["proposed_label"], w["split"]) for w in built[name]]
    if not alignment("context_1") == alignment("context_3") == alignment("context_5"):
        raise ValueError("Mismatched context cohorts")
    # Near-match candidates also cannot cross splits when both groups are active.
    for p in pairs:
        if group_of[p["conversation_a"]] != group_of[p["conversation_b"]]:
            raise ValueError("Duplicate pair split across scenario groups")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    for name, data in built.items():
        write_csv(out/f"{name}.csv", data, FIELDS)
    write_csv(out/"excluded_exact_endpoints.csv",
              [dict(x, cohort="primary") for x in primary_drop] +
              [dict(x, cohort="context") for x in matched_drop],
              ["cohort","endpoint_id","reason","retained_endpoint_id"])
    write_csv(out/"duplicate_pairs.csv", pairs,
              ["window_size","chunk_a","chunk_b","conversation_a","conversation_b",
               "match_type","similarity","review_decision"])
    manifest = {
        "status": "conservative_policy_operator_accepted",
        "source_sha256": digest(raw_path), "scenario_map_sha256": digest(families_path),
        "scenario_mapping_note": "Proposed thematic categories from transcript inspection; not independent annotation.",
        "seed": seed, "trials": trials, "target_split_ratios": dict(zip(SPLITS, RATIOS)),
        "split_size_class_objective": objective,
        "raw_rows": len(rows), "quarantined_conversation_ids": sorted(quarantined,key=int),
        "excluded_unresolved_label_rows": raw_summary["proposed_labels"].get("REVIEW",0),
        "group_count_including_inactive": len(members_of),
        "active_group_assignment": assignment, "group_conversation_ids": members_of,
        "duplicate_candidate_pairs": len(pairs), "near_match_threshold": .85,
        "primary_endpoints_before_exact_dedup": len(primary_all),
        "primary_exact_exclusions": len(primary_drop),
        "matched_endpoints_before_exact_dedup": len(matched_all),
        "matched_endpoints_after_primary_dedup": len(primary & matched_all),
        "matched_extra_exact_exclusions": len(matched_drop),
        "cohorts": {name: cohort_stats(data) for name, data in built.items()},
        "cohort_sha256": {name: digest(out/f"{name}.csv") for name in built},
        "limitations": [
            "Only explicit binary-normalizable endpoints are scored; unresolved endpoints may remain as antecedent text.",
            "Suspicious and potential-scam labels are operationally RISKY, not verified fraud.",
            "Ordering-conflicted IDs are quarantined, not reconstructed.",
            "Exact/near matching is conservative lexical matching, not guaranteed paraphrase exclusion.",
            "The same synthetic source was used in earlier exploratory experiments; not a fresh external holdout.",
            "Matched contexts use exactly 1, 3 and 5 exchanges at the same endpoint; primary uses exactly 3.",
        ],
    }
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=Path("data/raw/BETTER31.csv"))
    parser.add_argument("--families",type=Path,default=Path("research/scenario_families.json"))
    parser.add_argument("--out-dir",type=Path,default=Path("research_artifacts/prepared_v1"))
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--trials",type=int,default=20000)
    parser.add_argument("--accept-conservative-policy",action="store_true")
    args = parser.parse_args()
    if not args.accept_conservative_policy:
        parser.error("Review the explicit exclusion and scenario-group policies; then pass --accept-conservative-policy")
    root = args.out_dir.resolve()
    protected = (args.raw.resolve().parent, Path("outputs").resolve())
    if any(root == p or p in root.parents for p in protected):
        parser.error("Use separate research_artifacts output, not raw data or archived outputs")
    print(json.dumps(prepare(args.raw,args.families,args.out_dir,args.seed,args.trials),indent=2))


if __name__ == "__main__":
    main()
