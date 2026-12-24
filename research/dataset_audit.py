"""Offline, non-destructive audit for the conversational scam dataset.

Run from the repository root:
    python research/dataset_audit.py
Outputs are local review artifacts, not finalized training/test data.
Only Python 3.10+ standard library is required.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

FIELDS = ("CONVERSATION_ID", "CONVERSATION_STEP", "TEXT", "CONTEXT",
          "LABEL", "FEATURES", "ANNOTATIONS")
SAFE = {"safe", "neutral", "legitimate"}
RISKY = {"scam", "risky", "suspicious", "potential_scam",
         "slightly_suspicious", "highly_suspicious"}
STEP = re.compile(r"\[Step:\s*\d+\]", re.IGNORECASE)
WORD = re.compile(r"\w+", re.UNICODE)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_csv(path: Path) -> list[dict[str, str]]:
    """Reject structural errors; preserve raw values and positional IDs."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        if tuple(next(reader, ())) != FIELDS:
            raise ValueError(f"Unexpected CSV header: {path}")
        result = []
        for ordinal, values in enumerate(reader, 1):
            if len(values) != len(FIELDS):
                raise ValueError(f"Row {ordinal}: expected {len(FIELDS)} fields, got {len(values)}")
            row = dict(zip(FIELDS, values))
            try:
                cid, step = int(row["CONVERSATION_ID"]), int(row["CONVERSATION_STEP"])
            except ValueError as exc:
                raise ValueError(f"Row {ordinal}: invalid conversation or step ID") from exc
            if cid < 0 or step < 0:
                raise ValueError(f"Row {ordinal}: negative conversation or step ID")
            row["row_id"] = f"row_{ordinal:04d}"
            row["source_row_number"] = str(ordinal)
            result.append(row)
    if not result:
        raise ValueError("No data rows")
    return result


def label_policy(raw: str) -> tuple[str, str]:
    """Proposed endpoint label, never a silent default to SAFE."""
    normalized = re.sub(r"[\s-]+", "_", raw.strip().lower().strip("\"'").strip())
    if normalized in SAFE:
        return "SAFE", ""
    if normalized in RISKY:
        return "RISKY", ""
    if normalized == "scam_response":
        return "", "ambiguous_scam_response"
    if normalized in {"", "unknown", "uncertain"}:
        return "", "missing_or_uncertain"
    return "", "unrecognized_or_malformed_label"


def normalize_text(text: str) -> str:
    # Remove step markers and normalize formatting for duplicate comparison only.
    return " ".join(WORD.findall(STEP.sub(" ", text).casefold()))


def split_exchange(text: str) -> tuple[str, str]:
    parts = STEP.split(" ".join(text.split()), maxsplit=1)
    return parts[0].strip(), parts[1].strip() if len(parts) > 1 else ""


def audit_rows(rows: list[dict]) -> tuple[list[dict], set[str], dict]:
    counts = Counter((r["CONVERSATION_ID"], r["CONVERSATION_STEP"]) for r in rows)
    repeated = {cid for (cid, step), count in counts.items() if count > 1}
    groups = defaultdict(list)
    for row in rows:
        groups[row["CONVERSATION_ID"]].append(int(row["CONVERSATION_STEP"]))
    # Never infer episode boundaries from a repeated or non-monotonic step.
    ambiguous_order = {
        cid for cid, steps in groups.items()
        if any(b != a + 1 for a, b in zip(steps, steps[1:]))
    }
    quarantined = repeated | ambiguous_order
    annotated = []
    for row in rows:
        item = dict(row)
        label, reason = label_policy(row["LABEL"])
        reasons = [reason] if reason else []
        if row["CONVERSATION_ID"] in quarantined:
            reasons.append("conversation_order_review")
        if not row["TEXT"].strip():
            reasons.append("empty_text")
        item.update(proposed_label=label, review_reasons="|".join(reasons),
                    conversation_quarantined=row["CONVERSATION_ID"] in quarantined)
        annotated.append(item)
    summary = {
        "rows": len(rows),
        "conversation_ids": len(groups),
        "repeated_conversation_step_excess_rows": sum(n - 1 for n in counts.values() if n > 1),
        "repeated_conversation_step_keys": sum(n > 1 for n in counts.values()),
        "quarantined_conversation_ids": sorted(quarantined, key=int),
        "raw_labels": dict(sorted(Counter(r["LABEL"].strip().lower() for r in rows).items())),
        "proposed_labels": dict(Counter(r["proposed_label"] or "REVIEW" for r in annotated)),
        "review_reasons": dict(Counter(reason for r in annotated
                                      for reason in r["review_reasons"].split("|") if reason)),
    }
    return annotated, quarantined, summary


def compare_versions(original: list[dict], modified: list[dict]) -> dict:
    """Compare by source position only after confirming unchanged row keys."""
    keys = ("CONVERSATION_ID", "CONVERSATION_STEP")
    same_keys = len(original) == len(modified) and all(
        all(a[k] == b[k] for k in keys) for a, b in zip(original, modified))
    result = {"original_rows": len(original), "modified_rows": len(modified),
              "same_ordered_conversation_step_keys": same_keys}
    if same_keys:
        result["changed_cells_by_column"] = {
            k: sum(a[k] != b[k] for a, b in zip(original, modified)) for k in FIELDS
        }
        result["changed_rows"] = sum(any(a[k] != b[k] for k in FIELDS)
                                     for a, b in zip(original, modified))
    return result


def candidate_windows(rows: list[dict], quarantined: set[str], size: int) -> list[dict]:
    """Generate windows only within unambiguous conversation sequences.

    All endpoints are retained for duplicate discovery; uncertain endpoints are not
    eligible as supervised examples. Unique endpoint IDs allow later context-size
    comparisons at matched endpoints. No labels or annotation metadata enter text.
    """
    if size < 1:
        raise ValueError("Window size must be positive")
    groups = defaultdict(list)
    for row in rows:
        if row["CONVERSATION_ID"] not in quarantined:
            groups[row["CONVERSATION_ID"]].append(row)
    result = []
    for cid, group in groups.items():
        # Match original window policy: full windows, one short window per short call.
        ends = list(range(size, len(group) + 1)) or [len(group)]
        for end in ends:
            window = group[max(0, end-size):end]
            endpoint = window[-1]
            pieces = []
            for row in window:
                current, response = split_exchange(row["TEXT"])
                if current:
                    pieces.append(f"[Exchange {row['CONVERSATION_STEP']} - current] {current}")
                if response:
                    pieces.append(f"[Exchange {row['CONVERSATION_STEP']} - response] {response}")
            result.append({
                "chunk_id": f"conv_{cid}_{window[0]['row_id']}_{endpoint['row_id']}",
                "conversation_id": cid,
                "endpoint_id": endpoint["row_id"],
                "start_step": window[0]["CONVERSATION_STEP"],
                "end_step": endpoint["CONVERSATION_STEP"],
                "num_exchange_rows": len(window),
                "row_ids": "|".join(row["row_id"] for row in window),
                "chunk_text": "\n".join(pieces),
                "proposed_label": endpoint["proposed_label"],
                "supervised_eligible": bool(endpoint["proposed_label"]) and bool(pieces)
                    and not any(not row["TEXT"].strip() for row in window),
                # Use raw transcript only; step labels are formatting, not content.
                "duplicate_text": normalize_text(" ".join(row["TEXT"] for row in window)),
            })
    assert len({w["chunk_id"] for w in result}) == len(result)
    return result


def shingles(text: str) -> set[tuple[str, ...]]:
    tokens = text.split()
    return {tuple(tokens[i:i+3]) for i in range(len(tokens)-2)}


def duplicate_candidates(windows: list[dict], threshold: float = .85) -> list[dict]:
    """Flag conservative candidate groups; a match is not ground truth."""
    if not 0 < threshold <= 1:
        raise ValueError("Similarity threshold must be in (0,1]")
    vectors = [shingles(w["duplicate_text"]) for w in windows]
    found = []
    for i, j in combinations(range(len(windows)), 2):
        a, b = windows[i], windows[j]
        if a["conversation_id"] == b["conversation_id"]:
            continue
        exact = bool(a["duplicate_text"]) and a["duplicate_text"] == b["duplicate_text"]
        va, vb = vectors[i], vectors[j]
        # Length-ratio bound avoids needless intersections.
        if not exact and (not va or not vb or min(len(va), len(vb))/max(len(va), len(vb)) < threshold):
            continue
        similarity = 1.0 if exact else len(va & vb) / len(va | vb)
        if similarity >= threshold:
            found.append({"chunk_a": a["chunk_id"], "chunk_b": b["chunk_id"],
                          "conversation_a": a["conversation_id"], "conversation_b": b["conversation_id"],
                          "match_type": "exact_normalized" if exact else "near_3gram_jaccard",
                          "similarity": round(similarity, 6),
                          "review_decision": ""})
    found.sort(key=lambda r:(-r["similarity"],r["chunk_a"],r["chunk_b"]))
    return found


def write_csv(path: Path, records: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def run(original_path: Path, modified_path: Path, out: Path,
        size: int = 3, threshold: float = .85) -> dict:
    original, modified = load_csv(original_path), load_csv(modified_path)
    annotated, quarantined, summary = audit_rows(modified)
    windows = candidate_windows(annotated, quarantined, size)
    duplicates = duplicate_candidates(windows, threshold)
    report = {
        "source": {"original_sha256": digest(original_path), "modified_sha256": digest(modified_path)},
        "version_comparison": compare_versions(original, modified),
        "audit": summary,
        "candidate_windows": {
            "window_size": size, "total": len(windows),
            "supervised_eligible": sum(w["supervised_eligible"] for w in windows),
            "unresolved_or_empty_endpoint": sum(not w["supervised_eligible"] for w in windows),
            "cross_id_exact_normalized_pairs": sum(r["match_type"] == "exact_normalized" for r in duplicates),
            "cross_id_near_duplicate_pairs": sum(r["match_type"] != "exact_normalized" for r in duplicates),
            "near_duplicate_threshold": threshold,
        },
        "release_status": "REQUIRES_HUMAN_REVIEW",
        "notes": [
            "All proposed labels and candidate groupings require author review before final experiments.",
            "Quarantined conversation IDs are excluded from candidate windows, not deleted from raw data.",
            "Matching candidates are not a guarantee of zero template or paraphrase leakage.",
            "No train/test split or final labels are published by this audit.",
        ],
    }
    # Never overwrite a completed review or silently mix runs.
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Review output directory is not empty: {out}; choose a new directory")
    out.mkdir(parents=True, exist_ok=True)
    # Blank decisions must be filled by human reviewers, never inferred.
    review = [dict(r, approved_label="", reviewer_note="") for r in annotated
              if not r["proposed_label"] or not r["TEXT"].strip()]
    conversation_review = []
    for cid in sorted(quarantined, key=int):
        group = [r for r in annotated if r["CONVERSATION_ID"] == cid]
        conversation_review.append({
            "conversation_id": cid,
            "row_ids": "|".join(r["row_id"] for r in group),
            "steps_in_source_order": "|".join(r["CONVERSATION_STEP"] for r in group),
            "review_decision": "",
            "reviewer_note": "",
        })
    write_csv(out/"row_audit.csv", annotated, list(annotated[0]))
    write_csv(out/"annotation_review.csv", review, list(annotated[0])+["approved_label","reviewer_note"])
    write_csv(out/"conversation_review.csv", conversation_review,
              ["conversation_id","row_ids","steps_in_source_order","review_decision","reviewer_note"])
    fields = ["chunk_id","conversation_id","endpoint_id","start_step","end_step",
              "num_exchange_rows","row_ids","chunk_text","proposed_label",
              "supervised_eligible","duplicate_text"]
    write_csv(out/"candidate_windows.csv", windows, fields)
    write_csv(out/"duplicate_review.csv", duplicates, ["chunk_a","chunk_b","conversation_a",
        "conversation_b","match_type","similarity","review_decision"])
    (out/"audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("data/raw/BETTER30.csv"))
    parser.add_argument("--modified", type=Path, default=Path("data/raw/BETTER31.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("research_artifacts"))
    parser.add_argument("--window-size", type=int, default=3)
    parser.add_argument("--near-threshold", type=float, default=.85)
    args = parser.parse_args()
    # Keep research outputs separate from the inputs and archived outputs.
    if args.out_dir.resolve() in {args.original.resolve().parent, args.modified.resolve().parent,
                                 Path("outputs").resolve()}:
        parser.error("Use a separate research artifacts directory, not raw or archived outputs")
    print(json.dumps(run(args.original, args.modified, args.out_dir,
                         args.window_size, args.near_threshold), indent=2))


if __name__ == "__main__":
    main()
