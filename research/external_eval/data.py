"""Private-input adapters for independent, conversation-level evaluation."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Call:
    uid: str
    source: str
    split: str
    group: str
    domain: str
    turns: tuple[str, ...]
    label: int | None
    reference: str

    @property
    def text(self) -> str:
        return " ".join(self.turns)


def digest(text: str) -> str:
    return hashlib.sha256(" ".join(re.findall(r"\w+", text.lower())).encode()).hexdigest()


def verify_manifest(root: Path) -> None:
    """Reject missing, altered, or out-of-root files."""
    entries = [json.loads(line) for line in (root / "dataset_manifest.jsonl").read_text().splitlines()]
    if not entries:
        raise ValueError("Empty manifest")
    seen = set()
    for entry in entries:
        rel = entry["path"]
        p = (root / rel).resolve()
        if rel in seen or not p.is_relative_to(root.resolve()):
            raise ValueError("Duplicate or unsafe manifest path")
        seen.add(rel)
        if p.stat().st_size != entry["bytes"] or hashlib.sha256(p.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Manifest mismatch: {rel}")
    actual = {str(p.relative_to(root)) for folder in ("source_conversations", "streaming_chunks")
              for p in (root / folder).glob("*") if p.is_file()}
    if not actual or actual != seen:
        raise ValueError("Manifest does not match data shards")


def load_icfd(root: Path, *, verify: bool = True) -> list[Call]:
    import zstandard as zstd
    if verify:
        verify_manifest(root)
    calls = []
    scenario_types = {"clear fraud": 1, "subtle fraud": 1, "clear normal": 0,
                      "ambiguous but ultimately normal": 0}
    for path in sorted((root / "source_conversations").glob("*.jsonl.zst")):
        with path.open("rb") as f, io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(f)) as source:
            for line in source:
                row = json.loads(line)
                meta = row["release_metadata"]
                verdict = row["final_verdict"]
                if verdict not in ("YES", "NO"):
                    raise ValueError("Unexpected final verdict")
                # Validate scenario type but never include it in detector text.
                case = row["scenario"]["case_type"].replace("_", " ").lower()
                if case not in scenario_types:
                    raise ValueError("Unexpected scenario type")
                turns = tuple(t["text"].strip() for t in row["transcript"] if t["text"].strip())
                calls.append(Call("icfd:" + meta["conversation_uid"], "icfd", meta["split"],
                                  meta["source_batch"] + ":" + str(row["scenario"]["scenario_id"]),
                                  meta["domain"], turns, int(verdict == "YES"), "source_final_verdict"))
    validate_calls(calls)
    validate_split(calls, ("train",), ("validation", "test", "cross_domain"))
    return calls


def load_pilot(path: Path) -> list[Call]:
    calls = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if not r["primary_eligible"] or r["difficulty"] == "ordinary_legitimate":
            continue
        label = r["binary_reference"]
        if label not in (0, 1):
            raise ValueError("Eligible pilot label must be binary")
        calls.append(Call("pilot:" + r["conversation_id"], "pilot", "development", r["category"],
                          r["category"], tuple(t["text"] for t in r["turns"]), label, "reviewed_suspicion"))
    validate_calls(calls)
    return calls


def load_external_positive(path: Path) -> list[Call]:
    """Read the previously prepared UC and YouTube private artifact."""
    calls = []
    for r in json.loads(path.read_text()):
        source = {"UC": "uci", "YT": "youtube"}[r["source"]]
        calls.append(Call(source + ":" + r["id"], source, "external", str(r["group"]),
                          str(r["group"]), tuple(text for _, text in r["turns"]), 1,
                          "controlled_attack" if source == "uci" else "recorded_scambait"))
    validate_calls(calls)
    return calls


def load_callcenter(archives: Iterable[Path], review: Path | None = None) -> list[Call]:
    """Use reviewed S/L only as suspicion proxy; U/X and unreviewed remain unlabeled."""
    labels = {}
    if review:
        with review.open(newline="") as f:
            for r in csv.DictReader(f):
                k = r["source_id"]
                if k in labels:
                    raise ValueError("Duplicate review ID")
                labels[k] = {"S": 1, "L": 0, "U": None, "X": None}[r["human_label"]]
    calls = []
    seen = set()
    matched = set()
    for path in archives:
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if not name.lower().endswith(".json") or "__MACOSX" in name or "/._" in name:
                    continue
                text = json.loads(z.read(name))["text"].strip()
                h = digest(text)
                if h in seen:
                    continue
                seen.add(h)
                key = "CC" + h[:12]
                if key in labels:
                    matched.add(key)
                # No speaker boundaries available; do not produce artificial turns.
                if not text:
                    continue
                calls.append(Call("cc:" + key, "callcenter", "external", path.stem,
                                  path.stem, (text,), labels.get(key), "reviewed_suspicion" if key in labels else "unlabeled"))
    if set(labels) - matched:
        raise ValueError("Some reviewed IDs were absent from supplied archives")
    validate_calls(calls)
    return calls


def validate_calls(calls: Iterable[Call]) -> None:
    ids = set()
    for c in calls:
        if c.uid in ids or not c.text.strip() or c.label not in (0, 1, None):
            raise ValueError("Duplicate ID, empty transcript or invalid label")
        ids.add(c.uid)
    if not ids:
        raise ValueError("No usable calls")


def validate_split(calls: Iterable[Call], train: tuple[str, ...], test: tuple[str, ...]) -> None:
    a, b, x, y = set(), set(), set(), set()
    for c in calls:
        if c.split in train:
            a.add((c.source, c.group))
            x.add(digest(c.text))
        if c.split in test:
            b.add((c.source, c.group))
            y.add(digest(c.text))
    if a & b or x & y:
        raise ValueError("Scenario-group or exact-text leakage across splits")
