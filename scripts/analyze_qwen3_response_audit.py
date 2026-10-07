"""Verify and summarize logged GSM8K response-audit artifacts without GPU use."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


METHODS = ("reap", "replaceability_only")
FILTERS = ("strict-match", "flexible-extract")


def analyze(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    expected_ids = manifest["sample_ids"]
    method_rows = {}
    result = {
        "model": manifest["model"],
        "cached_model_revision": manifest["cached_model_revision"],
        "sample_ids": expected_ids,
        "methods": {},
        "paired": {},
    }

    for method in METHODS:
        payload = json.loads((root / f"{method}.json").read_text())
        rows = payload["rows"]
        if [row["doc_id"] for row in rows] != expected_ids:
            raise ValueError(f"{method}: unexpected sample IDs")
        if len({row["doc_id"] for row in rows}) != len(rows):
            raise ValueError(f"{method}: duplicate document ID")
        method_rows[method] = rows
        outcomes = Counter()
        for row in rows:
            strict = row["strict-match"]["correct"]
            flexible = row["flexible-extract"]["correct"]
            if not isinstance(strict, bool) or not isinstance(flexible, bool):
                raise ValueError(f"{method}: missing Boolean correctness")
            outcomes[
                "both_correct" if strict and flexible else
                "strict_only" if strict else
                "flexible_only" if flexible else
                "both_incorrect"
            ] += 1
        derived = {
            "strict_correct": outcomes["both_correct"] + outcomes["strict_only"],
            "flexible_correct": outcomes["both_correct"] + outcomes["flexible_only"],
            "both_correct": outcomes["both_correct"],
            "strict_only": outcomes["strict_only"],
            "flexible_only": outcomes["flexible_only"],
            "both_incorrect": outcomes["both_incorrect"],
            "grade_disagreement_ids": [
                row["doc_id"] for row in rows
                if row["strict-match"]["correct"] != row["flexible-extract"]["correct"]
            ],
            "different_extractions": sum(
                row["strict-match"]["extracted"] != row["flexible-extract"]["extracted"]
                for row in rows
            ),
        }
        saved = payload["summary"]
        for key in ("strict_correct", "flexible_correct"):
            if derived[key] != saved[key]:
                raise ValueError(f"{method}: {key} differs from saved summary")
        result["methods"][method] = derived

    left, right = (method_rows[method] for method in METHODS)
    for a, b in zip(left, right, strict=True):
        for key in ("doc_id", "question", "reference", "doc_hash", "prompt_hash", "prompt"):
            if a[key] != b[key]:
                raise ValueError(f"methods differ on {key} for document {a['doc_id']}")
    for filter_name in FILTERS:
        outcome = Counter()
        for a, b in zip(left, right, strict=True):
            reap = a[filter_name]["correct"]
            replacement = b[filter_name]["correct"]
            outcome[
                "both_correct" if reap and replacement else
                "reap_only" if reap else
                "replaceability_only" if replacement else
                "both_incorrect"
            ] += 1
        result["paired"][filter_name] = dict(outcome)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.artifact_dir), indent=2))
