"""Offline selection and dispatch gate for the seven-domain exploratory screen.

This module cannot allocate resources or execute generated programs.
"""
import hashlib
import json
import re


def select_examples(domain, revision, split, examples, count=32, seed=1234):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("An immutable dataset revision is required")
    if not domain or not split or type(count) is not int or count < 1:
        raise ValueError("Invalid selection parameters")
    seen, ranked = set(), []
    for example in examples:
        identity = str(example["id"])
        if identity in seen:
            raise ValueError("Duplicate example ID")
        seen.add(identity)
        content = json.dumps(example, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        key = f"{seed}|{domain}|{revision}|{split}|{identity}"
        ranked.append((hashlib.sha256(key.encode()).hexdigest(), identity, {
            "id": identity,
            "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
            "example": example,
        }))
    if len(ranked) < count:
        raise ValueError("Not enough unique evaluation examples")
    return [record for _, _, record in sorted(ranked)[:count]]


def require_dispatch_ready(evidence):
    required = (
        "data_revisions_pinned", "enough_unique_calibration_tokens",
        "overlap_audit_passed", "evaluation_manifest_saved",
        "adapters_tested", "grader_tested", "source_pushed",
        "whole_attempt_reserved", "provider_lifetime_bounded", "live_state_checked",
    )
    missing = [key for key in required if evidence.get(key) is not True]
    if missing:
        raise ValueError("Dispatch blocked: " + ", ".join(missing))
    return True
