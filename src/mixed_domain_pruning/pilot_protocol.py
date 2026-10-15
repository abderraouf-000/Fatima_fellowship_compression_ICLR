"""Frozen eight-item LFM protocol pilot: extraction and non-executing graders.

This module imports only the standard library. It never downloads data, invokes
a model, writes a file, or executes generated Python. These deliberately chosen
diagnostic items are not a representative benchmark or evidence of significance.

The two IFEval format checks below are equivalent to Google's Apache-2.0
JsonFormat.check_following and BulletListChecker.check_following at commit
e6890f85757dd84e27ca6df2dd30651dafad28e0. Source URL and content digest are frozen
in each item's grader. The strict entrypoint also requires a nonempty response.
Reference: https://github.com/google-research/google-research/blob/
e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/instructions.py
License: https://www.apache.org/licenses/LICENSE-2.0
"""

from __future__ import annotations

import ast
from decimal import Decimal, InvalidOperation
import hashlib
import json
import re


FROZEN_MANIFEST_SHA256 = "e44be53d30870d6a5c466e93e77bec0bed71ee0e2dd54c776eb65546225db549"
MODEL_ID = "LiquidAI/LFM2.5-24B-A2B"
MODEL_REVISION = "1769516ac588c4c558089c94f27d96b0dc67b183"
ITEM_IDS = ("gsm8k_0", "gsm8k_1", "humaneval_0", "humaneval_1",
            "arc_0", "arc_1", "ifeval_102", "ifeval_1075")
CONDITIONS = [
    {"strategy": "unpruned", "pruning_ratio": 0},
    {"strategy": "reap", "pruning_ratio": 0.5},
    {"strategy": "replaceability_only", "pruning_ratio": 0.5},
    {"strategy": "frequency", "pruning_ratio": 0.5},
]
GENERATION = {"do_sample": False, "max_new_tokens": 2048,
              "repetition_penalty": 1.0, "batch_size": 1, "seed": 1234}
FINISH_REASONS = frozenset({"eos", "token_limit", "time_cutoff", "error"})
MAX_RESPONSE_CHARS = 1_000_000
_NUMBER = r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?"


def _canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def validate_manifest(manifest: dict) -> None:
    """Accept only the independently frozen eight-item manifest, not a rehash.

The module's external digest prevents changing a question, grader, generation
policy or model and merely recalculating the manifest's self-reported checksum.
"""
    try:
        if not isinstance(manifest, dict):
            raise ValueError("Manifest must be an object")
        payload = dict(manifest)
        reported = payload.pop("manifest_sha256", None)
        if reported != _canonical_hash(payload) or reported != FROZEN_MANIFEST_SHA256:
            raise ValueError("Manifest does not match the frozen protocol digest")
        if (manifest["schema_version"] != 1 or manifest["purpose"] != "protocol_pilot_not_benchmark"
                or manifest["model_id"] != MODEL_ID or manifest["model_revision"] != MODEL_REVISION
                or manifest["generation"] != GENERATION or manifest["conditions"] != CONDITIONS
                or tuple(item["item_id"] for item in manifest["items"]) != ITEM_IDS):
            raise ValueError("Unexpected pilot scope/model/generation/condition identity")
        for item in manifest["items"]:
            if item["row_sha256"] != _canonical_hash(item["row"]):
                raise ValueError("Row content checksum mismatch")
            if item["prompt_sha256"] != _text_hash(item["user_prompt"]):
                raise ValueError("Prompt checksum mismatch")
            if not re.fullmatch(r"[a-z][a-z0-9_]*", item["item_id"]):
                raise ValueError("Unsafe item identity")
            if not re.fullmatch(r"[a-f0-9]{40}", item["source"]["revision"]):
                raise ValueError("Dataset revision is not immutable")
    except (KeyError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError(f"Malformed pilot manifest: {error}") from error


def extract_response(raw_text: str, finish_reason: str) -> dict:
    """Extract the final answer, never a number/code fragment inside reasoning.

The native input already ends in <think>; generated text normally contains only
the closing marker. An optional initial opening marker is harmless. Non-EOS
outputs retain their available final text but are explicitly incomplete.
"""
    if not isinstance(raw_text, str) or len(raw_text) > MAX_RESPONSE_CHARS:
        raise ValueError("Response must be bounded text")
    if not isinstance(finish_reason, str) or finish_reason not in FINISH_REASONS:
        raise ValueError("Unknown finish reason; do not infer EOS completion")
    result = {"status": "complete", "complete": False, "final_text": None,
              "finish_reason": finish_reason, "reasoning_complete": False}
    count = raw_text.count("</think>")
    if count != 1:
        result["status"] = "missing_reasoning_end" if count == 0 else "ambiguous_reasoning_end"
        return result
    thinking, final = raw_text.split("</think>", 1)
    result["reasoning_complete"] = True
    # Only one optional initial reasoning opener is allowed; chat turns or a
    # second reasoning block are not silently discarded as answer formatting.
    if ("<think>" in thinking.lstrip().removeprefix("<think>") or "<think>" in final
            or "<|im_start|>" in raw_text or "<|startoftext|>" in raw_text):
        result["status"] = "malformed_special_tokens"
        return result
    final = final.strip()
    for terminal in ("<|im_end|>", "<|endoftext|>"):
        if final.endswith(terminal):
            final = final[:-len(terminal)].rstrip()
            break
    if any(token in final for token in ("<|im_end|>", "<|endoftext|>")):
        result["status"] = "malformed_special_tokens"
        return result
    result["final_text"] = final
    if finish_reason != "eos":
        result["status"] = "truncated"
    elif not final:
        result["status"] = "empty_final"
    else:
        result["complete"] = True
    return result


def _complete_final(extraction):
    if not isinstance(extraction, dict):
        raise ValueError("Extraction must be an object")
    if (extraction.get("status") == "complete" and extraction.get("complete") is True
            and extraction.get("finish_reason") == "eos" and extraction.get("reasoning_complete") is True
            and isinstance(extraction.get("final_text"), str) and extraction["final_text"].strip()):
        return extraction["final_text"]
    return None


def _numeric(value):
    if not isinstance(value, str) or not re.fullmatch(_NUMBER, value):
        raise ValueError("Expected a plain finite decimal with valid optional comma groups")
    try:
        return Decimal(value.replace(",", ""))
    except InvalidOperation as error:
        raise ValueError("Invalid decimal") from error


def _ifeval_json(value):
    # Equivalent to official JsonFormat.check_following, including acceptance
    # of fenced JSON and any value accepted by Python json.loads (not only dict).
    value = (value.strip().removeprefix("```json").removeprefix("```Json")
             .removeprefix("```JSON").removeprefix("```").removesuffix("```").strip())
    try:
        json.loads(value)
    except ValueError:
        return False
    return True


def _ifeval_bullets(value, count):
    # Preserve the official regexes exactly, including '-' bullets; a stricter
    # custom interpretation of the prompt would not be official IFEval strict.
    stars = re.findall(r"^\s*\*[^\*].*$", value, flags=re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", value, flags=re.MULTILINE)
    return len(stars) + len(dashes) == count


def grade_noncode(item: dict, extraction: dict) -> dict:
    """Grade complete final answers only. Coding must use an external sandbox.

``correct=None`` denotes incomplete or malformed output, not a mathematical
wrong-answer claim. Consumers may report fixed-budget success separately, but
must retain these categories and must not silently exclude them from totals.
"""
    grader = item["grader"]
    kind = grader["kind"]
    if kind not in {"gsm8k_final_number", "arc_final_label", "ifeval_strict"}:
        raise ValueError("Unsupported noncode grader; generated code is never executed")
    final = _complete_final(extraction)
    if final is None:
        return {"status": "unscored", "correct": None, "reason": extraction.get("status"), "kind": kind}
    invalid = {"status": "format_error", "correct": None, "kind": kind}
    if kind == "gsm8k_final_number":
        if final.count("####") != 1:
            return {**invalid, "reason": "missing_or_ambiguous_numeric_marker"}
        match = re.search(r"(?m)^#### (" + _NUMBER + r")\s*\Z", final)
        if match is None:
            return {**invalid, "reason": "numeric_marker_must_be_the_last_line"}
        predicted = str(_numeric(match.group(1)))
        correct = _numeric(match.group(1)) == _numeric(grader["reference"])
        return {"status": "correct" if correct else "incorrect", "correct": correct,
                "kind": kind, "predicted": predicted, "reference": grader["reference"]}
    if kind == "arc_final_label":
        if final.count("Answer:") != 1:
            return {**invalid, "reason": "missing_or_ambiguous_label_marker"}
        match = re.search(r"(?m)^Answer: ([A-Z0-9])\s*\Z", final)
        if match is None or match.group(1) not in grader["labels"]:
            return {**invalid, "reason": "allowed_label_must_be_the_last_line"}
        correct = match.group(1) == grader["reference"]
        return {"status": "correct" if correct else "incorrect", "correct": correct,
                "kind": kind, "predicted": match.group(1), "reference": grader["reference"]}
    reference = grader["reference"]
    results = []
    if len(reference["instruction_id_list"]) != len(reference["kwargs"]):
        raise ValueError("IFEval instruction/argument mismatch")
    for instruction, kwargs in zip(reference["instruction_id_list"], reference["kwargs"]):
        if instruction == "detectable_format:json_format" and kwargs == {}:
            followed = _ifeval_json(final)
        elif instruction == "detectable_format:number_bullet_lists" and kwargs == {"num_bullets": 3}:
            followed = _ifeval_bullets(final, 3)
        else:
            raise ValueError("Only the two frozen official IFEval format checks are supported")
        results.append(followed)
    if not results:
        raise ValueError("Missing IFEval instructions")
    correct = all(results)
    return {"status": "correct" if correct else "incorrect", "correct": correct,
            "kind": kind, "follow_all_instructions": correct, "follow_instruction_list": results,
            "content_quality_evaluated": False}


def extract_code(item: dict, extraction: dict) -> dict:
    """Parse a complete module without executing/repairing it or running tests."""
    grader = item["grader"]
    if grader["kind"] != "humaneval_external_sandbox":
        raise ValueError("Not a frozen coding item")
    result = {"status": "unscored", "code": None, "entry_point": grader["entry_point"], "executed": False}
    final = _complete_final(extraction)
    if final is None:
        return {**result, "reason": extraction.get("status")}
    code = final.strip()
    if "```" in code:
        match = re.fullmatch(r"```(?:python|Python|py)?\r?\n([\s\S]*?)\r?\n```", code)
        if match is None or "```" in match.group(1):
            return {**result, "status": "format_error", "reason": "one_enclosing_python_fence_required"}
        code = match.group(1)
    try:
        module = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError) as error:
        return {**result, "status": "format_error", "reason": "invalid_python_syntax", "error_type": type(error).__name__}
    functions = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == grader["entry_point"]]
    if len(functions) != 1:
        return {**result, "status": "format_error", "reason": "one_top_level_entry_point_required"}
    return {**result, "status": "ready_for_sandbox", "code": code,
            "correctness_evaluated": False, "security_validated": False}


__all__ = ["validate_manifest", "extract_response", "grade_noncode", "extract_code",
           "FROZEN_MANIFEST_SHA256", "MODEL_ID", "MODEL_REVISION", "ITEM_IDS", "CONDITIONS", "GENERATION", "FINISH_REASONS"]
