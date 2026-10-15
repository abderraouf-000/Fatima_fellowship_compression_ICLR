"""Offline, no-model tests of frozen questions, final extraction and graders."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.mixed_domain_pruning.pilot_protocol import (
    CONDITIONS, FROZEN_MANIFEST_SHA256, GENERATION, ITEM_IDS,
    extract_code, extract_response, grade_noncode, validate_manifest,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def manifest():
    return json.loads((ROOT / "configs/lfm_protocol_pilot_manifest.json").read_text())


@pytest.fixture(scope="module")
def items(manifest):
    return {item["item_id"]: item for item in manifest["items"]}


def complete(text):
    return extract_response("private reasoning 999\n</think>\n" + text + "<|im_end|>", "eos")


def test_import_is_stdlib_only():
    child = subprocess.run([sys.executable, "-B", "-c",
        "import sys; import src.mixed_domain_pruning.pilot_protocol; "
        "assert not any(x in sys.modules for x in ['torch','transformers','datasets','modal','pyarrow'])"],
        cwd=ROOT, capture_output=True, text=True)
    assert child.returncode == 0, child.stderr


def test_frozen_manifest_has_exact_bounded_scope(manifest):
    assert validate_manifest(manifest) is None
    assert manifest["manifest_sha256"] == FROZEN_MANIFEST_SHA256
    assert tuple(item["item_id"] for item in manifest["items"]) == ITEM_IDS
    assert manifest["conditions"] == CONDITIONS
    assert manifest["generation"] == GENERATION
    assert len(manifest["conditions"]) * len(manifest["items"]) == 32
    assert manifest["selection"]["method"] == "fixed_diagnostic_items_not_random"
    assert manifest["purpose"] == "protocol_pilot_not_benchmark"


def test_rows_and_grading_references_match_official_pinned_content(items):
    assert items["gsm8k_0"]["grader"]["reference"] == "18"
    assert items["gsm8k_1"]["grader"]["reference"] == "3"
    for n in (0, 1):
        item = items[f"humaneval_{n}"]
        assert item["row"]["task_id"] == f"HumanEval/{n}"
        assert item["grader"]["reference"] == item["row"]["test"]
        assert item["row"]["prompt"] in item["user_prompt"]
        assert item["row"]["canonical_solution"] not in item["user_prompt"]
        assert "def check(candidate)" not in item["user_prompt"]
    assert items["arc_0"]["source"]["row_identity"]["id"] == "Mercury_7175875"
    assert items["arc_1"]["source"]["row_identity"]["id"] == "Mercury_SC_409171"
    assert items["arc_0"]["grader"]["reference"] == "C"
    assert items["arc_1"]["grader"]["reference"] == "B"
    for key in (102, 1075):
        item = items[f"ifeval_{key}"]
        assert item["source"]["configuration"] == "default"
        assert item["source"]["split"] == "train"  # HF names its evaluation-only file train.
        assert item["row"]["key"] == key
        assert item["user_prompt"] == item["row"]["prompt"]
        assert item["grader"]["evaluator_revision"] == "e6890f85757dd84e27ca6df2dd30651dafad28e0"
        assert item["grader"]["instructions_sha256"] == "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf"


@pytest.mark.parametrize("mutation", [
    lambda m: m["items"][0]["row"].__setitem__("question", "different question"),
    lambda m: m["items"][0].__setitem__("user_prompt", "another prompt"),
    lambda m: m["items"][0]["grader"].__setitem__("reference", "19"),
    lambda m: m["items"][0]["source"].__setitem__("revision", "a" * 40),
    lambda m: m["generation"].__setitem__("max_new_tokens", 4096),
    lambda m: m["conditions"].append({"strategy": "frequency", "pruning_ratio": .5}),
    lambda m: m["items"].reverse(),
    lambda m: m.__setitem__("purpose", "scientific_benchmark"),
])
def test_even_rehashed_changes_are_rejected(manifest, mutation):
    changed = copy.deepcopy(manifest)
    mutation(changed)
    changed.pop("manifest_sha256")
    changed["manifest_sha256"] = hashlib.sha256(json.dumps(changed, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    with pytest.raises(ValueError, match="frozen protocol digest"):
        validate_manifest(changed)


@pytest.mark.parametrize("invalid", [None, [], {}, {"manifest_sha256": "bad"}])
def test_malformed_manifest_fails_closed(invalid):
    with pytest.raises(ValueError):
        validate_manifest(invalid)


@pytest.mark.parametrize("raw,reason,status,final", [
    ("analysis</think>\n42<|im_end|>", "eos", "complete", "42"),
    ("<think>analysis</think>42<|endoftext|>", "eos", "complete", "42"),
    ("analysis</think>42", "eos", "complete", "42"),
    ("42", "eos", "missing_reasoning_end", None),
    ("a</think>b</think>42", "eos", "ambiguous_reasoning_end", None),
    ("a</think> ", "eos", "empty_final", ""),
    ("a</think>42", "token_limit", "truncated", "42"),
    ("a</think>42", "time_cutoff", "truncated", "42"),
    ("a</think>42", "error", "truncated", "42"),
    ("unfinished thought", "token_limit", "missing_reasoning_end", None),
    ("a</think>42<|im_start|>user", "eos", "malformed_special_tokens", None),
    ("a</think><think>42", "eos", "malformed_special_tokens", None),
    ("<think><think>a</think>42", "eos", "malformed_special_tokens", None),
    ("a</think>42<|im_end|>extra", "eos", "malformed_special_tokens", None),
    ("a</think>42<|im_end|><|im_end|>", "eos", "malformed_special_tokens", None),
])
def test_reasoning_and_finish_semantics(raw, reason, status, final):
    result = extract_response(raw, reason)
    assert result["status"] == status
    assert result["complete"] is (status == "complete")
    assert result["final_text"] == final
    assert result["finish_reason"] == reason


@pytest.mark.parametrize("text,reason", [(None, "eos"), ("x", None), ("x", []), ("x", "length"), ("x" * 1000001, "eos")])
def test_bad_extraction_arguments_fail_closed(text, reason):
    with pytest.raises(ValueError):
        extract_response(text, reason)


@pytest.mark.parametrize("final,status,correct", [
    ("The result is eighteen.\n#### 18", "correct", True),
    ("#### +18.00", "correct", True),
    ("#### 19", "incorrect", False),
    ("18", "format_error", None),
    ("#### 18\nNext example: 3", "format_error", None),
    ("#### 18\n#### 18", "format_error", None),
    ("#### 18 and 19", "format_error", None),
    ("#### 1,8", "format_error", None),
    ("#### NaN", "format_error", None),
    ("#### 1.8e1", "format_error", None),
    ("```\n#### 18\n```", "format_error", None),
])
def test_gsm_numeric_marker_is_unambiguous_and_final(items, final, status, correct):
    result = grade_noncode(items["gsm8k_0"], complete(final))
    assert result["status"] == status
    assert result["correct"] is correct


def test_gsm_reference_is_not_extracted_from_reasoning(items):
    extracted = extract_response("#### 18\n</think>\n#### 19", "eos")
    assert grade_noncode(items["gsm8k_0"], extracted)["correct"] is False


@pytest.mark.parametrize("final,status,correct", [
    ("Because rotation is faster.\nAnswer: C", "correct", True),
    ("Answer: B", "incorrect", False),
    ("C", "format_error", None),
    ("Answer: C\nNow B", "format_error", None),
    ("Answer: C\nAnswer: B", "format_error", None),
    ("Answer: c", "format_error", None),
    ("Answer: E", "format_error", None),
])
def test_arc_label_is_unambiguous_and_final(items, final, status, correct):
    result = grade_noncode(items["arc_0"], complete(final))
    assert result["status"] == status
    assert result["correct"] is correct


@pytest.mark.parametrize("final,correct", [
    ('{"product":"comfortable diaper"}', True),
    ('```json\n{"product":"diaper"}\n```', True),
    ('```JSON\n[1,2]\n```', True),
    ('```\n{"a":1}\n```', True),
    ('"a JSON string"', True),  # Official JsonFormat is not object-only.
    ('NaN', True),  # Official Python json.loads semantics, not a stricter replacement.
    ('Here it is: {"product":"diaper"}', False),
    ('{"product":}', False),
    ('```python\n{"product":"diaper"}\n```', False),
    ('{}\n{}', False),
])
def test_ifeval_json_matches_official_strict_semantics(items, final, correct):
    result = grade_noncode(items["ifeval_1075"], complete(final))
    assert result["correct"] is correct
    assert result["follow_instruction_list"] == [correct]
    assert result["content_quality_evaluated"] is False


@pytest.mark.parametrize("final,correct", [
    ("* one\n* two\n* three", True),
    ("- one\n- two\n- three", True),  # Official checker accepts both markers.
    ("Preamble\n* one\n* two\n* three\nAfterword", True),
    ("```\n* one\n* two\n* three\n```", True),
    ("* one\n* two", False),
    ("* one\n* two\n* three\n* four", False),
    ("+ one\n+ two\n+ three", False),
    ("**one**\n**two**\n**three**", False),
])
def test_ifeval_bullets_matches_official_strict_semantics(items, final, correct):
    assert grade_noncode(items["ifeval_102"], complete(final))["correct"] is correct


@pytest.mark.parametrize("key,final", [("gsm8k_0", "#### 18"), ("arc_0", "Answer: C"),
                                     ("ifeval_1075", "{}"), ("ifeval_102", "* a\n* b\n* c")])
@pytest.mark.parametrize("reason", ["token_limit", "time_cutoff", "error"])
def test_truncated_apparently_correct_answers_are_never_complete_scores(items, key, final, reason):
    result = grade_noncode(items[key], extract_response("a</think>" + final, reason))
    assert result["status"] == "unscored"
    assert result["correct"] is None


def test_empty_final_is_not_a_json_or_bullet_pass(items):
    for key in ("ifeval_102", "ifeval_1075"):
        assert grade_noncode(items[key], complete(""))["status"] == "unscored"


@pytest.mark.parametrize("fence", [None, "python", "Python", "py", ""])
def test_code_module_or_single_fence_extracted_without_execution(items, fence):
    code = "raise RuntimeError('executing this is forbidden')\n\ndef has_close_elements(numbers, threshold):\n    return True\n"
    final = code if fence is None else f"```{fence}\n{code.rstrip()}\n```"
    result = extract_code(items["humaneval_0"], complete(final))
    assert result["status"] == "ready_for_sandbox"
    assert result["executed"] is False
    assert result["correctness_evaluated"] is False
    assert result["security_validated"] is False
    assert "raise RuntimeError" in result["code"]


@pytest.mark.parametrize("code,reason", [
    ("Here is the code:\n```python\ndef has_close_elements(a,b): return True\n```", "one_enclosing_python_fence_required"),
    ("```python\ndef has_close_elements(a,b): return True\n```\n```python\nx=1\n```", "one_enclosing_python_fence_required"),
    ("```javascript\ndef has_close_elements(a,b): return True\n```", "one_enclosing_python_fence_required"),
    ("def has_close_elements(:", "invalid_python_syntax"),
    ("return True", "one_top_level_entry_point_required"),
    ("def other(a,b): return True", "one_top_level_entry_point_required"),
    ("def has_close_elements(a,b): return True\ndef has_close_elements(a,b): return False", "one_top_level_entry_point_required"),
])
def test_code_is_not_repaired_or_executed(items, code, reason):
    result = extract_code(items["humaneval_0"], complete(code))
    assert result["status"] == "format_error"
    assert result["reason"] == reason
    assert result["code"] is None and result["executed"] is False


def test_code_truncation_and_wrong_grader_fail_closed(items):
    result = extract_code(items["humaneval_0"], extract_response("a</think>def has_close_elements(a,b): return True", "token_limit"))
    assert result["status"] == "unscored" and result["code"] is None
    with pytest.raises(ValueError, match="noncode"):
        grade_noncode(items["humaneval_0"], complete("x"))
    with pytest.raises(ValueError, match="coding"):
        extract_code(items["gsm8k_0"], complete("x"))


def test_unsupported_ifeval_constraints_do_not_silently_pass(items):
    item = copy.deepcopy(items["ifeval_102"])
    item["grader"]["reference"]["instruction_id_list"] = ["language:response_language"]
    with pytest.raises(ValueError, match="two frozen"):
        grade_noncode(item, complete("hello"))
