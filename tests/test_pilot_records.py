"""Stdlib, synthetic tests for cost-safe per-question pilot recovery."""

import copy

import pytest

from src.mixed_domain_pruning.artifacts import read_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash, token_hash
from src.mixed_domain_pruning.pilot_records import (
    CONDITIONS, PilotRecords, pair_key, protocol_metadata, schedule, summarize,
    validate_record_document,
)


class Committer:
    def __init__(self):
        self.calls, self.fail = 0, False
    def commit(self):
        self.calls += 1
        if self.fail:
            raise RuntimeError("sync unavailable")


def make_setup():
    items = [{"item_id": f"{domain}_{index}", "domain": domain, "user_prompt": f"Question {domain} {index}"}
             for domain in ("mathematics", "coding", "science_reasoning", "instruction_following") for index in range(2)]
    manifest = {"model_id": "LiquidAI/LFM2.5-24B-A2B", "model_revision": "a" * 40, "items": items}
    expected = {"protocol": {"expected_runtime": {"torch": "2.14.1+cu130"}}}
    expected["protocol_sha256"] = canonical_hash(expected["protocol"])
    verified = {"valid": True, "mask_ready": True, "envelope_checksums_verified": True,
                "protocol_sha256": expected["protocol_sha256"], "statistics_sha256": "b" * 64,
                "model_id": manifest["model_id"], "model_revision": manifest["model_revision"]}
    metadata = protocol_metadata(manifest, verified, expected)
    prompts = {item["item_id"]: {"item_id": item["item_id"], "user_prompt": item["user_prompt"],
        "rendered_prompt": item["user_prompt"] + "<think>", "input_token_ids": [1, 3, 5],
        "input_tokens_sha256": token_hash([1, 3, 5])} for item in items}
    masks = {condition: {"mask_sha256": str(i) * 64, "removed_ids": {}, "pruning_ratio": 0 if i == 0 else 0.5}
             for i, condition in enumerate(CONDITIONS)}
    generation = {"max_new_tokens": 2048, "do_sample": False}
    return items, prompts, masks, generation, metadata


def score(item, raw_text="</think>42", ids=None, reason="eos", elapsed=1.0):
    ids = [4, 2] if ids is None else ids
    complete = reason == "eos" and "</think>" in raw_text
    return {"raw_text": raw_text, "generated_token_ids": ids, "generated_tokens_sha256": token_hash(ids),
            "finish_reason": reason, "elapsed_seconds": elapsed, "generated_code_executed": False,
            "extraction": {"complete": complete, "status": "complete" if complete else "truncated", "finish_reason": reason},
            "grading": {"correct": True if complete else None, "status": "correct" if complete else "unscored"}}


def test_protocol_is_semantic_and_requires_calibration_proof():
    _, _, _, _, metadata = make_setup()
    assert metadata["semantic_run_sha256"] == canonical_hash(metadata["protocol"])
    assert "source_files" not in metadata["protocol"]
    assert metadata["protocol"]["maximum_generations"] == 32
    with pytest.raises(ValueError, match="complete externally anchored"):
        protocol_metadata({}, {"valid": True}, {})


def test_schedule_interleaves_domains_and_rotates_conditions():
    items, *_ = make_setup()
    result = schedule(items)
    assert len(result) == 32 and len({pair_key(*pair) for pair in result}) == 32
    assert [result[index][0]["domain"] for index in range(0, 16, 4)] == [
        "mathematics", "coding", "science_reasoning", "instruction_following"]
    assert [result[index][1] for index in range(0, 16, 4)] == list(CONDITIONS)


def test_attempt_is_durable_before_generation_and_finished_never_replayed(tmp_path):
    items, prompts, masks, config, metadata = make_setup()
    volume = Committer()
    store = PilotRecords(tmp_path, metadata, volume)
    invocation = store.invocation({"source_files": {"runner": "old-commit"}})
    record = store.begin(items[0], "unpruned", prompts[items[0]["item_id"]], masks["unpruned"], config, invocation)
    on_disk = read_checkpoint(tmp_path / "records.json")[0]
    assert on_disk["records"][record["pair_id"]]["state"] == "inflight"
    assert validate_record_document(on_disk, metadata)["attempted_generations"] == 1
    store.finish(record["pair_id"], score(items[0]))
    resumed = PilotRecords(tmp_path, metadata, volume, resume=True)
    resumed.invocation({"source_files": {"runner": "different-implementation"}})
    with pytest.raises(ValueError, match="already attempted"):
        resumed.begin(items[0], "unpruned", prompts[items[0]["item_id"]], masks["unpruned"], config, 2)
    with pytest.raises(ValueError, match="finalized once"):
        resumed.finish(record["pair_id"], score(items[0]))


def test_identical_whole_model_masks_alias_but_different_prompts_do_not(tmp_path):
    items, prompts, masks, config, metadata = make_setup()
    store = PilotRecords(tmp_path, metadata, Committer())
    invocation = store.invocation({})
    record = store.begin(items[0], "reap", prompts[items[0]["item_id"]], masks["reap"], config, invocation)
    store.finish(record["pair_id"], score(items[0]))
    masks["frequency"] = copy.deepcopy(masks["reap"])
    alias = store.begin(items[0], "frequency", prompts[items[0]["item_id"]], masks["frequency"], config, invocation)
    assert alias["state"] == "alias" and alias["alias_of"] == record["pair_id"]
    assert validate_record_document(store.document, metadata)["attempted_generations"] == 1
    different = store.begin(items[1], "frequency", prompts[items[1]["item_id"]], masks["frequency"], config, invocation)
    assert different["state"] == "inflight"


def test_inflight_resume_records_unknown_partial_and_does_not_replay(tmp_path):
    items, prompts, masks, config, metadata = make_setup()
    store = PilotRecords(tmp_path, metadata, Committer())
    invocation = store.invocation({})
    record = store.begin(items[0], "unpruned", prompts[items[0]["item_id"]], masks["unpruned"], config, invocation)
    resumed = PilotRecords(tmp_path, metadata, Committer(), resume=True)
    resumed.recover_inflight(score)
    result = resumed.document["records"][record["pair_id"]]["result"]
    assert result["finish_reason"] == "error" and result["partial_tokens_recovered"] is False
    assert result["elapsed_seconds"] is None and result["generated_token_ids"] == []
    assert validate_record_document(resumed.document, metadata)["attempted_generations"] == 1


def test_resume_rejects_semantic_mismatch_or_unknown_files(tmp_path):
    *_, metadata = make_setup()
    PilotRecords(tmp_path, metadata, Committer())
    changed = copy.deepcopy(metadata)
    changed["protocol"]["generation"]["max_new_tokens"] = 1024
    changed["semantic_run_sha256"] = canonical_hash(changed["protocol"])
    with pytest.raises(ValueError, match="protocol mismatch"):
        PilotRecords(tmp_path, changed, Committer(), resume=True)
    (tmp_path / "unknown.json").write_text("{}")
    with pytest.raises(ValueError, match="Unknown output"):
        PilotRecords(tmp_path, metadata, Committer(), resume=True)


def test_response_semantic_tampering_is_rejected(tmp_path):
    items, prompts, masks, config, metadata = make_setup()
    store = PilotRecords(tmp_path, metadata, Committer())
    record = store.begin(items[0], "unpruned", prompts[items[0]["item_id"]], masks["unpruned"], config, store.invocation({}))
    changed = copy.deepcopy(store.document)
    changed["records"][record["pair_id"]]["prompt"]["rendered_prompt"] += " changed"
    with pytest.raises(ValueError, match="semantic question identity"):
        validate_record_document(changed, metadata)


def test_status_cannot_claim_more_progress_than_question_ledger(tmp_path):
    *_, metadata = make_setup()
    store = PilotRecords(tmp_path, metadata, Committer())
    store.write("status.json", {"kind": metadata["kind"], "semantic_run_sha256": metadata["semantic_run_sha256"],
                                "attempted_generations": 1, "terminal_pairs": 0, "aliases": 0})
    with pytest.raises(ValueError, match="ahead of durable"):
        PilotRecords(tmp_path, metadata, Committer(), resume=True)


def test_sync_failure_never_overwrites_a_possibly_committed_good_answer(tmp_path):
    items, prompts, masks, config, metadata = make_setup()
    committer = Committer()
    store = PilotRecords(tmp_path, metadata, committer)
    record = store.begin(items[0], "unpruned", prompts[items[0]["item_id"]], masks["unpruned"], config, store.invocation({}))
    committer.fail = True
    with pytest.raises(RuntimeError, match="sync unavailable"):
        store.finish(record["pair_id"], score(items[0]))
    assert store.poisoned
    persisted = read_checkpoint(tmp_path / "records.json")[0]
    assert persisted["records"][record["pair_id"]]["result"]["finish_reason"] == "eos"
    with pytest.raises(RuntimeError, match="Prior persistence failed"):
        store.finish(record["pair_id"], score(items[0], reason="error"))
    assert read_checkpoint(tmp_path / "records.json")[0] == persisted


def test_matched_comparisons_exclude_every_incomplete_condition(tmp_path):
    items, prompts, masks, config, metadata = make_setup()
    store = PilotRecords(tmp_path, metadata, Committer())
    invocation = store.invocation({})
    for item, condition in schedule(items):
        record = store.begin(item, condition, prompts[item["item_id"]], masks[condition], config, invocation)
        store.finish(record["pair_id"], score(item, reason="token_limit" if item == items[0] and condition == "frequency" else "eos"))
    summary = summarize(store.document, items)
    assert summary["all_pairs_terminal"] and summary["attempted_generations"] == 32
    assert summary["complete_answers_including_aliases"] == 31
    assert len(summary["matched_complete_items"]) == 7 and len(summary["unmatched_items"]) == 1
    assert summary["benchmark_accuracy_claim"] is False
    with pytest.raises(ValueError, match="32-generation"):
        store.begin({**items[0], "item_id": "new"}, "unpruned", prompts[items[0]["item_id"]], masks["unpruned"], config, invocation)
