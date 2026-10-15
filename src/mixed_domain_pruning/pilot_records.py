"""Durable, semantic per-question accounting for the bounded LFM protocol pilot.

Imports are standard-library only. A generation consumes one of the 32 allowed
attempts BEFORE it starts. Truncated/failed attempts are terminal, not silently
retried on resume. Identical full-model masks may share an explicit alias.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import re
from typing import Mapping

from .artifacts import read_checkpoint, save_checkpoint
from .calibration import canonical_hash, token_hash

KIND = "lfm_protocol_pilot"
CONDITIONS = ("unpruned", "reap", "replaceability_only", "frequency")
MAXIMUM_GENERATIONS = 32
MAX_FILE_BYTES, MAX_DIRECTORY_BYTES = 8 * 1024**2, 64 * 1024**2
FILES = {"run_metadata.json", "manifest.json", "calibration_expected_metadata.json",
         "calibration_validation.json", "records.json", "status.json", "runtime.json",
         "runtime_gpu.json", "model_config.json", "prompts.json", "masks.json", "summary.json"}
GENERATION_POLICY = {"max_new_tokens": 2048, "do_sample": False, "num_beams": 1,
                     "num_return_sequences": 1, "repetition_penalty": 1.0, "use_cache": True,
                     "batch_size": 1, "fresh_cache_per_response": True, "seed": 1234,
                     "stop_at_reasoning_end": False, "dtype": "bfloat16",
                     "attention_implementation": "sdpa", "experts_implementation": "eager",
                     "generation_config_source": "fresh_config_native_special_token_ids_only"}


def protocol_metadata(manifest: Mapping, verified_calibration: Mapping, expected_metadata: Mapping) -> dict:
    """Identity shared with the launcher, independent of pilot source commits.

    The caller must first validate the manifest and the complete calibration
    bundle. This cheap helper additionally checks the supplied report linkage.
    """
    if (verified_calibration.get("valid") is not True or verified_calibration.get("mask_ready") is not True
            or verified_calibration.get("envelope_checksums_verified") is not True
            or verified_calibration.get("protocol_sha256") != expected_metadata.get("protocol_sha256")
            or expected_metadata.get("protocol_sha256") != canonical_hash(expected_metadata.get("protocol"))):
        raise ValueError("A complete externally anchored calibration validation report is required")
    digest = verified_calibration.get("statistics_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Missing finalized calibration statistics digest")
    if any(manifest.get(key) != verified_calibration.get(key) for key in ("model_id", "model_revision")):
        raise ValueError("Pilot and calibration model identities differ")
    protocol = {"manifest_sha256": canonical_hash(manifest), "model_id": manifest["model_id"],
                "model_revision": manifest["model_revision"], "calibration_statistics_sha256": digest,
                "calibration_protocol_sha256": verified_calibration["protocol_sha256"],
                "expected_runtime": copy.deepcopy(expected_metadata["protocol"]["expected_runtime"]),
                "generation": copy.deepcopy(GENERATION_POLICY), "maximum_generations": MAXIMUM_GENERATIONS,
                "conditions": list(CONDITIONS), "pruning_ratio": 0.5,
                "score_reduction": "selected-token mean", "retry_incomplete_attempts": False,
                "coding_execution": False}
    return {"schema_version": 1, "kind": KIND, "semantic_run_sha256": canonical_hash(protocol), "protocol": protocol}


def schedule(items: list[dict]) -> list[tuple[dict, str]]:
    """Interleave four domains, then rotate condition order on each item."""
    if len(items) != 8 or len({item["item_id"] for item in items}) != 8:
        raise ValueError("Exactly eight uniquely identified pilot items are required")
    domains = ("mathematics", "coding", "science_reasoning", "instruction_following")
    grouped = {domain: [item for item in items if item["domain"] == domain] for domain in domains}
    if any(len(group) != 2 for group in grouped.values()):
        raise ValueError("Pilot requires two items in each of the four fixed domains")
    interleaved = [grouped[domain][index] for index in range(2) for domain in domains]
    return [(item, CONDITIONS[(offset + index) % 4])
            for index, item in enumerate(interleaved) for offset in range(4)]


def pair_key(item: Mapping, condition: str) -> str:
    if condition not in CONDITIONS or not isinstance(item.get("item_id"), str) or not item["item_id"]:
        raise ValueError("Invalid pilot item/condition")
    return f"{item['item_id']}::{condition}"


def response_identity(metadata, item, prompt, mask, generation_config):
    """Semantic equality excludes condition labels when actual masks coincide."""
    if not isinstance(prompt.get("input_token_ids"), list) or not prompt["input_token_ids"]:
        raise ValueError("Missing saved prompt tokens")
    if prompt.get("input_tokens_sha256") != token_hash(prompt["input_token_ids"]):
        raise ValueError("Prompt token checksum mismatch")
    if prompt.get("item_id") != item["item_id"] or prompt.get("user_prompt") != item["user_prompt"]:
        raise ValueError("Prompt does not belong to this frozen item")
    if not isinstance(mask.get("mask_sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", mask["mask_sha256"]):
        raise ValueError("Missing complete model mask hash")
    identity = {"semantic_run_sha256": metadata["semantic_run_sha256"], "item_sha256": canonical_hash(item),
                "prompt_sha256": canonical_hash(prompt), "mask_sha256": mask["mask_sha256"],
                "generation_config_sha256": canonical_hash(generation_config)}
    return {**identity, "semantic_response_sha256": canonical_hash(identity)}


def validate_record_document(document: Mapping, metadata: Mapping) -> dict:
    """Cheap pre-GPU resume gate; full prompt/mask equality is checked later."""
    if (document.get("schema_version") != 1 or document.get("kind") != KIND
            or document.get("semantic_run_sha256") != metadata.get("semantic_run_sha256")
            or document.get("maximum_generations") != MAXIMUM_GENERATIONS
            or not isinstance(document.get("records"), dict) or not isinstance(document.get("invocations"), list)):
        raise ValueError("Incompatible pilot record ledger")
    records = document["records"]
    if len(records) > MAXIMUM_GENERATIONS:
        raise ValueError("More than 32 pilot pairs in ledger")
    for key, record in records.items():
        if record.get("pair_id") != key or record.get("condition") not in CONDITIONS:
            raise ValueError("Malformed pilot record key/condition")
        if record.get("state") not in {"inflight", "finished", "alias"}:
            raise ValueError("Unknown pilot record state")
        identity = record.get("identity", {})
        payload = {k: v for k, v in identity.items() if k != "semantic_response_sha256"}
        if (identity.get("semantic_run_sha256") != metadata["semantic_run_sha256"]
                or identity.get("semantic_response_sha256") != canonical_hash(payload)):
            raise ValueError("Record semantic identity mismatch")
        item, prompt = record.get("item", {}), record.get("prompt", {})
        if (pair_key(item, record["condition"]) != key or record.get("item_id") != item.get("item_id")
                or record.get("domain") != item.get("domain")
                or response_identity(metadata, item, prompt, {"mask_sha256": record.get("mask_sha256")},
                                     record.get("generation_config")) != identity):
            raise ValueError("Record content differs from its semantic question identity")
        if record["state"] == "alias":
            source = records.get(record.get("alias_of"), {})
            if (source.get("state") != "finished" or source.get("identity") != identity
                    or source.get("result", {}).get("finish_reason") not in {"eos", "token_limit"}):
                raise ValueError("Alias must point directly to an equivalent terminal generation")
        if record["state"] == "finished":
            result = record.get("result", {})
            ids = result.get("generated_token_ids")
            if (not isinstance(ids, list) or len(ids) > 2048
                    or any(type(token) is not int or not 0 <= token < 128000 for token in ids)
                    or not isinstance(result.get("raw_text"), str)
                    or result.get("generated_tokens_sha256") != token_hash(ids)
                    or result.get("finish_reason") not in {"eos", "token_limit", "time_cutoff", "error"}
                    or result.get("generated_code_executed") is not False):
                raise ValueError("Malformed terminal generation result")
            elapsed = result.get("elapsed_seconds")
            if elapsed is not None and (type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0):
                raise ValueError("Invalid generation duration")
    inflight = [key for key, value in records.items() if value["state"] == "inflight"]
    if len(inflight) > 1:
        raise ValueError("Multiple inflight responses violate single-worker accounting")
    return {"attempted_generations": sum(value["state"] != "alias" for value in records.values()),
            "terminal_pairs": sum(value["state"] != "inflight" for value in records.values()),
            "inflight": inflight, "aliases": sum(value["state"] == "alias" for value in records.values())}


class PilotRecords:
    """Single-writer checksummed/CAS records followed by the caller's v2 sync."""
    def __init__(self, directory, metadata, committer, *, resume=False):
        self.directory, self.metadata, self.committer = Path(directory), copy.deepcopy(metadata), committer
        self.digests, self.poisoned = {}, False
        if (metadata.get("kind") != KIND or metadata.get("schema_version") != 1
                or metadata.get("semantic_run_sha256") != canonical_hash(metadata.get("protocol"))):
            raise ValueError("Invalid semantic pilot metadata")
        entries = list(self.directory.iterdir()) if self.directory.exists() else []
        if entries and not resume:
            raise ValueError("Existing output requires explicit resume; never duplicate a pilot")
        if resume and not entries:
            raise ValueError("Cannot resume a missing/empty pilot output")
        for path in entries:
            if path.is_symlink() or not path.is_file():
                raise ValueError("Unexpected nested output/symlink")
            if path.name not in FILES:
                if path.name.endswith(".json.lock") and path.name[:-5] in FILES:
                    continue
                raise ValueError("Unknown output or unfinished temporary artifact; reconcile before resume")
            if path.stat().st_size > MAX_FILE_BYTES:
                raise ValueError("Pilot artifact exceeds 8 MiB")
            _, self.digests[path.name] = read_checkpoint(path)
        if sum(path.stat().st_size for path in entries) > MAX_DIRECTORY_BYTES:
            raise ValueError("Pilot directory exceeds 64 MiB")
        if resume and self.read("run_metadata.json") != metadata:
            raise ValueError("Resume semantic protocol mismatch")
        self.ensure("run_metadata.json", metadata)
        document = self.read("records.json")
        if document is None:
            if resume and (self.read("summary.json") is not None or (self.read("status.json") or {}).get("attempted_generations", 0)):
                raise ValueError("Recorded pilot progress exists without its question ledger")
            document = {"schema_version": 1, "kind": KIND, "semantic_run_sha256": metadata["semantic_run_sha256"],
                        "maximum_generations": MAXIMUM_GENERATIONS, "records": {}, "invocations": []}
            self.write("records.json", document)
        progress = validate_record_document(document, metadata)
        for name in ("status.json", "summary.json"):
            saved = self.read(name)
            if saved is None:
                continue
            if saved.get("kind") != KIND or saved.get("semantic_run_sha256") != metadata["semantic_run_sha256"]:
                raise ValueError("Saved pilot progress belongs to another semantic protocol")
            for field in ("attempted_generations", "terminal_pairs", "aliases"):
                value = saved.get(field, 0)
                if type(value) is not int or not 0 <= value <= progress[field]:
                    raise ValueError("Saved progress is ahead of durable per-question records")
            if (saved.get("status") == "complete" or saved.get("all_pairs_terminal") is True) and progress["terminal_pairs"] != 32:
                raise ValueError("Completion status lacks all 32 terminal question records")
        self.document = document

    def read(self, name):
        if name not in self.digests:
            return None
        payload, digest = read_checkpoint(self.directory / name)
        if digest != self.digests[name]:
            raise ValueError("Pilot artifact changed concurrently")
        return payload

    def write(self, name, payload):
        import json
        if self.poisoned:
            raise RuntimeError("Prior persistence failed; reconcile durable artifacts before further writes")
        if name not in FILES:
            raise ValueError("Unknown pilot artifact")
        size = len(json.dumps(payload, sort_keys=True, allow_nan=False).encode()) + 1024
        if size > MAX_FILE_BYTES:
            raise ValueError("Pilot artifact exceeds 8 MiB")
        existing = sum(path.stat().st_size for path in self.directory.iterdir()) if self.directory.exists() else 0
        if existing + size > MAX_DIRECTORY_BYTES:
            raise ValueError("Atomic pilot write would exceed 64 MiB")
        try:
            self.digests[name] = save_checkpoint(self.directory / name, payload,
                                                expected_previous_sha256=self.digests.get(name))
            self.committer.commit()
        except BaseException:
            # A commit failure has an unknown remote outcome. In particular,
            # never replace a possibly committed completed answer with an error.
            self.poisoned = True
            raise

    def ensure(self, name, payload):
        previous = self.read(name)
        if previous is None:
            self.write(name, payload)
        elif previous != payload:
            raise ValueError(f"Immutable pilot artifact mismatch: {name}")

    def _save(self, changed):
        validate_record_document(changed, self.metadata)
        self.write("records.json", changed)
        self.document = changed

    def invocation(self, implementation):
        changed = copy.deepcopy(self.document)
        invocation_id = len(changed["invocations"]) + 1
        changed["invocations"].append({"invocation_id": invocation_id, **copy.deepcopy(implementation)})
        self._save(changed)
        return invocation_id

    def begin(self, item, condition, prompt, mask, generation_config, invocation_id):
        key = pair_key(item, condition)
        if key in self.document["records"]:
            raise ValueError("Pilot pair already attempted; no automatic retry/replay")
        if any(value["state"] == "inflight" for value in self.document["records"].values()):
            raise ValueError("Resolve the existing inflight attempt first")
        if validate_record_document(self.document, self.metadata)["attempted_generations"] >= MAXIMUM_GENERATIONS:
            raise ValueError("Hard 32-generation allowance exhausted")
        identity = response_identity(self.metadata, item, prompt, mask, generation_config)
        record = {"pair_id": key, "item_id": item["item_id"], "domain": item["domain"], "condition": condition,
                  "identity": identity, "item": copy.deepcopy(item), "prompt": copy.deepcopy(prompt),
                  "mask_sha256": mask["mask_sha256"], "generation_config": copy.deepcopy(generation_config),
                  "invocation_id": invocation_id, "state": "inflight"}
        changed = copy.deepcopy(self.document)
        for other_key, other in changed["records"].items():
            if (other["state"] == "finished" and other["identity"] == identity
                    and other["result"]["finish_reason"] in {"eos", "token_limit"}):
                record.update(state="alias", alias_of=other_key, alias_reason="identical_full_model_mask_and_generation_protocol")
                break
        changed["records"][key] = record
        self._save(changed)
        return record

    def finish(self, key, result):
        if self.document["records"].get(key, {}).get("state") != "inflight":
            raise ValueError("Only the current inflight response can be finalized once")
        changed = copy.deepcopy(self.document)
        changed["records"][key].update(state="finished", result=copy.deepcopy(result))
        self._save(changed)

    def recover_inflight(self, result_factory):
        """Explicit resume preserves the spent attempt, never regenerates it."""
        for key, record in list(self.document["records"].items()):
            if record["state"] == "inflight":
                result = result_factory(record["item"], "", [], "error", None)
                result.update(recovery="interrupted_without_durable_response", partial_tokens_recovered=False)
                self.finish(key, result)


def summarize(document, items):
    """Describe matched complete sets only, with no 8-item accuracy claim."""
    records = document["records"]
    matched, unmatched, complete_count, physical = [], [], 0, 0
    for item in items:
        answers = {}
        for condition in CONDITIONS:
            record = records.get(pair_key(item, condition), {})
            if record.get("state") == "alias":
                record = records[record["alias_of"]]
            result = record.get("result", {})
            if result.get("extraction", {}).get("complete") is True and result.get("finish_reason") == "eos":
                answers[condition] = {"extraction": result["extraction"], "grading": result.get("grading"),
                                      "coding": result.get("coding")}
                complete_count += 1
        (matched if len(answers) == len(CONDITIONS) else unmatched).append({"item_id": item["item_id"],
            "domain": item["domain"], "complete_conditions": list(answers),
            **({"results": answers} if len(answers) == len(CONDITIONS) else {})})
    physical = sum(record["state"] != "alias" for record in records.values())
    elapsed = [record.get("result", {}).get("elapsed_seconds") for record in records.values() if record["state"] == "finished"]
    return {"schema_version": 1, "kind": KIND, "semantic_run_sha256": document["semantic_run_sha256"],
            "maximum_generations": MAXIMUM_GENERATIONS, "attempted_generations": physical,
            "terminal_pairs": sum(record["state"] != "inflight" for record in records.values()),
            "complete_answers_including_aliases": complete_count,
            "aliases": sum(record["state"] == "alias" for record in records.values()),
            "all_pairs_terminal": len(records) == 32 and all(r["state"] != "inflight" for r in records.values()),
            "matched_complete_items": matched, "unmatched_items": unmatched,
            "recorded_generation_seconds": sum(value for value in elapsed if value is not None),
            "unknown_duration_attempts": sum(value is None for value in elapsed),
            "generated_code_executed": False, "benchmark_accuracy_claim": False,
            "limitations": ["Eight protocol probes are not representative domain accuracy or evidence of method superiority.",
                            "Incomplete/truncated answers remain recorded and are excluded from matched comparisons.",
                            "Coding outputs require a separately isolated, bounded CPU evaluator."]}


__all__ = ["PilotRecords", "protocol_metadata", "validate_record_document", "response_identity", "schedule", "summarize"]
