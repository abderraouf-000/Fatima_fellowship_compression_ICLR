#!/usr/bin/env python3
"""Bounded 8-question x 4-condition LFM protocol pilot, never a benchmark sweep.

Caller supplies a budget-reserved single-GPU Sandbox with a 5400-second hard
lifetime. Calibration is mounted read-only; outputs use explicit Volume v2 sync.
No cloud API, automatic retry, generated-code execution, or import-time models.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.lfm_mixed_calibration import Deadline, DeadlineReached, EXPECTED_RUNTIME, resolve_output
from src.mixed_domain_pruning.artifacts import read_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash, token_hash
from src.mixed_domain_pruning.pilot_records import (
    CONDITIONS, KIND, PilotRecords, pair_key, protocol_metadata, response_identity,
    schedule, summarize, validate_record_document,
)


def verify_model_configuration(actual, saved):
    """Compare JSON identities: saved JSON stringifies integer id2label keys.

    No model fields are removed or ignored. Architecture/value changes still
    fail closed, using the same canonical serialization as saved artifacts.
    """
    if canonical_hash(actual) != canonical_hash(saved):
        changed = sorted(str(k) for k in set(actual) | set(saved)
                         if canonical_hash(actual.get(k)) != canonical_hash(saved.get(k)))
        raise ValueError(f"Loaded model configuration differs from verified full calibration: {changed}")


def render_prompts(tokenizer, items):
    prompts = {}
    if not isinstance(tokenizer.chat_template, str) or not tokenizer.chat_template:
        raise ValueError("Native tokenizer chat template is required")
    for item in items:
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": item["user_prompt"]}],
                                                 tokenize=False, add_generation_prompt=True)
        if not rendered.rstrip().endswith("<think>"):
            raise ValueError("Prompt lacks the pinned model's native reasoning prefix")
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        if not isinstance(ids, list) or not ids or any(type(t) is not int or not 0 <= t < 128000 for t in ids):
            raise ValueError("Invalid saved prompt token IDs")
        prompts[item["item_id"]] = {"item_id": item["item_id"], "user_prompt": item["user_prompt"],
            "rendered_prompt": rendered, "input_token_ids": ids, "input_tokens_sha256": token_hash(ids),
            "native_chat_template_sha256": canonical_hash(tokenizer.chat_template), "system_prompt": None}
    return {"schema_version": 1, "chat_template": tokenizer.chat_template, "prompts": prompts}


def fresh_generation_config(native_config, factory):
    """Only special-token IDs transfer from checkpoint defaults; no sampling leak."""
    eos = copy.deepcopy(native_config.eos_token_id)
    eos_list = eos if isinstance(eos, list) else [eos]
    if not eos_list or any(type(value) is not int or not 0 <= value < 128000 for value in eos_list):
        raise ValueError("Missing/invalid native EOS token IDs")
    pad = native_config.pad_token_id
    if pad is None:
        pad = eos_list[0]
    values = {"max_new_tokens": 2048, "do_sample": False, "num_beams": 1,
              "num_return_sequences": 1, "repetition_penalty": 1.0, "use_cache": True,
              "min_new_tokens": None, "min_length": 0, "temperature": 1.0,
              "top_p": 1.0, "top_k": 50, "typical_p": 1.0,
              "bos_token_id": native_config.bos_token_id, "eos_token_id": eos, "pad_token_id": pad,
              "forced_bos_token_id": None, "forced_eos_token_id": None,
              "bad_words_ids": None, "suppress_tokens": None, "begin_suppress_tokens": None,
              "sequence_bias": None, "stop_strings": None,
              "return_dict_in_generate": False, "output_scores": False}
    return factory(**values)


@contextmanager
def isolated_generation_defaults(model, clean_config):
    """Block Transformers5.12.1's None-field fallback to checkpoint defaults.

    Supplying generation_config alone is insufficient: _prepare_generation_config
    fills its None fields from model.generation_config. Temporarily give that
    fallback the same clean policy, then restore the original object on all paths.
    """
    native = model.generation_config
    try:
        model.generation_config = copy.deepcopy(clean_config)
        yield
    finally:
        model.generation_config = native


def capture_stream_tokens(partial, token_values, prompt_ids):
    """Accept HF streamer's one prefill, then batch-one generated token IDs."""
    if not partial.get("prefill_received", False):
        if token_values != [prompt_ids]:
            raise ValueError("Streamer prefill differs from frozen prompt")
        partial["prefill_received"] = True
        return
    if token_values and isinstance(token_values[0], list):
        if len(token_values) != 1:
            raise ValueError("Only batch-one decoding is allowed")
        token_values = token_values[0]
    if (not isinstance(token_values, list) or any(type(token) is not int or not 0 <= token < 128000 for token in token_values)
            or len(partial["generated_token_ids"]) + len(token_values) > 2048):
        raise ValueError("Invalid or oversized streamed generation")
    partial["generated_token_ids"].extend(token_values)


def mask_artifact(model, statistics, provenance, *, builder=None):
    if builder is None:
        from src.mixed_domain_pruning.lfm_scoring import build_pruning_masks
        builder = build_pruning_masks
    masks = {"unpruned": {index: () for index in range(2, 40)}}
    for strategy in CONDITIONS[1:]:
        masks[strategy] = builder(model, statistics, strategy, 0.5,
                                  expected_provenance=provenance, reduction="mean")
    conditions = {}
    for strategy, removed in masks.items():
        cardinality = 0 if strategy == "unpruned" else 32
        if (set(removed) != set(range(2, 40)) or any(len(ids) != cardinality or len(set(ids)) != cardinality
                or any(type(i) is not int or not 0 <= i < 64 for i in ids) for ids in removed.values())):
            raise ValueError("All 38 layers need the exact validated 0/32 removed expert IDs")
        identity = {"model_id": provenance["model_id"], "model_revision": provenance["model_revision"],
                    "removed_ids": {str(index): sorted(ids) for index, ids in sorted(removed.items())},
                    "routing": "native_sigmoid_bias_selection_normalized_top4_retained_eligibility_only"}
        conditions[strategy] = {"pruning_ratio": 0 if strategy == "unpruned" else 0.5,
                                **identity, "mask_sha256": canonical_hash(identity)}
    return {"schema_version": 1, "statistics_sha256": statistics["statistics_sha256"],
            "conditions": conditions, "physical_parameter_removal": False}


def result_factory(item, raw_text, generated_ids, finish_reason, elapsed):
    from src.mixed_domain_pruning.pilot_protocol import extract_response, grade_noncode, extract_code
    extraction = extract_response(raw_text, finish_reason)
    result = {"raw_text": raw_text, "generated_token_ids": list(generated_ids),
              "generated_tokens_sha256": token_hash(list(generated_ids)), "finish_reason": finish_reason,
              "elapsed_seconds": elapsed, "extraction": extraction, "generated_code_executed": False}
    if item["domain"] == "coding":
        result["coding"] = extract_code(item, extraction)
        result["grading"] = {"status": "unscored", "correct": None, "reason": "separate_isolated_cpu_execution_required"}
    else:
        result["grading"] = grade_noncode(item, extraction)
    return result


def execute_pilot(items, prompts, masks, generation_config, store, deadline, *, generate,
                  decode, invocation_id, score=result_factory, mask_context=lambda mask: nullcontext(),
                  progress=lambda **fields: None, restored=lambda: None, clock=time.monotonic):
    """Dependency-injected no-replay loop; all attempts are durable before compute."""
    order = schedule(items)
    expected_keys = {pair_key(item, condition) for item, condition in order}
    if not set(store.document["records"]) <= expected_keys:
        raise ValueError("Ledger contains questions/conditions outside the frozen pilot")
    # Reconcile all prior records before any new generation, including aliases.
    for item, condition in order:
        key = pair_key(item, condition)
        old = store.document["records"].get(key)
        if old is not None:
            wanted = response_identity(store.metadata, item, prompts[item["item_id"]], masks[condition], generation_config)
            if old["identity"] != wanted:
                raise ValueError("Saved question/prompt/mask/generation semantics differ; refusing reuse")
    store.recover_inflight(score)
    for item, condition in order:
        key = pair_key(item, condition)
        if key in store.document["records"]:
            continue
        deadline.require(10)
        record = store.begin(item, condition, prompts[item["item_id"]], masks[condition], generation_config, invocation_id)
        if record["state"] == "alias":
            progress(phase="alias", current_pair=key, **validate_record_document(store.document, store.metadata))
            continue
        progress(phase="generation", current_pair=key, **validate_record_document(store.document, store.metadata))
        partial, begin = {"generated_token_ids": []}, clock()
        try:
            with mask_context(masks[condition]):
                response = generate(prompts[item["item_id"]], partial, deadline)
            restored()
            elapsed = clock() - begin
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("Invalid response duration")
            ids, raw, reason = response["generated_token_ids"], response["raw_text"], response["finish_reason"]
            result = score(item, raw, ids, reason, elapsed)
            store.finish(key, result)
        except BaseException as error:
            # Capture best-effort streamed IDs even if generation raised between
            # decoder steps; a hard host kill remains explicitly unrecoverable.
            if not store.poisoned and store.document["records"][key]["state"] == "inflight":
                ids = list(partial["generated_token_ids"])
                try:
                    raw = decode(ids)
                except Exception:
                    raw = ""
                result = score(item, raw, ids, "time_cutoff" if isinstance(error, DeadlineReached) else "error",
                               max(0, clock() - begin))
                result.update(error_type=type(error).__name__, error=str(error)[:1500], partial_tokens_recovered=bool(ids))
                store.finish(key, result)
            raise
        progress(phase="response_saved", current_pair=key, **validate_record_document(store.document, store.metadata))
        if reason == "time_cutoff":
            break
    return summarize(store.document, items)


def run(args):
    from scripts.lfm_bounded_canary import VolumeV2Committer
    from src.mixed_domain_pruning.calibration_validation import validate_calibration_bundle
    from src.mixed_domain_pruning.pilot_protocol import validate_manifest
    deadline = Deadline(args.deadline_epoch)
    deadline.require(120)
    manifest = json.loads(Path(args.manifest).read_text())
    validate_manifest(manifest)
    expected = json.loads(Path(args.expected_calibration_metadata).read_text())
    # Full checksum/token/statistics/protocol validation is completed before
    # importing Torch or downloading tokenizer/model weights.
    validation = validate_calibration_bundle(args.calibration_dir, expected_metadata=expected)
    metadata = protocol_metadata(manifest, validation, expected)
    root, output = resolve_output(args.output_dir)
    calibration_root = Path(args.calibration_dir).resolve(strict=True)
    if output == calibration_root or output in calibration_root.parents or calibration_root in output.parents:
        raise ValueError("Pilot output must not overlap the immutable calibration directory")
    store = PilotRecords(output, metadata, VolumeV2Committer("/results", verified_version=args.volume_version), resume=args.resume)
    for name, payload in (("manifest.json", manifest), ("calibration_expected_metadata.json", expected),
                          ("calibration_validation.json", validation)):
        store.ensure(name, payload)
    if summarize(store.document, manifest["items"])["all_pairs_terminal"]:
        raise ValueError("Pilot already terminal; do not launch/replay it")
    if len(store.document["records"]) == 32:
        raise ValueError("All 32 pilot pairs are spent; finalize interrupted metadata offline without another GPU run")
    frozen_items = {item["item_id"]: item for item in manifest["items"]}
    if any(record.get("item") != frozen_items.get(record.get("item_id")) for record in store.document["records"].values()):
        raise ValueError("Saved pilot question differs from the frozen manifest before model loading")
    if store.document["records"] and any(store.read(name) is None for name in ("prompts.json", "masks.json", "model_config.json", "runtime_gpu.json")):
        raise ValueError("Existing question attempts lack immutable prompt/mask/runtime artifacts")
    source_paths = ("scripts/lfm_protocol_pilot.py", "src/mixed_domain_pruning/pilot_records.py",
                    "src/mixed_domain_pruning/pilot_protocol.py", "src/mixed_domain_pruning/lfm_scoring.py",
                    "src/mixed_domain_pruning/calibration_validation.py", "src/mixed_domain_pruning/artifacts.py",
                    "src/mixed_domain_pruning/calibration.py", "scripts/lfm_mixed_calibration.py", "scripts/lfm_bounded_canary.py")
    invocation_id = store.invocation({"started_epoch": time.time(), "deadline_epoch": deadline.epoch,
        "source_files": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_paths}})
    state = {"schema_version": 1, "kind": KIND, "semantic_run_sha256": metadata["semantic_run_sha256"],
             "status": "running", "invocation_id": invocation_id, "volume_name": args.volume_name,
             "volume_version": 2, "deadline_epoch": deadline.epoch, "persistence_reserve_seconds": 60,
             "persistence_method": "explicit_v2_sync_mountpoint", "maximum_generations": 32,
             "generated_code_executed": False, **validate_record_document(store.document, metadata)}
    def status(**fields):
        state.update(fields, updated_epoch=time.time())
        durations = [r["result"]["elapsed_seconds"] for r in store.document["records"].values()
                     if r["state"] == "finished" and r["result"].get("elapsed_seconds") is not None
                     and r["result"].get("finish_reason") in {"eos", "token_limit"}]
        state["remaining_generation_seconds_estimate"] = ((32 - len(store.document["records"])) * sum(durations) / len(durations)
                                                          if durations else None)
        state["eta_is_observed_estimate_not_completion_guarantee"] = True
        store.write("status.json", state)
        print(json.dumps({key: state.get(key) for key in ("status", "phase", "current_pair", "attempted_generations", "terminal_pairs")}), flush=True)
    def interrupt(signum, frame):
        raise DeadlineReached(f"Signal {signum}; retain partial response and last committed ledger")
    handlers = {}
    try:
        status(phase="persistence_probe")
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
            handlers[signum] = signal.signal(signum, interrupt)
        signal.setitimer(signal.ITIMER_REAL, deadline.require())
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ.setdefault("HF_HOME", "/tmp/lfm-protocol-pilot-hf")
        for name in ("HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "TRANSFORMERS_CACHE"):
            if name in os.environ:
                cache = Path(os.environ[name]).resolve()
                if cache == root or root in cache.parents or cache == calibration_root or calibration_root in cache.parents:
                    raise ValueError("Model cache must not use either research Volume")
        store.ensure("runtime.json", {"python": platform.python_version(), "platform": platform.platform(),
            "packages": sorted({f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions() if d.metadata.get("Name")})})
        import torch
        import transformers
        from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, StoppingCriteria, StoppingCriteriaList, LogitsProcessor, LogitsProcessorList
        from transformers.generation.streamers import BaseStreamer
        from src.mixed_domain_pruning.lfm_scoring import apply_lfm_pruning
        actual = {**EXPECTED_RUNTIME, "torch": torch.__version__, "transformers": transformers.__version__,
                  "cuda_runtime": torch.version.cuda, "datasets": importlib.metadata.version("datasets"),
                  "accelerate": importlib.metadata.version("accelerate")}
        if actual != EXPECTED_RUNTIME or actual != metadata["protocol"]["expected_runtime"]:
            raise ValueError("Execution runtime differs from pinned calibration/canary")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise ValueError("Exactly one BF16-capable CUDA device required")
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        gpu = torch.cuda.get_device_properties(0)
        store.ensure("runtime_gpu.json", {**actual, "gpu_name": gpu.name, "gpu_total_bytes": gpu.total_memory})
        deadline.require(120)
        status(phase="tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(manifest["model_id"], revision=manifest["model_revision"], trust_remote_code=False, token=False)
        prompts = render_prompts(tokenizer, manifest["items"])
        store.ensure("prompts.json", prompts)
        deadline.require(120)
        status(phase="model_loading")
        model = AutoModelForCausalLM.from_pretrained(manifest["model_id"], revision=manifest["model_revision"], dtype=torch.bfloat16,
            device_map="cuda:0", trust_remote_code=False, token=False, attn_implementation="sdpa", experts_implementation="eager").eval()
        torch.cuda.synchronize()
        if (getattr(model.config, "_commit_hash", None) != manifest["model_revision"]
                or {p.dtype for p in model.parameters()} != {torch.bfloat16}
                or {p.device.type for p in model.parameters()} != {"cuda"}):
            raise ValueError("Loaded model revision/precision/device mismatch")
        saved_model = read_checkpoint(calibration_root / "model_config.json")[0]
        verify_model_configuration(model.config.to_dict(), saved_model["model"])
        statistics = read_checkpoint(calibration_root / "statistics.json")[0]
        provenance = read_checkpoint(calibration_root / "provenance.json")[0]
        masks = mask_artifact(model.model, statistics, provenance)
        store.ensure("masks.json", masks)
        generation = fresh_generation_config(model.generation_config, GenerationConfig)
        full_generation_config = generation.to_dict()
        store.ensure("model_config.json", {"model": model.config.to_dict(), "checkpoint_generation_defaults": model.generation_config.to_dict(),
                                          "pilot_generation_config": full_generation_config})
        original_config_hash, original_generation_hash = canonical_hash(model.config.to_dict()), canonical_hash(model.generation_config.to_dict())
        originals = {i: model.model.layers[i].feed_forward.route_tokens_to_experts for i in range(2, 40)}
        def check_restored():
            if (canonical_hash(model.config.to_dict()) != original_config_hash
                    or canonical_hash(model.generation_config.to_dict()) != original_generation_hash
                    or any(model.model.layers[i].feed_forward.route_tokens_to_experts != route for i, route in originals.items())
                    or any(hasattr(model.model.layers[i].feed_forward, "_mixed_domain_pruning_mask") for i in originals)):
                raise ValueError("Mask context failed to restore native routing/configuration")
        def masking(mask):
            if mask["pruning_ratio"] == 0:
                return nullcontext()
            return apply_lfm_pruning(model.model, {int(i): tuple(ids) for i, ids in mask["removed_ids"].items()})
        class StopAtDeadline(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return torch.full((input_ids.shape[0],), deadline.remaining() <= 0, device=input_ids.device, dtype=torch.bool)
        class FiniteLogits(LogitsProcessor):
            def __call__(self, input_ids, scores):
                if not torch.isfinite(scores).all():
                    raise ValueError("Non-finite generation logits")
                return scores
        def generate(prompt, partial, work_deadline):
            class Capture(BaseStreamer):
                def put(self, value):
                    capture_stream_tokens(partial, value.detach().cpu().tolist(), prompt["input_token_ids"])
                def end(self):
                    pass
            torch.manual_seed(1234)
            torch.cuda.manual_seed_all(1234)
            ids = torch.tensor([prompt["input_token_ids"]], dtype=torch.long, device="cuda")
            # Fresh inputs/cache and a fresh copy of our own GenerationConfig
            # prevent state/defaults from leaking between conditions.
            with isolated_generation_defaults(model, generation), torch.inference_mode():
                generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                    generation_config=copy.deepcopy(generation), streamer=Capture(),
                    stopping_criteria=StoppingCriteriaList([StopAtDeadline()]),
                    logits_processor=LogitsProcessorList([FiniteLogits()]))
            torch.cuda.synchronize()
            tokens = generated[0, ids.shape[1]:].cpu().tolist()
            if partial["generated_token_ids"] != tokens:
                raise ValueError("Streamed and returned generation token IDs disagree")
            eos = generation.eos_token_id if isinstance(generation.eos_token_id, list) else [generation.eos_token_id]
            reason = "eos" if tokens and tokens[-1] in eos else ("time_cutoff" if work_deadline.remaining() <= 0 else "token_limit")
            if reason == "token_limit" and len(tokens) != 2048:
                raise ValueError("Generation stopped without EOS, deadline or full token budget")
            return {"generated_token_ids": tokens, "raw_text": tokenizer.decode(tokens, skip_special_tokens=False), "finish_reason": reason}
        summary = execute_pilot(manifest["items"], prompts["prompts"], masks["conditions"], full_generation_config,
            store, deadline, generate=generate, decode=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
            invocation_id=invocation_id, mask_context=masking, restored=check_restored, progress=status)
        store.write("summary.json", summary)
        status(status="complete" if summary["all_pairs_terminal"] else "stopped_deadline", phase="complete" if summary["all_pairs_terminal"] else "incomplete",
               **validate_record_document(store.document, metadata), complete_answers=summary["complete_answers_including_aliases"])
        return 0 if summary["all_pairs_terminal"] else 2
    except BaseException as error:
        signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            summary = summarize(store.document, manifest["items"])
            store.write("summary.json", summary)
            status(status="stopped_deadline" if isinstance(error, DeadlineReached) else "failed", phase=state.get("phase", "unknown"),
                   error_type=type(error).__name__, error=str(error)[:1500], **validate_record_document(store.document, metadata))
        except BaseException as persistence_error:
            print(f"Final pilot persistence failed: {persistence_error}", file=sys.stderr, flush=True)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--calibration-dir", required=True)
    parser.add_argument("--expected-calibration-metadata", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--volume-name", required=True)
    parser.add_argument("--volume-version", type=int, choices=[2], required=True)
    parser.add_argument("--deadline-epoch", type=float, required=True)
    parser.add_argument("--resume", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
