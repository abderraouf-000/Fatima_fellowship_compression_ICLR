"""Offline synthetic bundles; no file, network, Torch, or Modal dependency."""

import copy
import subprocess
import sys

import pytest

from src.mixed_domain_pruning.calibration import build_calibration, canonical_hash, token_hash
from src.mixed_domain_pruning.canary_validation import DOMAINS, STRATEGIES, verify_canary_bundle

ENTRYPOINT = "a" * 64
REVISION = "b" * 40


def envelope(payload):
    return {"schema_version": 1, "payload": copy.deepcopy(payload), "payload_sha256": canonical_hash(payload)}


def repack(bundle, name, payload):
    bundle[name] = envelope(payload)


@pytest.fixture
def bundle():
    source = {
        "model_id": "LiquidAI/LFM2.5-24B-A2B", "model_revision": REVISION, "dtype": "bfloat16",
        "calibration": {"sequences": 512, "sequence_length": 1028, "total_tokens": 526336, "seed": 1234,
                        "include_answers": True, "add_generation_prompt": True, "append_eos": True,
                        "source_order": ["alpaca", "GSM8K", "CodeAlpaca"],
                        "sources": [{"name": name, "dataset_id": name, "revision": "c" * 40,
                                     "configuration": None, "split": "train", "percent": percent}
                                    for name, percent in (("alpaca", 30), ("GSM8K", 35), ("CodeAlpaca", 35))]},
    }
    recipe = copy.deepcopy(source)
    recipe["calibration"].update(sequences=3, total_tokens=3084)
    recipe["status"] = "engineering_canary_not_scientific_results"

    class Tokenizer:
        chat_template = "synthetic-chat-template"
        eos_token = "<eos>"
        def apply_chat_template(self, messages, **kwargs):
            return "|".join(message["content"] for message in messages)
        def __call__(self, text, **kwargs):
            return {"input_ids": list(text.encode())}

    rows = {"alpaca": [(1, {"instruction": "a" * 1100, "output": "b"})],
            "GSM8K": [(2, {"question": "c" * 1100, "answer": "d"})],
            "CodeAlpaca": [(3, {"instruction": "e" * 1100, "output": "f"})]}
    blocks, manifest = build_calibration(recipe, Tokenizer(), rows)
    config = {"model_type": "lfm2_moe", "num_hidden_layers": 4, "num_dense_layers": 2,
              "num_experts": 8, "num_experts_per_tok": 2, "vocab_size": 512}
    provenance = {"model_revision": REVISION, "model_id": recipe["model_id"],
                  "token_manifest_sha256": canonical_hash(manifest), "source_config_sha256": canonical_hash(source),
                  "canary_recipe_sha256": canonical_hash(recipe), "purpose": "engineering_canary"}
    runtime = {"transformers": "5.12.1", "parameter_dtypes": ["torch.bfloat16"],
               "experts_implementation": "eager", "attention_implementation": "sdpa"}
    config_hash = canonical_hash(config)
    signature = canonical_hash({"config": config_hash, "runtime": runtime, "provenance": provenance, "schema": 1})
    counts = [3084, 3084, 0, 0, 0, 0, 0, 0]
    sums = {"reap": [9252.0, 12336.0, 0., 0., 0., 0., 0., 0.],
            "energy": [27756.0, 49344.0, 0., 0., 0., 0., 0., 0.],
            "replaceability_only": [3084.0, 24672.0, 0., 0., 0., 0., 0., 0.]}
    raw = {"schema_version": 1, "signature": signature, "config_sha256": config_hash,
           "runtime": runtime, "provenance": provenance,
           "completed_batches": [f"{i}:{token_hash(block)}" for i, block in enumerate(blocks)],
           "layers": {str(index): {"tokens": 3084, "calls": 3, "counts": copy.deepcopy(counts),
                                   "sums": copy.deepcopy(sums)} for index in (2, 3)}}
    stats = copy.deepcopy(raw)
    for layer in stats["layers"].values():
        layer["means"] = {key: [value / n if n else 0.0 for value, n in zip(values, counts)]
                          for key, values in sums.items()}
        layer["frequency"] = [n / 3084 for n in counts]
        layer["unobserved_experts"] = list(range(2, 8))
    stats["statistics_sha256"] = canonical_hash(stats)
    checks = [{"strategy": strategy, "ratio": ratio, "reduction": "mean",
               "masks_removed_ids": {str(index): list(range(2, 2 + int(8 * ratio))) for index in (2, 3)},
               "all_layers_observed": True, "removed_experts_never_selected": True,
               "native_output_restored_exactly": True}
              for strategy in STRATEGIES for ratio in (0.25, 0.5)]
    data = {
        "status.json": {"schema_version": 1, "kind": "lfm_engineering_canary", "status": "engineering_pass",
                        "phase": "complete", "started_epoch": 10000, "updated_epoch": 10025,
                        "deadline_epoch": 11700, "persistence_reserve_seconds": 60, "volume_name": "synthetic-v2",
                        "volume_version": 2, "persistence_method": "explicit_v2_sync_mountpoint",
                        "entrypoint_sha256": ENTRYPOINT, "source_config_sha256": canonical_hash(source),
                        "canary_recipe_sha256": canonical_hash(recipe), "completed_blocks": 3, "total_blocks": 3,
                        "completed_generations": 4, "scientific_results": False},
        "recipe.json": {"source": source, "canary": recipe},
        "runtime.json": {"python": "3.12.1", "platform": "Linux", "packages": ["transformers==5.12.1"]},
        "runtime_gpu.json": {"transformers": "5.12.1", "torch": "2.14.0", "cuda_runtime": "13.0",
                             "gpu_name": "synthetic", "gpu_total_bytes": 100, "seed": 1234,
                             "dtype": "bfloat16", "attention_implementation": "sdpa",
                             "experts_implementation": "eager", "tf32": False},
        "calibration_tokens.json": {"blocks": blocks}, "calibration_manifest.json": manifest,
        "template_probe.json": {"rendered_prompt": "assistant\n<think>", "chat_template": Tokenizer.chat_template},
        "model_config.json": {"model": config, "generation_defaults": {"eos_token_id": 2}},
        "provenance.json": provenance, "parity.json": {"native_instrumented_exact_match": True, "max_absolute_difference": 0.0},
        "raw_accumulators.json": raw, "statistics.json": stats, "mask_checks.json": {"checks": checks},
        "summary.json": {"kind": "engineering_canary_not_scientific_results", "engineering_checks_passed": True,
                         "generation_protocol_smoke_passed": True, "generation_correctness_evaluated": False,
                         "full_experiment_authorized": False, "calibration_blocks": 3, "calibration_tokens": 3084,
                         "model_load_seconds": 5., "calibration_block_seconds": [1., 1., 1.],
                         "calibration_tokens_per_second": 1028., "peak_cuda_allocated_bytes": 10,
                         "peak_cuda_reserved_bytes": 20, "elapsed_seconds": 25.,
                         "unobserved_experts_per_layer": {"2": 6, "3": 6}},
    }
    for domain in DOMAINS:
        data[f"generation_{domain}.json"] = {
            "domain": domain, "prompt": f"Synthetic {domain} question", "rendered_prompt": "assistant\n<think>",
            "input_token_ids": [1, 3], "generated_token_ids": [30, 31, 2],
            "raw_text": "Consider this.</think>42<|im_end|>",
            "generation_overrides": {"max_new_tokens": 512, "do_sample": False, "repetition_penalty": 1.0, "use_cache": True},
            "unpruned": True, "finish_reason": "eos", "elapsed_seconds": 2., "new_tokens_per_second": 1.5,
            "extraction": {"status": "complete", "final_text": "42", "reasoning_complete": True, "truncated": False},
            "correctness_evaluated": False, "generated_code_executed": False,
        }
    return {name: envelope(payload) for name, payload in data.items()}


def verify(bundle):
    return verify_canary_bundle(bundle, ENTRYPOINT, REVISION)


def test_complete_bundle_and_zero_observation_experts_are_valid(bundle):
    original = copy.deepcopy(bundle)
    result = verify(bundle)
    assert result["complete"] and result["engineering_checks_passed"] and result["generation_protocol_smoke_passed"]
    assert result["mask_checks_verified"] == 6 and result["completed_blocks"] == 3
    assert result["timing"]["calibration_tokens_per_second"] == 1028
    assert result["scientific_results"] is False and result["full_experiment_authorized"] is False
    assert bundle == original


def test_module_does_not_import_torch_modal_or_transformers():
    command = "import sys; import src.mixed_domain_pruning.canary_validation; assert not {'torch','transformers','modal'} & sys.modules.keys()"
    result = subprocess.run([sys.executable, "-B", "-c", command], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name", ["status.json", "provenance.json", "statistics.json", "generation_coding.json"])
def test_missing_required_success_artifacts_rejected(bundle, name):
    del bundle[name]
    with pytest.raises(ValueError, match="Missing required"):
        verify(bundle)


@pytest.mark.parametrize("alteration", ["missing_hash", "wrong_hash", "payload_tamper", "nan"])
def test_envelope_integrity_is_required(bundle, alteration):
    item = bundle["summary.json"]
    if alteration == "missing_hash":
        item.pop("payload_sha256")
    elif alteration == "wrong_hash":
        item["payload_sha256"] = "0" * 64
    elif alteration == "payload_tamper":
        item["payload"]["elapsed_seconds"] += 1
    else:
        item["payload"]["elapsed_seconds"] = float("nan")
    with pytest.raises(ValueError):
        verify(bundle)


def test_independent_entrypoint_and_model_revision_must_match(bundle):
    with pytest.raises(ValueError, match="Entrypoint"):
        verify_canary_bundle(bundle, "f" * 64, REVISION)
    with pytest.raises(ValueError, match="model/revision"):
        verify_canary_bundle(bundle, ENTRYPOINT, "f" * 40)


def test_rehashed_but_wrong_collector_provenance_is_rejected(bundle):
    payload = bundle["provenance.json"]["payload"]
    payload["token_manifest_sha256"] = "f" * 64
    repack(bundle, "provenance.json", payload)
    with pytest.raises(ValueError, match="provenance"):
        verify(bundle)


@pytest.mark.parametrize("filename,key,value", [
    ("parity.json", "native_instrumented_exact_match", False),
    ("parity.json", "max_absolute_difference", 0.1),
    ("status.json", "completed_blocks", 2),
    ("status.json", "completed_generations", 3),
    ("status.json", "scientific_results", True),
    ("status.json", "status", "done"),
    ("summary.json", "full_experiment_authorized", True),
    ("summary.json", "calibration_tokens_per_second", 1),
])
def test_completed_assertions_cannot_be_weakened(bundle, filename, key, value):
    payload = bundle[filename]["payload"]
    payload[key] = value
    repack(bundle, filename, payload)
    with pytest.raises(ValueError):
        verify(bundle)


@pytest.mark.parametrize("kind", ["duplicate", "missing", "wrong_mask", "failed_restoration"])
def test_six_unique_correct_restored_masks_are_required(bundle, kind):
    payload = bundle["mask_checks.json"]["payload"]
    checks = payload["checks"]
    if kind == "duplicate":
        checks[-1] = copy.deepcopy(checks[0])
    elif kind == "missing":
        checks.pop()
    elif kind == "wrong_mask":
        checks[0]["masks_removed_ids"]["2"] = [0, 1]
    else:
        checks[0]["native_output_restored_exactly"] = False
    repack(bundle, "mask_checks.json", payload)
    with pytest.raises(ValueError):
        verify(bundle)


def test_review_required_is_not_an_extraction_pass(bundle):
    item = bundle["generation_coding.json"]["payload"]
    item.update(raw_text="Still reasoning", generated_token_ids=[30] * 512,
                finish_reason="max_new_tokens", new_tokens_per_second=256.)
    item["extraction"] = {"status": "missing_reasoning_end", "final_text": None,
                          "reasoning_complete": False, "truncated": True}
    repack(bundle, "generation_coding.json", item)
    summary = bundle["summary.json"]["payload"]
    summary["generation_protocol_smoke_passed"] = False
    repack(bundle, "summary.json", summary)
    with pytest.raises(ValueError, match="Final status"):
        verify(bundle)
    status = bundle["status.json"]["payload"]
    status["status"] = "generation_review_required"
    repack(bundle, "status.json", status)
    result = verify(bundle)
    assert result["complete"] and result["engineering_checks_passed"]
    assert result["generation_protocol_smoke_passed"] is False


@pytest.mark.parametrize("kind", ["wrong_domain", "wrong_parser", "wrong_stop", "missing_tokens", "wrong_rate"])
def test_raw_generation_and_extraction_consistency(bundle, kind):
    item = bundle["generation_mathematics.json"]["payload"]
    if kind == "wrong_domain":
        item["domain"] = "coding"
    elif kind == "wrong_parser":
        item["extraction"]["final_text"] = "43"
    elif kind == "wrong_stop":
        item["finish_reason"] = "max_new_tokens"
    elif kind == "missing_tokens":
        item.pop("generated_token_ids")
    else:
        item["new_tokens_per_second"] = 1000
    repack(bundle, "generation_mathematics.json", item)
    with pytest.raises(ValueError):
        verify(bundle)


@pytest.mark.parametrize("terminal", ["failed", "stopped_deadline", "running"])
def test_partial_bundles_never_claim_success(bundle, terminal):
    status = copy.deepcopy(bundle["status.json"]["payload"])
    status.update(status=terminal, phase="model_loading", completed_blocks=0, completed_generations=0)
    if terminal != "running":
        status["error_type"] = "DeadlineReached" if terminal == "stopped_deadline" else "RuntimeError"
    partial = {"status.json": envelope(status), "recipe.json": bundle["recipe.json"]}
    result = verify(partial)
    assert result["partial"] and not result["complete"]
    assert not result["engineering_checks_passed"] and not result["generation_protocol_smoke_passed"]
    assert result["timing"] is None
    partial["recipe.json"]["payload_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checksum"):
        verify(partial)


def test_final_summary_does_not_override_failed_status(bundle):
    status = bundle["status.json"]["payload"]
    status.update(status="failed", error_type="RuntimeError")
    repack(bundle, "status.json", status)
    result = verify(bundle)
    assert result["partial"] and not result["engineering_checks_passed"]


def test_raw_state_and_statistics_must_be_identical_before_reduction(bundle):
    raw = bundle["raw_accumulators.json"]["payload"]
    raw["layers"]["2"]["sums"]["reap"][0] += 1
    repack(bundle, "raw_accumulators.json", raw)
    with pytest.raises(ValueError, match="committed raw"):
        verify(bundle)


@pytest.mark.parametrize("filename,payload", [
    ("calibration_tokens.json", {}),
    ("calibration_manifest.json", {"source_manifests": None}),
    ("model_config.json", {"model": []}),
    ("raw_accumulators.json", {"layers": None}),
    ("mask_checks.json", {"checks": [None]}),
])
def test_malformed_schemas_raise_value_error_not_success(bundle, filename, payload):
    repack(bundle, filename, payload)
    with pytest.raises(ValueError):
        verify(bundle)


def test_partial_claimed_progress_requires_persisted_state(bundle):
    status = copy.deepcopy(bundle["status.json"]["payload"])
    status.update(status="stopped_deadline", phase="calibration", completed_blocks=1, completed_generations=0,
                  error_type="DeadlineReached")
    with pytest.raises(ValueError, match="raw_accumulators"):
        verify({"status.json": envelope(status)})
