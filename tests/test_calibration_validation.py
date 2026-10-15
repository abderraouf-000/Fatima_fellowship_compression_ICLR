"""Synthetic offline bundle audits: no model/framework/cloud dependencies."""

import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

from src.mixed_domain_pruning.artifacts import save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash, token_hash
from src.mixed_domain_pruning.calibration_validation import (
    BLOCKS, EXPERTS, KIND, LENGTH, TOKENS, BundleValidationError,
    _validate_payloads, validate_calibration_bundle,
)


def finalize_from_raw(payloads):
    state = copy.deepcopy(payloads["raw_accumulators.json"]["collector"])
    for layer in state["layers"].values():
        layer["means"] = {name: [value / count if count else 0.0
                          for value, count in zip(values, layer["counts"])]
                          for name, values in layer["sums"].items()}
        layer["frequency"] = [count / layer["tokens"] for count in layer["counts"]]
        layer["unobserved_experts"] = [index for index, count in enumerate(layer["counts"]) if not count]
    payloads["statistics.json"] = state
    rehash_statistics(payloads)


def rehash_statistics(payloads):
    state = payloads["statistics.json"]
    state.pop("statistics_sha256", None)
    state["statistics_sha256"] = canonical_hash(state)
    if "summary.json" in payloads:
        payloads["summary.json"]["statistics_sha256"] = state["statistics_sha256"]


@pytest.fixture(scope="module")
def complete():
    # This deliberately creates an externally supplied synthetic launch identity;
    # tests must never obtain expectations from the mutable current checkout.
    sources = [
        {"name": name, "dataset_id": dataset, "revision": str(index) * 40,
         "configuration": "main" if name == "GSM8K" else None, "split": "train", "percent": percent}
        for index, (name, dataset, percent) in enumerate([
            ("alpaca", "tatsu-lab/alpaca", 30), ("GSM8K", "openai/gsm8k", 35),
            ("CodeAlpaca", "sahil2801/CodeAlpaca-20k", 35)], 1)
    ]
    recipe = {"model_id": "LiquidAI/LFM2.5-24B-A2B", "model_revision": "a" * 40,
              "dtype": "bfloat16", "calibration": {
                  "sequences": BLOCKS, "sequence_length": LENGTH, "total_tokens": TOKENS, "seed": 1234,
                  "include_answers": True, "add_generation_prompt": True, "append_eos": True,
                  "source_order": [source["name"] for source in sources], "sources": sources}}
    expected_runtime = {"torch": "2.14.1+cu130", "transformers": "5.12.1", "cuda_runtime": "13.0",
                        "datasets": "4.4.1", "accelerate": "1.11.0", "dtype": "bfloat16",
                        "attention_implementation": "sdpa", "experts_implementation": "eager",
                        "tf32": False, "seed": 1234}
    protocol = {"recipe": recipe, "expected_runtime": expected_runtime,
                "source_files": {"reviewed-at-launch.py": "b" * 64},
                "total_blocks": BLOCKS, "block_length": LENGTH, "evaluation": False,
                "checkpoint_every_blocks": 1,
                "score_reduction": "selected-token means and raw sums; frequency counts"}
    expected = {"schema_version": 1, "kind": KIND, "protocol": protocol,
                "protocol_sha256": canonical_hash(protocol)}
    runtime = {**expected_runtime, "gpu_name": "Synthetic test GPU", "gpu_total_bytes": 80 * 1024**3}
    template = {"chat_template": "synthetic-template", "rendered_prompt": "Hello\n<think>"}
    blocks = [[(index + offset) % 997 for offset in range(LENGTH)] for index in range(BLOCKS)]
    block_hashes = [token_hash(block) for block in blocks]
    manifests, offset = [], 0
    for source, count in zip(sources, (154, 179, 179)):
        flat = [token for block in blocks[offset:offset + count] for token in block]
        # Split each source into two complete rows. Both full row token hashes
        # are independently recoverable from the preserved packed token IDs.
        boundary = len(flat) // 3
        rows = [{"source_row_index": 10 + i, "source_row_sha256": "c" * 64,
                 "formatted_text_sha256": "d" * 64, "full_token_sha256": token_hash(flat[start:end]),
                 "full_token_count": end - start, "used_token_count": end - start,
                 "packed_start": start, "packed_end": end}
                for i, (start, end) in enumerate(((0, boundary), (boundary, len(flat))))]
        manifests.append({"source": source, "blocks": count, "tokens": count * LENGTH,
                          "token_sha256": token_hash(flat), "block_sha256": block_hashes[offset:offset + count],
                          "rows": rows})
        offset += count
    identity = {key: recipe[key] for key in ("model_id", "model_revision", "calibration")}
    manifest = {"schema_version": 1, "recipe": identity, "recipe_sha256": canonical_hash(identity),
                "total_tokens": TOKENS, "blocks_sha256": canonical_hash(block_hashes),
                "token_hash_encoding": "unsigned 32-bit little-endian token IDs; SHA-256",
                "tokenizer_chat_template_sha256": canonical_hash(template["chat_template"]),
                "tokenizer_eos_token": "<eos>", "source_manifests": manifests}
    model = {"model_type": "lfm2_moe", "num_hidden_layers": 40, "num_dense_layers": 2,
             "num_experts": EXPERTS, "num_experts_per_tok": 4, "hidden_size": 2048,
             "vocab_size": 128000, "norm_topk_prob": True, "use_expert_bias": True,
             "routed_scaling_factor": 1.0, "dtype": "bfloat16",
             "layer_types": ["full_attention" if index in range(2, 40, 4) else "conv" for index in range(40)]}
    provenance = {"model_id": recipe["model_id"], "model_revision": recipe["model_revision"], "purpose": KIND,
                  "protocol_sha256": expected["protocol_sha256"], "token_manifest_sha256": canonical_hash(manifest),
                  "runtime_sha256": canonical_hash(runtime)}
    collector_runtime = {"transformers": runtime["transformers"], "parameter_dtypes": ["torch.bfloat16"],
                         "experts_implementation": "eager", "attention_implementation": "sdpa"}
    count = TOKENS * 4 // EXPERTS
    state = {"schema_version": 1, "config_sha256": canonical_hash(model), "runtime": collector_runtime,
             "provenance": provenance, "completed_batches": [f"{i}:{digest}" for i, digest in enumerate(block_hashes)],
             "layers": {str(i): {"tokens": TOKENS, "calls": BLOCKS, "counts": [count] * EXPERTS,
                        "sums": {"reap": [2.0 * count] * EXPERTS, "energy": [4.0 * count] * EXPERTS,
                                 "replaceability_only": [2.0 * count] * EXPERTS}} for i in range(2, 40)}}
    state["signature"] = canonical_hash({"config": state["config_sha256"], "runtime": collector_runtime,
                                         "provenance": provenance, "schema": 1})
    times = [3.25] * BLOCKS
    payloads = {
        "run_metadata.json": expected, "recipe.json": recipe, "runtime_gpu.json": runtime,
        "runtime.json": {"python": "3.12.11", "platform": "Linux-test", "packages": [
            f"{name}=={runtime[name]}" for name in ("torch", "transformers", "datasets", "accelerate")]},
        "template_probe.json": template, "calibration_tokens.json": {"blocks": blocks},
        "calibration_manifest.json": manifest, "model_config.json": {"model": model, "generation_defaults": {}},
        "provenance.json": provenance,
        "raw_accumulators.json": {"schema_version": 1, "kind": KIND, "provenance": provenance,
            "completed_blocks": BLOCKS, "total_blocks": BLOCKS,
            "batch_ids_sha256": canonical_hash(state["completed_batches"]), "collector": state,
            "block_compute_seconds": times},
        "summary.json": {"kind": KIND, "calibration_blocks": BLOCKS, "calibration_tokens": TOKENS,
            "source_blocks": [154, 179, 179], "strategies_collected": ["reap", "replaceability_only", "energy", "frequency"],
            "evaluation_performed": False, "block_compute_seconds": times, "total_model_compute_seconds": sum(times)},
        "status.json": {"kind": KIND, "schema_version": 1, "status": "complete", "phase": "complete",
            "completed_blocks": BLOCKS, "total_blocks": BLOCKS, "protocol_sha256": expected["protocol_sha256"],
            "evaluation_performed": False, "volume_version": 2, "persistence_method": "explicit_v2_sync_mountpoint"},
    }
    finalize_from_raw(payloads)
    return payloads


@pytest.fixture
def bundle(complete):
    return copy.deepcopy(complete)


def check(payloads, expected=None):
    return _validate_payloads(payloads, expected or payloads["run_metadata.json"])


def test_import_is_stdlib_only():
    result = subprocess.run([sys.executable, "-B", "-c",
        "import sys; import src.mixed_domain_pruning.calibration_validation; "
        "assert all(k not in sys.modules for k in ('torch','transformers','datasets','modal'))"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_complete_synthetic_bundle_has_exact_counts_and_no_accuracy_claim(complete):
    result = check(complete)
    assert result["mask_ready"] is True and result["evaluation_ready"] is False
    assert result["calibration_tokens"] == 526336
    assert result["source_blocks"] == {"alpaca": 154, "GSM8K": 179, "CodeAlpaca": 179}
    assert result["source_rows"] == {"alpaca": 2, "GSM8K": 2, "CodeAlpaca": 2}
    assert result["sparse_layers"] == 38 and result["experts_per_layer"] == 64
    assert result["selections_per_layer"] == 2105344
    assert result["total_expert_selections"] == 80003072
    assert len(result["warnings"]) == 3


def test_expected_protocol_is_external_not_the_current_source_tree(bundle):
    expected = copy.deepcopy(bundle["run_metadata.json"])
    expected["protocol"]["source_files"]["reviewed-at-launch.py"] = "0" * 64
    expected["protocol_sha256"] = canonical_hash(expected["protocol"])
    with pytest.raises(BundleValidationError, match="externally supplied"):
        check(bundle, expected)
    expected["protocol_sha256"] = "bad"
    with pytest.raises(BundleValidationError, match="protocol digest"):
        check(bundle, expected)


def test_real_torch_distribution_version_may_omit_executed_cuda_suffix(bundle):
    bundle["runtime.json"]["packages"][0] = "torch==2.14.1"
    assert check(bundle)["mask_ready"] is True
    for mismatched in ("torch==2.14.0", "torch==2.14.1+cu129", "torch==2.14.1+cpu"):
        bundle["runtime.json"]["packages"][0] = mismatched
        with pytest.raises(BundleValidationError, match="runtime version"):
            check(bundle)


@pytest.mark.parametrize("change,match", [
    (lambda p: p["calibration_tokens.json"]["blocks"][0].__setitem__(0, 1000), "aggregate token/hash"),
    (lambda p: p["calibration_tokens.json"]["blocks"].pop(), "exactly 512"),
    (lambda p: p["calibration_tokens.json"]["blocks"][0].pop(), "exactly 1028"),
    (lambda p: p["calibration_tokens.json"]["blocks"][0].__setitem__(0, True), "token ID"),
    (lambda p: p["calibration_tokens.json"]["blocks"][0].__setitem__(0, 128000), "token ID"),
    (lambda p: p["calibration_manifest.json"]["source_manifests"][0].__setitem__("blocks", 155), "allocation/token"),
    (lambda p: p["calibration_manifest.json"]["source_manifests"][0]["rows"][1].__setitem__("packed_start", 0), "packed-token"),
    (lambda p: p["calibration_manifest.json"]["source_manifests"][0]["rows"][1].__setitem__("source_row_index", 10), "duplicate"),
    (lambda p: p["calibration_manifest.json"]["source_manifests"][0]["rows"][0].__setitem__("full_token_sha256", "0" * 64), "complete row token"),
    (lambda p: p["calibration_manifest.json"]["source_manifests"][0]["rows"][0].__setitem__("source_row_sha256", "x" * 64), "hexadecimal"),
    (lambda p: p["template_probe.json"].__setitem__("rendered_prompt", "no reasoning prefix"), "reasoning prefix"),
])
def test_token_row_manifest_integrity(bundle, change, match):
    change(bundle)
    with pytest.raises(BundleValidationError, match=match):
        check(bundle)


def test_only_final_source_row_may_be_truncated(bundle):
    row = bundle["calibration_manifest.json"]["source_manifests"][0]["rows"][0]
    row["full_token_count"] += 1
    with pytest.raises(BundleValidationError, match="only the final"):
        check(bundle)


@pytest.mark.parametrize("change,match", [
    (lambda p: p["runtime_gpu.json"].__setitem__("seed", 1235), "launch-time expectation"),
    (lambda p: p["runtime_gpu.json"].__setitem__("experts_implementation", "grouped_mm"), "launch-time expectation"),
    (lambda p: p["runtime.json"]["packages"].__setitem__(0, "torch==2.0.0"), "runtime version"),
    (lambda p: p["model_config.json"]["model"].__setitem__("num_dense_layers", 3), "architecture"),
    (lambda p: p["model_config.json"]["model"].__setitem__("num_experts_per_tok", 8), "architecture"),
    (lambda p: p["model_config.json"]["model"].__setitem__("dtype", "float32"), "BF16"),
    (lambda p: p["model_config.json"]["model"]["layer_types"].__setitem__(0, "full_attention"), "hybrid"),
    (lambda p: p["provenance.json"].__setitem__("runtime_sha256", "0" * 64), "linkage"),
    (lambda p: p["raw_accumulators.json"]["collector"]["completed_batches"].reverse(), "completed token sequence"),
    (lambda p: p["raw_accumulators.json"]["collector"]["layers"].pop("39"), "sparse layers"),
    (lambda p: p["raw_accumulators.json"].__setitem__("completed_blocks", 511), "exact 512"),
])
def test_model_runtime_and_prefix_fail_closed(bundle, change, match):
    change(bundle)
    with pytest.raises(BundleValidationError, match=match):
        check(bundle)


@pytest.mark.parametrize("issue,match", [
    ("means", "selected-token mean"), ("frequency", "all observed tokens"),
    ("raw_mismatch", "raw and finalized"), ("counts", "tokens × top-4"),
    ("counts_bool", "tokens × top-4"), ("calls", "incomplete token/block"),
    ("negative", "finite number"), ("energy_bound", "direction-off energy"),
    ("reap_bound", "norm-energy"), ("zeros_annotation", "unobserved-expert"),
    ("missing_score", "saliency fields"), ("vector_length", "score vector length"),
])
def test_reductions_selection_counts_and_formula_bounds(bundle, issue, match):
    raw = bundle["raw_accumulators.json"]["collector"]["layers"]["2"]
    final = bundle["statistics.json"]["layers"]["2"]
    if issue == "means":
        final["means"]["reap"][0] = raw["sums"]["reap"][0] / TOKENS
    elif issue == "frequency":
        final["frequency"][0] /= 4
    elif issue == "raw_mismatch":
        raw["sums"]["reap"][0] += 1
    elif issue == "zeros_annotation":
        final["unobserved_experts"] = [0]
    else:
        if issue == "counts":
            raw["counts"][0] += 1
        elif issue == "counts_bool":
            raw["counts"][0] = True
        elif issue == "calls":
            raw["calls"] -= 1
        elif issue == "negative":
            raw["sums"]["reap"][0] = -1
        elif issue == "energy_bound":
            raw["sums"]["replaceability_only"][0] = raw["sums"]["energy"][0] + 1
        elif issue == "reap_bound":
            raw["sums"]["reap"][0] *= 2
        elif issue == "missing_score":
            raw["sums"].pop("energy")
        elif issue == "vector_length":
            raw["sums"]["energy"].pop()
        finalize_from_raw(bundle)
    rehash_statistics(bundle)
    with pytest.raises(BundleValidationError, match=match):
        check(bundle)


def test_unobserved_expert_is_explicit_not_silently_divided_by_zero(bundle):
    layer = bundle["raw_accumulators.json"]["collector"]["layers"]["2"]
    for vector in [layer["counts"], *layer["sums"].values()]:
        vector[1] += vector[0]
        vector[0] = 0
    finalize_from_raw(bundle)
    result = check(bundle)
    assert result["unobserved_experts"]["2"] == [0]
    assert "never selected" in result["warnings"][-1]
    layer["sums"]["energy"][0] = 1
    finalize_from_raw(bundle)
    with pytest.raises(BundleValidationError, match="unobserved expert"):
        check(bundle)


@pytest.mark.parametrize("change,match", [
    (lambda p: p["statistics.json"].__setitem__("statistics_sha256", "0" * 64), "statistics digest"),
    (lambda p: p["summary.json"].__setitem__("statistics_sha256", "0" * 64), "summary"),
    (lambda p: p["summary.json"].__setitem__("calibration_tokens", 1), "summary"),
    (lambda p: p["status.json"].__setitem__("status", "running"), "incomplete"),
    (lambda p: p["status.json"].__setitem__("completed_blocks", 511), "incomplete"),
    (lambda p: p["raw_accumulators.json"]["block_compute_seconds"].__setitem__(0, float("inf")), "finite number"),
])
def test_completion_digest_timing_and_summary_integrity(bundle, change, match):
    change(bundle)
    with pytest.raises(BundleValidationError, match=match):
        check(bundle)


def test_aggregate_timing_allows_rounding_but_not_changed_measurements(bundle):
    total = bundle['summary.json']['total_model_compute_seconds']
    bundle['summary.json']['total_model_compute_seconds'] = math.nextafter(total, math.inf)
    assert check(bundle)['valid']
    bundle['summary.json']['total_model_compute_seconds'] = total + 0.001
    with pytest.raises(BundleValidationError, match='summary'):
        check(bundle)


def test_public_validator_reads_envelopes_without_mutation_and_rejects_corruption(complete):
    # Delete the synthetic on-disk bundle immediately; do not retain multi-MiB
    # pytest artifacts on the researcher's nearly full host filesystem.
    with tempfile.TemporaryDirectory(prefix="lfm-validator-test-") as directory:
        root = Path(directory)
        for name, payload in complete.items():
            save_checkpoint(root / name, payload)
        before = {path.name: (path.stat().st_size, path.stat().st_mtime_ns) for path in root.iterdir()}
        result = validate_calibration_bundle(root, expected_metadata=complete["run_metadata.json"])
        after = {path.name: (path.stat().st_size, path.stat().st_mtime_ns) for path in root.iterdir()}
        assert before == after
        assert result["envelope_checksums_verified"] is True
        assert len(result["artifact_payload_sha256"]) == 13
        assert result["artifact_payload_sha256"]["statistics.json"] == canonical_hash(complete["statistics.json"])
        path = root / "statistics.json"
        envelope = json.loads(path.read_text())
        envelope["payload"]["layers"]["2"]["sums"]["reap"][0] += 1
        path.write_text(json.dumps(envelope))
        with pytest.raises(BundleValidationError, match="statistics.json.*checksum"):
            validate_calibration_bundle(root, expected_metadata=complete["run_metadata.json"])


def test_public_validator_rejects_missing_nested_and_unknown_files(complete):
    with tempfile.TemporaryDirectory(prefix="lfm-validator-test-") as directory:
        root = Path(directory)
        with pytest.raises(BundleValidationError, match="missing required"):
            validate_calibration_bundle(root, expected_metadata=complete["run_metadata.json"])
        (root / "nested").mkdir()
        with pytest.raises(BundleValidationError, match="nested directories"):
            validate_calibration_bundle(root, expected_metadata=complete["run_metadata.json"])
        (root / "nested").rmdir()
        for name, payload in complete.items():
            save_checkpoint(root / name, payload)
        (root / "statistics.json.tmp-interrupted").write_text("partial")
        with pytest.raises(BundleValidationError, match="unfinished temporary"):
            validate_calibration_bundle(root, expected_metadata=complete["run_metadata.json"])


def test_public_malformed_payload_errors_are_actionable(complete):
    with tempfile.TemporaryDirectory(prefix="lfm-validator-test-") as directory:
        root = Path(directory)
        for name, payload in complete.items():
            value = {"model": [], "generation_defaults": {}} if name == "model_config.json" else payload
            save_checkpoint(root / name, value)
        with pytest.raises(BundleValidationError, match="malformed required structure"):
            validate_calibration_bundle(root, expected_metadata=complete["run_metadata.json"])
