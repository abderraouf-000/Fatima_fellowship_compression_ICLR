"""Offline integrity/consistency audit for a completed LFM calibration bundle.

No Torch/Transformers, model downloads, GPU calls, writes or network access.
The caller MUST supply the launch-time expected run_metadata payload.  We never
infer expected code/recipe identity from today's potentially changed checkout.
Integrity is not authenticity: this cannot independently reconstruct saliency
from absent expert activations, or authenticate the original dataset rows.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Mapping

from .artifacts import read_checkpoint
from .calibration import canonical_hash, token_hash

KIND = "lfm_full_mixed_calibration"
BLOCKS, LENGTH, TOKENS, EXPERTS, TOP_K = 512, 1028, 526336, 64, 4
LAYERS = {str(index) for index in range(2, 40)}
SCORES = {"reap", "energy", "replaceability_only"}
REQUIRED_FILES = {
    "run_metadata.json", "status.json", "recipe.json", "runtime.json", "runtime_gpu.json",
    "calibration_tokens.json", "calibration_manifest.json", "template_probe.json",
    "model_config.json", "provenance.json", "raw_accumulators.json", "statistics.json", "summary.json",
}
MAX_FILE_BYTES, MAX_DIRECTORY_BYTES = 8 * 1024**2, 64 * 1024**2


class BundleValidationError(ValueError):
    """A named artifact/field needs correction or recovery before mask creation."""


def _require(condition, field, explanation):
    if not condition:
        raise BundleValidationError(f"{field}: {explanation}")


def _number(value, field, *, minimum=0):
    _require(type(value) in (int, float) and math.isfinite(value) and value >= minimum,
             field, f"expected a finite number >= {minimum}")
    return value


def _hash(value, field, length=64):
    _require(isinstance(value, str) and re.fullmatch(rf"[a-f0-9]{{{length}}}", value) is not None,
             field, f"expected a lowercase {length}-digit hexadecimal digest")
    return value


def _tokens_and_manifest(recipe, token_artifact, manifest, template, vocab_size):
    calibration = recipe["calibration"]
    _require(set(token_artifact) == {"blocks"}, "calibration_tokens.json", "unexpected token artifact fields")
    blocks = token_artifact["blocks"]
    _require(isinstance(blocks, list) and len(blocks) == BLOCKS, "calibration_tokens.json", "need exactly 512 blocks")
    for index, block in enumerate(blocks):
        _require(isinstance(block, list) and len(block) == LENGTH, f"token block {index}", "need exactly 1028 tokens")
        _require(all(type(token) is int and 0 <= token < vocab_size for token in block),
                 f"token block {index}", "token ID outside the pinned model vocabulary")
    hashes = [token_hash(block) for block in blocks]
    identity = {"model_id": recipe["model_id"], "model_revision": recipe["model_revision"], "calibration": calibration}
    _require(manifest.get("schema_version") == 1 and manifest.get("recipe") == identity
             and manifest.get("recipe_sha256") == canonical_hash(identity),
             "calibration_manifest.json", "recipe identity mismatch")
    _require(manifest.get("total_tokens") == TOKENS and manifest.get("blocks_sha256") == canonical_hash(hashes),
             "calibration_manifest.json", "aggregate token/hash mismatch")
    _require(manifest.get("token_hash_encoding") == "unsigned 32-bit little-endian token IDs; SHA-256",
             "calibration_manifest.json", "unsupported token hash encoding")
    _require(manifest.get("tokenizer_chat_template_sha256") == canonical_hash(template.get("chat_template"))
             and bool(template.get("chat_template")), "template_probe.json", "chat template hash mismatch")
    _require(isinstance(template.get("rendered_prompt"), str) and template["rendered_prompt"].rstrip().endswith("<think>"),
             "template_probe.json", "missing native reasoning prefix")
    _require(isinstance(manifest.get("tokenizer_eos_token"), str) and bool(manifest["tokenizer_eos_token"]),
             "calibration_manifest.json", "missing tokenizer EOS token")
    sources = manifest.get("source_manifests", [])
    _require(isinstance(sources, list) and len(sources) == 3, "calibration_manifest.json", "need three source manifests")
    offset, row_counts, truncated_rows = 0, {}, 0
    for expected, count, source in zip(calibration["sources"], (154, 179, 179), sources):
        label = f"source {expected['name']}"
        flattened = [token for block in blocks[offset:offset + count] for token in block]
        _require(source.get("source") == expected and source.get("blocks") == count
                 and source.get("tokens") == count * LENGTH and source.get("token_sha256") == token_hash(flattened)
                 and source.get("block_sha256") == hashes[offset:offset + count], label, "source allocation/token hashes mismatch")
        rows, seen, cursor = source.get("rows"), set(), 0
        _require(isinstance(rows, list) and bool(rows), label, "missing source-row provenance")
        for index, row in enumerate(rows):
            field = f"{label}, row {index}"
            row_id, used, full = row.get("source_row_index"), row.get("used_token_count"), row.get("full_token_count")
            _require(type(row_id) is int and row_id >= 0 and row_id not in seen, field, "invalid/duplicate original row index")
            seen.add(row_id)
            _require(type(used) is int and type(full) is int and 0 < used <= full
                     and row.get("packed_start") == cursor and row.get("packed_end") == cursor + used,
                     field, "invalid or discontinuous packed-token range")
            for key in ("source_row_sha256", "formatted_text_sha256", "full_token_sha256"):
                _hash(row.get(key), f"{field}.{key}")
            if used == full:
                _require(row["full_token_sha256"] == token_hash(flattened[cursor:cursor + used]), field, "complete row token hash mismatch")
            else:
                _require(index == len(rows) - 1, field, "only the final source row may be truncated")
                truncated_rows += 1
            cursor += used
        _require(cursor == len(flattened), label, "rows do not cover all packed source tokens")
        row_counts[expected["name"]] = len(rows)
        offset += count
    return [f"{index}:{digest}" for index, digest in enumerate(hashes)], row_counts, truncated_rows


def _validate_payloads(payloads: Mapping[str, dict], expected_metadata: Mapping[str, Any]) -> dict:
    """Internal pure consistency checks; file wrapper additionally checks envelopes."""
    _require(set(payloads) == REQUIRED_FILES, "bundle", "missing or unexpected artifact payloads")
    _require(isinstance(expected_metadata, Mapping) and expected_metadata.get("schema_version") == 1
             and expected_metadata.get("kind") == KIND, "expected_metadata", "supply the full-calibration launch-time metadata payload")
    expected = dict(expected_metadata)
    protocol = expected.get("protocol")
    _require(isinstance(protocol, dict), "expected_metadata.protocol", "missing expected protocol")
    _require(expected.get("protocol_sha256") == canonical_hash(protocol), "expected_metadata", "protocol digest is inconsistent")
    _require(payloads["run_metadata.json"] == expected, "run_metadata.json", "bundle differs from externally supplied launch-time protocol")
    _require(protocol.get("total_blocks") == BLOCKS and protocol.get("block_length") == LENGTH
             and protocol.get("evaluation") is False and protocol.get("checkpoint_every_blocks") == 1,
             "run_metadata.json", "not the reviewed single full-calibration stage")
    _require(isinstance(protocol.get("source_files"), dict) and bool(protocol["source_files"]),
             "run_metadata.json.source_files", "missing launch-time code hashes")
    for name, digest in protocol["source_files"].items():
        _hash(digest, f"run_metadata.json.source_files[{name}]")

    recipe = payloads["recipe.json"]
    _require(recipe == protocol.get("recipe"), "recipe.json", "recipe differs from launch-time expectation")
    _require(recipe.get("model_id") == "LiquidAI/LFM2.5-24B-A2B" and recipe.get("dtype") == "bfloat16",
             "recipe.json", "unsupported model or precision")
    _hash(recipe.get("model_revision"), "recipe.json.model_revision", 40)
    calibration = recipe.get("calibration", {})
    _require(calibration.get("sequences") == BLOCKS and calibration.get("sequence_length") == LENGTH
             and calibration.get("total_tokens") == TOKENS and calibration.get("seed") == 1234
             and all(calibration.get(key) is True for key in ("include_answers", "add_generation_prompt", "append_eos")),
             "recipe.json.calibration", "unexpected calibration dimensions/format/seed")
    names = ["alpaca", "GSM8K", "CodeAlpaca"]
    source_settings = calibration.get("sources", [])
    _require(calibration.get("source_order") == names and len(source_settings) == 3
             and [item.get("name") for item in source_settings] == names
             and [item.get("percent") for item in source_settings] == [30, 35, 35],
             "recipe.json.calibration", "unexpected source order or mixture")
    for item in source_settings:
        _hash(item.get("revision"), f"dataset {item.get('name')} revision", 40)
        _require(item.get("split") == "train" and isinstance(item.get("dataset_id"), str) and bool(item["dataset_id"]),
                 "recipe.json.calibration", "dataset identity/train split missing")

    runtime, host_runtime = payloads["runtime_gpu.json"], payloads["runtime.json"]
    expected_runtime = protocol.get("expected_runtime", {})
    _require(isinstance(expected_runtime, dict) and bool(expected_runtime)
             and all(runtime.get(key) == value for key, value in expected_runtime.items()),
             "runtime_gpu.json", "runtime/backend/seed differs from launch-time expectation")
    _require(runtime.get("dtype") == "bfloat16" and runtime.get("experts_implementation") == "eager"
             and runtime.get("attention_implementation") == "sdpa" and runtime.get("tf32") is False,
             "runtime_gpu.json", "unexpected precision/expert/attention execution policy")
    _require(isinstance(runtime.get("gpu_name"), str) and bool(runtime["gpu_name"])
             and type(runtime.get("gpu_total_bytes")) is int and runtime["gpu_total_bytes"] > 0,
             "runtime_gpu.json", "missing GPU identity/capacity")
    _require(isinstance(host_runtime.get("python"), str) and bool(host_runtime["python"])
             and isinstance(host_runtime.get("platform"), str) and bool(host_runtime["platform"])
             and isinstance(host_runtime.get("packages"), list), "runtime.json", "missing environment inventory")
    packages = {}
    for item in host_runtime["packages"]:
        _require(isinstance(item, str) and item.count("==") == 1, "runtime.json.packages", "invalid package pin")
        name, version = item.split("==")
        name = re.sub(r"[-_.]+", "-", name).lower()
        _require(name and version and name not in packages, "runtime.json.packages", "duplicate or empty package pin")
        packages[name] = version
    for name in ("torch", "transformers", "datasets", "accelerate"):
        package_version, executed_version = packages.get(name), runtime.get(name)
        matches = package_version == executed_version
        # Torch wheel metadata may omit the CUDA local build suffix even when
        # torch.__version__ includes it. The executed version above must still
        # match the exact external launch-time pin (including +cu130), and two
        # explicitly different local tags are never treated as equivalent.
        if name == "torch" and isinstance(package_version, str) and isinstance(executed_version, str):
            matches |= ("+" not in package_version and "+" in executed_version
                        and package_version == executed_version.partition("+")[0])
        _require(matches, f"runtime.json.packages[{name}]", "inventory and executed runtime version disagree")

    model = payloads["model_config.json"].get("model", {})
    expected_model = {"model_type": "lfm2_moe", "num_hidden_layers": 40, "num_dense_layers": 2,
                      "num_experts": EXPERTS, "num_experts_per_tok": TOP_K, "hidden_size": 2048,
                      "vocab_size": 128000, "norm_topk_prob": True, "use_expert_bias": True,
                      "routed_scaling_factor": 1.0}
    _require(all(model.get(key) == value for key, value in expected_model.items()),
             "model_config.json", "model architecture does not match the 38-layer/64-expert LFM protocol")
    _require(model.get("dtype") == "bfloat16", "model_config.json.dtype", "not BF16")
    _require(model.get("layer_types") == ["full_attention" if index in range(2, 40, 4) else "conv" for index in range(40)],
             "model_config.json.layer_types", "unexpected hybrid convolution/attention layout")
    _require(isinstance(payloads["model_config.json"].get("generation_defaults"), dict),
             "model_config.json", "missing saved generation defaults")
    manifest = payloads["calibration_manifest.json"]
    batch_ids, row_counts, truncated_rows = _tokens_and_manifest(
        recipe, payloads["calibration_tokens.json"], manifest, payloads["template_probe.json"], model["vocab_size"])
    provenance = {"model_id": recipe["model_id"], "model_revision": recipe["model_revision"], "purpose": KIND,
                  "protocol_sha256": expected["protocol_sha256"], "token_manifest_sha256": canonical_hash(manifest),
                  "runtime_sha256": canonical_hash(runtime)}
    _require(payloads["provenance.json"] == provenance, "provenance.json", "model/runtime/token protocol linkage mismatch")

    raw, statistics = payloads["raw_accumulators.json"], payloads["statistics.json"]
    _require(raw.get("schema_version") == 1 and raw.get("kind") == KIND and raw.get("provenance") == provenance
             and raw.get("completed_blocks") == BLOCKS and raw.get("total_blocks") == BLOCKS
             and raw.get("batch_ids_sha256") == canonical_hash(batch_ids), "raw_accumulators.json", "not the complete exact 512-block run")
    collector = raw.get("collector", {})
    collector_runtime = {"transformers": runtime["transformers"], "parameter_dtypes": ["torch.bfloat16"],
                         "experts_implementation": "eager", "attention_implementation": "sdpa"}
    config_hash = canonical_hash(model)
    signature = canonical_hash({"config": config_hash, "runtime": collector_runtime, "provenance": provenance, "schema": 1})
    for label, artifact in (("raw collector", collector), ("statistics.json", statistics)):
        _require(artifact.get("schema_version") == 1 and artifact.get("config_sha256") == config_hash
                 and artifact.get("runtime") == collector_runtime and artifact.get("signature") == signature
                 and artifact.get("provenance") == provenance and artifact.get("completed_batches") == batch_ids,
                 label, "model/runtime/provenance or completed token sequence mismatch")
        _require(isinstance(artifact.get("layers"), dict) and set(artifact["layers"]) == LAYERS,
                 label, "must cover sparse layers 2..39 exactly, excluding both dense layers")
    stats_payload = dict(statistics)
    stats_digest = stats_payload.pop("statistics_sha256", None)
    _require(stats_digest == canonical_hash(stats_payload), "statistics.json", "finalized statistics digest mismatch")
    unobserved = {}
    for index in sorted(LAYERS, key=int):
        layer, final = collector["layers"][index], statistics["layers"][index]
        label = f"layer {index}"
        _require(type(layer.get("tokens")) is int and layer["tokens"] == TOKENS
                 and type(layer.get("calls")) is int and layer["calls"] == BLOCKS,
                 label, "incomplete token/block observations")
        _require(all(final.get(key) == layer.get(key) for key in ("tokens", "calls", "counts", "sums")),
                 label, "raw and finalized accumulator fields disagree")
        counts = layer.get("counts", [])
        _require(isinstance(counts, list) and len(counts) == EXPERTS
                 and all(type(count) is int and 0 <= count <= TOKENS for count in counts)
                 and sum(counts) == TOKENS * TOP_K, label, "expert counts must sum to tokens × top-4")
        sums, means = layer.get("sums", {}), final.get("means", {})
        _require(set(sums) == SCORES and set(means) == SCORES, label, "missing/unknown saliency fields")
        for score in sorted(SCORES):
            _require(isinstance(sums[score], list) and isinstance(means[score], list)
                     and len(sums[score]) == EXPERTS and len(means[score]) == EXPERTS, label, "wrong score vector length")
            for expert, (total, mean, count) in enumerate(zip(sums[score], means[score], counts)):
                field = f"{label}, expert {expert}, {score}"
                _number(total, field + ".sum")
                _number(mean, field + ".mean")
                _require(count > 0 or total == 0, field, "unobserved expert has nonzero accumulated score")
                _require(mean == (total / count if count else 0.0), field, "selected-token mean does not equal sum/count")
        frequency = final.get("frequency")
        _require(isinstance(frequency, list) and len(frequency) == EXPERTS, label, "missing frequency vector")
        for expert, count in enumerate(counts):
            _number(frequency[expert], f"{label}, expert {expert}, frequency")
            _require(frequency[expert] == count / TOKENS, label, "frequency must use all observed tokens as denominator")
            energy, replaceability, reap = sums["energy"][expert], sums["replaceability_only"][expert], sums["reap"][expert]
            _require(replaceability <= energy, label, "ER exceeds its direction-off energy bound")
            # FP32 square roots can accumulate small rounding differences.
            _require(reap * reap <= count * energy * (1 + 1e-6) + 1e-12, label, "REAP/energy sums violate the norm-energy bound")
        zeros = [expert for expert, count in enumerate(counts) if count == 0]
        _require(final.get("unobserved_experts") == zeros, label, "unobserved-expert annotation is incorrect")
        unobserved[index] = zeros

    times = raw.get("block_compute_seconds")
    _require(isinstance(times, list) and len(times) == BLOCKS, "raw_accumulators.json", "need one timing per completed block")
    for index, value in enumerate(times):
        _number(value, f"block_compute_seconds[{index}]")
    summary = payloads["summary.json"]
    _number(summary.get("total_model_compute_seconds"), "summary.json.total_model_compute_seconds")
    _require(summary.get("kind") == KIND and summary.get("calibration_blocks") == BLOCKS
             and summary.get("calibration_tokens") == TOKENS and summary.get("source_blocks") == [154, 179, 179]
             and summary.get("strategies_collected") == ["reap", "replaceability_only", "energy", "frequency"]
             and summary.get("evaluation_performed") is False and summary.get("statistics_sha256") == stats_digest
             and summary.get("block_compute_seconds") == times
             # Python 3.12+ uses improved floating-point sum; local 3.11 can
             # differ by a few ULPs. Keep every timing exact, allow only rounding
             # of their aggregate, and do not change any scientific statistics.
             and math.isclose(summary["total_model_compute_seconds"], math.fsum(times), rel_tol=1e-12, abs_tol=1e-9),
             "summary.json", "summary does not match verified raw/final artifacts")
    status = payloads["status.json"]
    _require(status.get("kind") == KIND and status.get("schema_version") == 1 and status.get("status") == "complete"
             and status.get("phase") == "complete" and status.get("completed_blocks") == BLOCKS
             and status.get("total_blocks") == BLOCKS and status.get("protocol_sha256") == expected["protocol_sha256"]
             and status.get("evaluation_performed") is False and status.get("volume_version") == 2
             and status.get("persistence_method") == "explicit_v2_sync_mountpoint",
             "status.json", "run is incomplete or completion/protocol/persistence fields disagree")
    warnings = ["Calibration only: benchmark accuracy and comparative pruning quality were not evaluated.",
                "Offline validation checks reductions and consistency, not saliency recomputation from unavailable expert activations.",
                "Dataset row/text hashes are provenance records; original row content is not authenticated without independently fetching the pinned datasets."]
    if any(unobserved.values()):
        warnings.append("Some experts were never selected; their zero conditional means are explicit and may affect pruning ranks.")
    return {"schema_version": 1, "valid": True, "mask_ready": True, "evaluation_ready": False,
            "protocol_sha256": expected["protocol_sha256"], "statistics_sha256": stats_digest,
            "model_id": recipe["model_id"], "model_revision": recipe["model_revision"],
            "calibration_blocks": BLOCKS, "calibration_tokens": TOKENS, "source_blocks": dict(zip(names, (154, 179, 179))),
            "source_rows": row_counts, "truncated_final_rows": truncated_rows,
            "sparse_layers": 38, "experts_per_layer": EXPERTS, "selected_experts_per_token": TOP_K,
            "selections_per_layer": TOKENS * TOP_K, "total_expert_selections": 38 * TOKENS * TOP_K,
            "unobserved_experts": unobserved, "strategies": ["reap", "replaceability_only", "energy", "frequency"],
            "completed_model_compute_seconds": sum(times), "warnings": warnings}


def validate_calibration_bundle(directory: str | Path, *, expected_metadata: Mapping[str, Any]) -> dict:
    """Validate a local downloaded completed bundle without modifying any file.

    Raises BundleValidationError naming the first failed artifact/field.  A
    successful result marks mask_ready, not benchmark/evaluation authorization.
    """
    root = Path(directory)
    _require(root.is_dir() and not root.is_symlink(), "bundle", "provide an existing real local directory")
    entries = list(root.iterdir())
    _require(all(path.is_file() and not path.is_symlink() for path in entries), "bundle", "nested directories/symlinks are not allowed")
    _require(sum(path.stat().st_size for path in entries) <= MAX_DIRECTORY_BYTES, "bundle", "directory exceeds 64 MiB")
    names = {path.name for path in entries}
    _require(REQUIRED_FILES <= names, "bundle", f"missing required artifacts: {sorted(REQUIRED_FILES - names)}")
    extra = names - REQUIRED_FILES
    _require(all(name.endswith(".json.lock") and name[:-5] in REQUIRED_FILES for name in extra),
             "bundle", f"unexpected files or unfinished temporary artifacts: {sorted(extra)}")
    payloads, digests = {}, {}
    for name in sorted(REQUIRED_FILES):
        path = root / name
        _require(path.stat().st_size <= MAX_FILE_BYTES, name, "artifact exceeds 8 MiB")
        try:
            payloads[name], digests[name] = read_checkpoint(path)
        except (ValueError, OSError, TypeError, KeyError, AttributeError) as error:
            raise BundleValidationError(f"{name}: invalid/checksum-failed checkpoint envelope ({error})") from error
    try:
        result = _validate_payloads(payloads, expected_metadata)
    except BundleValidationError:
        raise
    except (ValueError, KeyError, TypeError, IndexError, OverflowError, AttributeError) as error:
        raise BundleValidationError(f"bundle: malformed required structure ({error})") from error
    return {**result, "envelope_checksums_verified": True, "artifact_payload_sha256": digests}


__all__ = ["BundleValidationError", "validate_calibration_bundle"]
