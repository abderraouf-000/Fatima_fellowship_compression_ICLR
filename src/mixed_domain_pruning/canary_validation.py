"""Pure, offline validation of downloaded LFM engineering-canary envelopes.

No model imports, file I/O, network, or GPU access. Checksums verify integrity,
not origin: callers must supply the independently recorded entrypoint hash and
model revision. A validated canary is never benchmark evidence or permission
to launch another job.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import math
import re

from .calibration import canonical_hash, token_hash

DOMAINS = ("mathematics", "coding", "knowledge", "instruction_following")
STRATEGIES = ("reap", "replaceability_only", "energy")
COMPLETE_STATUSES = {"engineering_pass", "generation_review_required"}
PARTIAL_STATUSES = {"running", "failed", "stopped_deadline"}
REQUIRED = {
    "status.json", "recipe.json", "runtime.json", "runtime_gpu.json", "calibration_tokens.json",
    "calibration_manifest.json", "template_probe.json", "model_config.json", "provenance.json",
    "parity.json", "raw_accumulators.json", "statistics.json", "mask_checks.json", "summary.json",
    *(f"generation_{domain}.json" for domain in DOMAINS),
}


def _require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _number(value, label: str, *, positive: bool = False) -> float:
    _require(type(value) in (int, float) and math.isfinite(value), f"{label}: expected finite number")
    _require(value > 0 if positive else value >= 0, f"{label}: invalid nonpositive/negative value")
    return float(value)


def _integer(value, label: str, *, minimum: int = 0) -> int:
    _require(type(value) is int and value >= minimum, f"{label}: expected integer >= {minimum}")
    return value


def _close(actual, expected: float, label: str) -> None:
    actual = _number(actual, label)
    _require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12), f"{label}: inconsistent value")


def _extract(raw_text: str, truncated: bool) -> dict:
    count = raw_text.count("</think>")
    if count != 1:
        return {"status": "missing_reasoning_end" if count == 0 else "ambiguous_reasoning_end",
                "final_text": None, "reasoning_complete": False, "truncated": truncated}
    final = raw_text.split("</think>", 1)[1]
    for marker in ("<|im_end|>", "<|endoftext|>"):
        if final.rstrip().endswith(marker):
            final = final.rstrip()[:-len(marker)]
    final = final.strip()
    return {"status": "truncated_final" if truncated else ("complete" if final else "empty_final"),
            "final_text": final, "reasoning_complete": True, "truncated": truncated}


def _validate_collector(state: dict, config: dict, provenance: dict, batch_ids: list[str], *, finalized: bool) -> None:
    _require(state.get("schema_version") == 1, "collector: unsupported schema")
    _require(state.get("provenance") == provenance, "collector: provenance mismatch")
    config_hash = canonical_hash(config)
    _require(state.get("config_sha256") == config_hash, "collector: model config hash mismatch")
    runtime = state.get("runtime")
    _require(runtime == {"transformers": "5.12.1", "parameter_dtypes": ["torch.bfloat16"],
                         "experts_implementation": "eager", "attention_implementation": "sdpa"},
             "collector: unexpected runtime/dtype/backend")
    expected_signature = canonical_hash({"config": config_hash, "runtime": runtime,
                                         "provenance": provenance, "schema": 1})
    _require(state.get("signature") == expected_signature, "collector: signature mismatch")
    done = state.get("completed_batches")
    _require(isinstance(done, list) and len(done) <= 3 and done == batch_ids[:len(done)],
             "collector: completed batches are not the expected immutable prefix")
    if finalized:
        _require(len(done) == 3, "statistics: all three blocks must be complete")
        payload = dict(state)
        digest = payload.pop("statistics_sha256", None)
        _require(digest == canonical_hash(payload), "statistics: finalized checksum mismatch")
    layers = state.get("layers", {})
    expected_layers = {str(index) for index in range(config["num_dense_layers"], config["num_hidden_layers"])}
    _require(set(layers) == expected_layers, "collector: missing or extra sparse layers")
    expert_count, top_k, tokens = config["num_experts"], config["num_experts_per_tok"], len(done) * 1028
    for name, layer in layers.items():
        _require(layer.get("tokens") == tokens and type(layer.get("tokens")) is int,
                 f"layer {name}: wrong token count")
        _require(layer.get("calls") == len(done) and type(layer.get("calls")) is int,
                 f"layer {name}: wrong call count")
        counts = layer.get("counts", [])
        _require(len(counts) == expert_count and all(type(n) is int and 0 <= n <= tokens for n in counts),
                 f"layer {name}: invalid selection counts")
        _require(sum(counts) == tokens * top_k, f"layer {name}: selection counts do not sum to tokens * top-k")
        sums = layer.get("sums", {})
        _require(set(sums) == set(STRATEGIES), f"layer {name}: missing score sums")
        for strategy in STRATEGIES:
            values = sums[strategy]
            _require(len(values) == expert_count, f"layer {name}: wrong score vector length")
            for i, value in enumerate(values):
                _number(value, f"layer {name} {strategy} expert {i}")
                _require(counts[i] != 0 or value == 0, "Unobserved expert must have zero sum")
            if finalized:
                means = layer.get("means", {}).get(strategy, [])
                _require(len(means) == expert_count, "statistics: missing mean scores")
                for value, count, mean in zip(values, counts, means):
                    _close(mean, value / count if count else 0, "statistics mean")
        if finalized:
            _require(layer.get("unobserved_experts") == [i for i, count in enumerate(counts) if count == 0],
                     "statistics: wrong unobserved-expert list")
            frequencies = layer.get("frequency", [])
            _require(len(frequencies) == expert_count, "statistics: missing frequencies")
            for value, count in zip(frequencies, counts):
                _close(value, count / tokens, "statistics frequency")


def _verify_canary_bundle(bundle: Mapping[str, dict], expected_entrypoint_sha256: str,
                          expected_model_revision: str) -> dict:
    """Validate decoded JSON envelopes and return an engineering-only summary.

    A failed/deadline/running status may omit artifacts not yet produced, but
    every provided artifact and its required provenance dependencies are checked.
    Missing files can never turn a purported completed run into a partial pass.
    """
    _require(isinstance(bundle, Mapping), "Bundle must map filenames to decoded envelopes")
    _require(isinstance(expected_entrypoint_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", expected_entrypoint_sha256),
             "An independently recorded entrypoint SHA-256 is required")
    _require(isinstance(expected_model_revision, str) and re.fullmatch(r"[0-9a-f]{40}", expected_model_revision),
             "An immutable expected model revision is required")
    payloads = {}
    for name, envelope in bundle.items():
        _require(name in REQUIRED, f"Unexpected canary artifact: {name}")
        _require(isinstance(envelope, dict) and set(envelope) == {"schema_version", "payload", "payload_sha256"},
                 f"{name}: malformed checkpoint envelope")
        _require(type(envelope["schema_version"]) is int and envelope["schema_version"] == 1 and isinstance(envelope["payload"], dict),
                 f"{name}: unsupported envelope schema/payload")
        try:
            digest = canonical_hash(envelope["payload"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name}: non-JSON or non-finite payload") from error
        _require(envelope["payload_sha256"] == digest, f"{name}: checksum mismatch")
        payloads[name] = envelope["payload"]

    def need(*names):
        missing = [name for name in names if name not in payloads]
        _require(not missing, "Missing required artifacts: " + ", ".join(missing))

    need("status.json")
    status = payloads["status.json"]
    terminal = status.get("status")
    _require(terminal in COMPLETE_STATUSES | PARTIAL_STATUSES, "Unknown/missing canary status")
    complete = terminal in COMPLETE_STATUSES
    _require(status.get("schema_version") == 1 and status.get("kind") == "lfm_engineering_canary",
             "Wrong canary status schema/kind")
    _require(status.get("entrypoint_sha256") == expected_entrypoint_sha256, "Entrypoint provenance mismatch")
    _require(status.get("scientific_results") is False, "Canary must not claim scientific results")
    _require(status.get("volume_version") == 2 and status.get("persistence_method") == "explicit_v2_sync_mountpoint",
             "Wrong/missing persistent-volume protocol")
    _require(isinstance(status.get("volume_name"), str) and bool(status["volume_name"]), "Missing results volume identity")
    for key in ("source_config_sha256", "canary_recipe_sha256"):
        _require(isinstance(status.get(key), str) and re.fullmatch(r"[0-9a-f]{64}", status[key]),
                 f"status: missing {key}")
    started = _number(status.get("started_epoch"), "started_epoch", positive=True)
    deadline = _number(status.get("deadline_epoch"), "deadline_epoch", positive=True)
    _require(0 < deadline - started <= 1800, "status: invalid bounded deadline")
    _require(_number(status.get("updated_epoch"), "updated_epoch", positive=True) >= started,
             "status: update precedes start")
    _require(status.get("persistence_reserve_seconds") == 60, "status: wrong persistence reserve")
    nblocks = _integer(status.get("completed_blocks"), "completed_blocks")
    ngens = _integer(status.get("completed_generations"), "completed_generations")
    _require(status.get("total_blocks") == 3 and nblocks <= 3 and ngens <= 4, "status: invalid completion counts")
    phases = {"persistence_probe", "tokenizer_and_calibration", "model_loading", "native_forward_parity",
              "calibration", "mask_validation", "generation_smoke", "complete"}
    _require(status.get("phase") in phases, "status: unknown/missing phase")
    if complete:
        need(*sorted(REQUIRED))
        _require(status["phase"] == "complete" and nblocks == 3 and ngens == 4,
                 "Completed status has incomplete phase/block/generation counts")
        _require(not status.get("error") and not status.get("error_type"), "Completed status retains an error")
    elif terminal in {"failed", "stopped_deadline"}:
        _require(isinstance(status.get("error_type"), str) and bool(status["error_type"]),
                 "Failed/deadline status must record error_type")
    if nblocks:
        need("raw_accumulators.json")

    model_revision_verified = False
    if "recipe.json" in payloads:
        recipe_file = payloads["recipe.json"]
        source, recipe = recipe_file.get("source", {}), recipe_file.get("canary", {})
        _require(canonical_hash(source) == status["source_config_sha256"] and
                 canonical_hash(recipe) == status["canary_recipe_sha256"], "Recipe hashes disagree with status")
        for candidate in (source, recipe):
            _require(candidate.get("model_id") == "LiquidAI/LFM2.5-24B-A2B" and
                     candidate.get("model_revision") == expected_model_revision and candidate.get("dtype") == "bfloat16",
                     "Recipe model/revision/dtype provenance mismatch")
        calibration = recipe.get("calibration", {})
        source_calibration = source.get("calibration", {})
        _require(source_calibration.get("sequences") == 512 and source_calibration.get("sequence_length") == 1028 and
                 source_calibration.get("total_tokens") == 526336, "Wrong full-source calibration dimensions")
        expected_canary = copy.deepcopy(source)
        expected_canary["calibration"].update(sequences=3, sequence_length=1028, total_tokens=3084)
        expected_canary["status"] = "engineering_canary_not_scientific_results"
        _require(recipe == expected_canary, "Canary is not the exact documented three-block source-recipe derivative")
        _require(calibration.get("sequences") == 3 and calibration.get("sequence_length") == 1028 and
                 calibration.get("total_tokens") == 3084, "Wrong canary calibration dimensions")
        _require(calibration.get("seed") == 1234 and all(calibration.get(key) is True for key in
                 ("include_answers", "add_generation_prompt", "append_eos")), "Wrong calibration seed/formatting protocol")
        _require(calibration.get("source_order") == ["alpaca", "GSM8K", "CodeAlpaca"], "Wrong calibration source order")
        _require([item.get("name") for item in calibration.get("sources", [])] == calibration["source_order"] and
                 [item.get("percent") for item in calibration["sources"]] == [30, 35, 35], "Wrong calibration mixture")
        _require(recipe.get("status") == "engineering_canary_not_scientific_results", "Recipe is not labeled a canary")
        for item in calibration["sources"]:
            _require(item.get("split") == "train" and isinstance(item.get("revision"), str) and
                     re.fullmatch(r"[0-9a-f]{40}", item["revision"]), "Calibration dataset is not pinned to an immutable training split")
        model_revision_verified = True

    blocks = payloads.get("calibration_tokens.json", {}).get("blocks")
    if "calibration_tokens.json" in payloads:
        need("recipe.json")
        _require(isinstance(blocks, list) and len(blocks) == 3 and all(isinstance(x, list) and len(x) == 1028 for x in blocks),
                 "Wrong packed calibration token dimensions")
        block_hashes = [token_hash(block) for block in blocks]
        batch_ids = [f"{i}:{digest}" for i, digest in enumerate(block_hashes)]
    if "calibration_manifest.json" in payloads:
        need("recipe.json", "calibration_tokens.json")
        manifest = payloads["calibration_manifest.json"]
        identity = {key: recipe[key] for key in ("model_id", "model_revision", "calibration")}
        _require(manifest.get("recipe") == identity and manifest.get("recipe_sha256") == canonical_hash(identity),
                 "Calibration manifest recipe mismatch")
        _require(manifest.get("total_tokens") == 3084 and manifest.get("blocks_sha256") == canonical_hash(block_hashes),
                 "Calibration manifest token/hash mismatch")
        sources = manifest.get("source_manifests", [])
        _require(len(sources) == 3, "Calibration manifest must cover all three sources")
        for item, expected_source, digest in zip(sources, calibration["sources"], block_hashes):
            _require(item.get("source") == expected_source and item.get("blocks") == 1 and item.get("tokens") == 1028,
                     "Calibration source identity/dimensions mismatch")
            _require(item.get("block_sha256") == [digest] and item.get("token_sha256") == digest,
                     "Calibration source token checksum mismatch")
            rows = item.get("rows", [])
            _require(bool(rows), "Calibration source is missing original row provenance")
            seen, offset = set(), 0
            for row in rows:
                row_id = _integer(row.get("source_row_index"), "source row index")
                _require(row_id not in seen, "Duplicate calibration row index")
                seen.add(row_id)
                used = _integer(row.get("used_token_count"), "used token count", minimum=1)
                _require(row.get("packed_start") == offset and row.get("packed_end") == offset + used,
                         "Calibration row spans are not contiguous")
                _require(_integer(row.get("full_token_count"), "full row token count", minimum=1) >= used,
                         "Used more tokens than the original row contains")
                for key in ("source_row_sha256", "formatted_text_sha256", "full_token_sha256"):
                    _require(isinstance(row.get(key), str) and re.fullmatch(r"[0-9a-f]{64}", row[key]),
                             "Missing calibration row/text/token hash")
                offset += used
            _require(offset == 1028, "Calibration row spans do not cover the source block")
    if "template_probe.json" in payloads:
        need("calibration_manifest.json")
        template = payloads["template_probe.json"]
        _require(isinstance(template.get("rendered_prompt"), str) and template["rendered_prompt"].rstrip().endswith("<think>"),
                 "Native reasoning template probe failed")
        _require(canonical_hash(template.get("chat_template")) == manifest.get("tokenizer_chat_template_sha256"),
                 "Tokenizer chat-template provenance mismatch")
    if "runtime.json" in payloads:
        runtime = payloads["runtime.json"]
        _require(isinstance(runtime.get("python"), str) and isinstance(runtime.get("platform"), str) and
                 isinstance(runtime.get("packages"), list) and bool(runtime["packages"]), "Missing runtime package provenance")
    if "runtime_gpu.json" in payloads:
        gpu = payloads["runtime_gpu.json"]
        _require(gpu.get("transformers") == "5.12.1" and gpu.get("dtype") == "bfloat16" and
                 gpu.get("attention_implementation") == "sdpa" and gpu.get("experts_implementation") == "eager" and
                 gpu.get("tf32") is False and gpu.get("seed") == 1234, "Unexpected GPU runtime protocol")
        _require(bool(gpu.get("torch")) and bool(gpu.get("cuda_runtime")) and bool(gpu.get("gpu_name")),
                 "Missing GPU runtime identity")
        _integer(gpu.get("gpu_total_bytes"), "GPU memory", minimum=1)
    if "model_config.json" in payloads:
        config = payloads["model_config.json"].get("model", {})
        _require(config.get("model_type") == "lfm2_moe", "Wrong model architecture")
        for key in ("num_hidden_layers", "num_experts", "num_experts_per_tok", "vocab_size"):
            _integer(config.get(key), key, minimum=1)
        _integer(config.get("num_dense_layers"), "num_dense_layers")
        _require(config["num_dense_layers"] < config["num_hidden_layers"] and
                 config["num_experts_per_tok"] <= config["num_experts"], "Invalid sparse architecture dimensions")
        if config.get("_commit_hash") is not None:
            _require(config["_commit_hash"] == expected_model_revision, "Model config revision mismatch")
    if "provenance.json" in payloads:
        need("calibration_manifest.json", "recipe.json")
        provenance = payloads["provenance.json"]
        expected = {"model_revision": expected_model_revision, "model_id": recipe["model_id"],
                    "token_manifest_sha256": canonical_hash(manifest),
                    "source_config_sha256": canonical_hash(source), "canary_recipe_sha256": canonical_hash(recipe),
                    "purpose": "engineering_canary"}
        _require(provenance == expected, "Collector provenance differs from the intended model/data/recipe")
    if "parity.json" in payloads:
        parity = payloads["parity.json"]
        _require(parity.get("native_instrumented_exact_match") is True and parity.get("max_absolute_difference") == 0,
                 "Native/instrumented parity did not pass")
    for filename, finalized in (("raw_accumulators.json", False), ("statistics.json", True)):
        if filename in payloads:
            need("model_config.json", "provenance.json", "calibration_tokens.json", "runtime_gpu.json", "parity.json")
            _validate_collector(payloads[filename], config, provenance, batch_ids, finalized=finalized)
    if "raw_accumulators.json" in payloads:
        raw = payloads["raw_accumulators.json"]
        _require(len(raw["completed_batches"]) >= nblocks, "Status overstates committed calibration progress")
    if "statistics.json" in payloads:
        need("raw_accumulators.json")
        statistics = payloads["statistics.json"]
        stripped = {key: value for key, value in statistics.items() if key != "statistics_sha256"}
        stripped["layers"] = {name: {key: value for key, value in layer.items()
                                    if key not in {"means", "frequency", "unobserved_experts"}}
                              for name, layer in statistics["layers"].items()}
        _require(stripped == raw, "Finalized statistics do not match committed raw accumulators")

    checks = payloads.get("mask_checks.json", {}).get("checks", [])
    if "mask_checks.json" in payloads:
        need("statistics.json")
        seen = set()
        _require(isinstance(checks, list), "Mask checks must be a list")
        for check in checks:
            pair = (check.get("strategy"), check.get("ratio"))
            _require(pair in {(s, r) for s in STRATEGIES for r in (0.25, 0.5)} and pair not in seen,
                     "Duplicate or unexpected strategy/ratio mask check")
            seen.add(pair)
            _require(check.get("reduction") == "mean" and all(check.get(key) is True for key in
                     ("all_layers_observed", "removed_experts_never_selected", "native_output_restored_exactly")),
                     "Mask validation assertions did not all pass")
            masks = check.get("masks_removed_ids", {})
            _require(set(masks) == set(statistics["layers"]), "Masks do not cover exactly the sparse layers")
            count = int(config["num_experts"] * pair[1])
            _require(config["num_experts"] - count >= config["num_experts_per_tok"], "Mask leaves fewer experts than top-k")
            for index, layer in statistics["layers"].items():
                scores = layer["means"][pair[0]]
                expected = sorted(range(len(scores)), key=lambda expert: (scores[expert], expert))[:count]
                _require(masks[index] == expected and all(type(x) is int for x in masks[index]),
                         "Pruning mask differs from the finalized score ranking/cardinality")
        if complete:
            _require(len(seen) == 6, "Completed canary needs six unique mask checks")

    generations = []
    for domain in DOMAINS:
        filename = f"generation_{domain}.json"
        if filename not in payloads:
            continue
        need("model_config.json")
        item = payloads[filename]
        _require(item.get("domain") == domain and item.get("unpruned") is True and
                 item.get("correctness_evaluated") is False and item.get("generated_code_executed") is False,
                 "Generation identity/scope mismatch")
        _require(isinstance(item.get("prompt"), str) and bool(item["prompt"]) and
                 isinstance(item.get("rendered_prompt"), str) and item["rendered_prompt"].rstrip().endswith("<think>"),
                 "Missing generation prompt/native reasoning prefix")
        for field in ("input_token_ids", "generated_token_ids"):
            ids = item.get(field)
            _require(isinstance(ids, list) and all(type(x) is int and 0 <= x < config["vocab_size"] for x in ids),
                     "Invalid raw input/generated token IDs")
        _require(bool(item["input_token_ids"]) and len(item["generated_token_ids"]) <= 512, "Invalid generation token lengths")
        options = item.get("generation_overrides", {})
        _require(options == {"max_new_tokens": 512, "do_sample": False, "repetition_penalty": 1.0, "use_cache": True},
                 "Unexpected generation options")
        defaults = payloads["model_config.json"].get("generation_defaults", {})
        eos = defaults.get("eos_token_id")
        eos = eos if isinstance(eos, list) else [eos]
        _require(bool(eos) and all(type(x) is int for x in eos), "Missing generation EOS provenance")
        ended_eos = bool(item["generated_token_ids"] and item["generated_token_ids"][-1] in eos)
        reason = item.get("finish_reason")
        _require(reason in {"eos", "max_new_tokens", "deadline"} and (reason == "eos") == ended_eos,
                 "Finish reason disagrees with emitted EOS tokens")
        if reason == "max_new_tokens":
            _require(len(item["generated_token_ids"]) == 512, "Token-limit stop lacks a full token budget")
        _require(isinstance(item.get("raw_text"), str), "Missing raw generated text")
        extraction = _extract(item["raw_text"], not ended_eos)
        _require(item.get("extraction") == extraction, "Recorded final-answer extraction disagrees with raw text/stop reason")
        elapsed = _number(item.get("elapsed_seconds"), "Generation time", positive=True)
        _close(item.get("new_tokens_per_second"), len(item["generated_token_ids"]) / elapsed, "Generation throughput")
        generations.append({"domain": domain, "extraction_status": extraction["status"], "finish_reason": reason,
                            "generated_tokens": len(item["generated_token_ids"]), "elapsed_seconds": elapsed})
    _require(len(generations) >= ngens, "Status overstates saved generations")

    timing = None
    if "summary.json" in payloads:
        need(*sorted(REQUIRED - {"status.json", "summary.json"}))
        summary = payloads["summary.json"]
        all_extracted = len(generations) == 4 and all(x["extraction_status"] == "complete" for x in generations)
        _require(summary.get("kind") == "engineering_canary_not_scientific_results" and
                 summary.get("engineering_checks_passed") is True and summary.get("generation_correctness_evaluated") is False and
                 summary.get("full_experiment_authorized") is False, "Summary makes invalid engineering/scientific claims")
        _require(summary.get("generation_protocol_smoke_passed") is all_extracted, "Summary extraction result is inconsistent")
        _require(summary.get("calibration_blocks") == 3 and summary.get("calibration_tokens") == 3084,
                 "Summary calibration dimensions mismatch")
        _require(len(checks) == 6, "Summary requires six complete mask checks")
        times = summary.get("calibration_block_seconds", [])
        _require(isinstance(times, list) and len(times) == 3, "Missing per-block calibration timings")
        times = [_number(t, "Calibration block time", positive=True) for t in times]
        _close(summary.get("calibration_tokens_per_second"), 3084 / sum(times), "Calibration throughput")
        load_time = _number(summary.get("model_load_seconds"), "Model loading time", positive=True)
        elapsed = _number(summary.get("elapsed_seconds"), "Canary elapsed time", positive=True)
        _require(elapsed >= load_time + sum(times) + sum(item["elapsed_seconds"] for item in generations),
                 "Elapsed time is smaller than its measured stages")
        allocated = _integer(summary.get("peak_cuda_allocated_bytes"), "Peak CUDA allocation", minimum=1)
        reserved = _integer(summary.get("peak_cuda_reserved_bytes"), "Peak CUDA reservation", minimum=1)
        _require(allocated <= reserved <= gpu["gpu_total_bytes"], "CUDA memory figures are inconsistent")
        unseen = {key: len(layer["unobserved_experts"]) for key, layer in statistics["layers"].items()}
        _require(summary.get("unobserved_experts_per_layer") == unseen, "Summary unobserved counts mismatch")
        if complete:
            expected_status = "engineering_pass" if all_extracted else "generation_review_required"
            _require(terminal == expected_status, "Final status disagrees with generation extraction")
        timing = {"model_load_seconds": load_time, "calibration_block_seconds": times,
                  "calibration_tokens_per_second": summary["calibration_tokens_per_second"],
                  "elapsed_seconds": elapsed, "peak_cuda_allocated_bytes": allocated,
                  "peak_cuda_reserved_bytes": reserved}
    return {"status": terminal, "complete": complete, "partial": not complete,
            "engineering_checks_passed": complete, "generation_protocol_smoke_passed": terminal == "engineering_pass",
            "scientific_results": False, "full_experiment_authorized": False,
            "model_revision_verified": model_revision_verified, "artifact_count": len(payloads),
            "completed_blocks": nblocks, "completed_generations": ngens, "mask_checks_verified": len(checks),
            "generations": generations, "timing": timing,
            "limitation": "Offline integrity/consistency validation; no benchmark accuracy or text-token retokenization."}


def verify_canary_bundle(bundle: Mapping[str, dict], expected_entrypoint_sha256: str,
                         expected_model_revision: str) -> dict:
    """Validate an offline canary bundle; malformed data always raises ValueError.

    No inputs are mutated. Complete engineering/extraction results are kept
    separate from partial failed/deadline/running results and scientific claims.
    """
    try:
        return _verify_canary_bundle(bundle, expected_entrypoint_sha256, expected_model_revision)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as error:
        raise ValueError(f"Malformed canary artifact schema: {error}") from error
