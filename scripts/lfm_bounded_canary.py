#!/usr/bin/env python3
"""Small, bounded LFM engineering canary; never a benchmark or full sweep.

Run only inside an already budget-reserved, lifetime-bounded, single GPU
Sandbox. This entrypoint does not create Sandboxes, retry, reserve money, or
claim to enforce the workflow's dollar cap. Its caller must do those checks.
The output directory must be new and on the named mounted Modal Volume.
Imports remain stdlib-only until the initial durable status commit succeeds.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODEL_ID = "LiquidAI/LFM2.5-24B-A2B"
MODEL_REVISION = "1769516ac588c4c558089c94f27d96b0dc67b183"
TRANSFORMERS_VERSION = "5.12.1"
MAX_NEW_TOKENS = 512
PERSISTENCE_RESERVE_SECONDS = 60
MAX_LIFETIME_SECONDS = 1800
MAX_ARTIFACT_BYTES = 8 * 1024 * 1024
MAX_DIRECTORY_BYTES = 64 * 1024 * 1024
PROMPTS = (
    ("mathematics", "What is 17 + 25? End with the integer answer."),
    ("coding", "Write a Python function add(a, b) that returns their sum. Return the code only."),
    ("knowledge", "What is the capital city of France? Answer with the city name."),
    ("instruction_following", "Write exactly these three words, separated by commas: red, green, blue."),
)


class DeadlineReached(RuntimeError):
    """Work must stop while time remains to persist its last complete state."""


class Deadline:
    def __init__(self, epoch: float, *, reserve: float = PERSISTENCE_RESERVE_SECONDS,
                 clock: Callable[[], float] = time.time):
        if not math.isfinite(epoch) or not math.isfinite(reserve) or reserve < 0:
            raise ValueError("Deadline and reserve must be finite, with nonnegative reserve")
        self.epoch, self.reserve, self.clock = float(epoch), float(reserve), clock
        if self.epoch - self.clock() > MAX_LIFETIME_SECONDS:
            raise ValueError("Canary deadline cannot exceed the reviewed 30-minute lifetime")

    def remaining(self) -> float:
        return self.epoch - self.clock() - self.reserve

    def require(self, minimum_seconds: float = 0) -> float:
        if not math.isfinite(minimum_seconds) or minimum_seconds < 0:
            raise ValueError("Minimum remaining time must be finite and nonnegative")
        remaining = self.remaining()
        if remaining <= minimum_seconds:
            raise DeadlineReached(f"Insufficient work time: {remaining:.1f}s remain before persistence reserve")
        return remaining


def extract_final_answer(raw_text: str, *, truncated: bool) -> dict:
    """LFM is always-reasoning: never mistake a thought for the final answer.

    This is structural smoke parsing, not GSM8K extraction or a correctness
    score. A completed reasoning delimiter does not make a truncated final
    answer a completed response. Preserve the raw text separately.
    """
    if not isinstance(raw_text, str):
        raise ValueError("Response text must be a string")
    count = raw_text.count("</think>")
    if count != 1:
        return {"status": "missing_reasoning_end" if count == 0 else "ambiguous_reasoning_end",
                "final_text": None, "reasoning_complete": False, "truncated": truncated}
    final_text = raw_text.split("</think>", 1)[1]
    for terminal in ("<|im_end|>", "<|endoftext|>"):
        if final_text.rstrip().endswith(terminal):
            final_text = final_text.rstrip()[:-len(terminal)]
    final_text = final_text.strip()
    status = "truncated_final" if truncated else ("complete" if final_text else "empty_final")
    return {"status": status, "final_text": final_text, "reasoning_complete": True,
            "truncated": truncated}


def canary_recipe(source: dict) -> dict:
    """An explicit 3-block derivative, not a relabeling of the full recipe."""
    if source.get("model_id") != MODEL_ID or source.get("model_revision") != MODEL_REVISION:
        raise ValueError("This canary supports only the reviewed immutable LFM model revision")
    if source.get("dtype") != "bfloat16":
        raise ValueError("This canary requires the reviewed BF16 protocol")
    recipe = copy.deepcopy(source)
    calibration = recipe["calibration"]
    if calibration.get("source_order") != ["alpaca", "GSM8K", "CodeAlpaca"]:
        raise ValueError("Unexpected calibration source order")
    if [item.get("name") for item in calibration.get("sources", [])] != calibration["source_order"]:
        raise ValueError("Calibration sources do not match the source order")
    if [item.get("percent") for item in calibration["sources"]] != [30, 35, 35]:
        raise ValueError("Unexpected mixed calibration allocation")
    calibration.update(sequences=3, sequence_length=1028, total_tokens=3084)
    recipe["status"] = "engineering_canary_not_scientific_results"
    return recipe


def validate_packed_canary(blocks: list[list[int]], manifest: dict) -> list[str]:
    """Check the real packer's schema and return immutable collector batch IDs."""
    from src.mixed_domain_pruning.calibration import canonical_hash, token_hash
    if len(blocks) != 3 or any(len(block) != 1028 for block in blocks):
        raise ValueError("Canary must contain exactly three packed blocks of 1028 tokens")
    sources = manifest.get("source_manifests", [])
    if len(sources) != 3 or [item["source"]["name"] for item in sources] != ["alpaca", "GSM8K", "CodeAlpaca"]:
        raise ValueError("Canary must contain one block per source in the reviewed order")
    hashes = [token_hash(block) for block in blocks]
    if any(item.get("blocks") != 1 or item.get("block_sha256") != [digest]
           for item, digest in zip(sources, hashes)):
        raise ValueError("Canary source block hashes do not match the packed token IDs")
    if manifest.get("total_tokens") != 3084 or manifest.get("blocks_sha256") != canonical_hash(hashes):
        raise ValueError("Canary total tokens or aggregate block hash do not match")
    return [f"{index}:{digest}" for index, digest in enumerate(hashes)]


class DurableOutputs:
    """Single-writer CAS checkpoints followed by explicit Volume commits."""
    def __init__(self, output_dir: Path, volume):
        from src.mixed_domain_pruning.artifacts import save_checkpoint
        self.output_dir, self.volume = output_dir, volume
        self.save_checkpoint = save_checkpoint
        self.digests: dict[str, str] = {}
        self.owned = False

    def write(self, name: str, payload: dict) -> None:
        if Path(name).name != name or not name.endswith(".json"):
            raise ValueError("Artifact must be a simple JSON filename")
        # Include envelope overhead. Atomic replacement briefly needs both old
        # and new files, hence the separate per-artifact and directory bounds.
        size = len(json.dumps(payload, sort_keys=True, allow_nan=False).encode()) + 1024
        if size > MAX_ARTIFACT_BYTES:
            raise ValueError("Artifact exceeds the reserved 8 MiB size limit")
        present = sum(path.stat().st_size for path in self.output_dir.rglob("*") if path.is_file())
        if present + size > MAX_DIRECTORY_BYTES:
            raise ValueError("Canary output exceeds the reserved 64 MiB directory limit")
        digest = self.save_checkpoint(self.output_dir / name, payload,
                                      expected_previous_sha256=self.digests.get(name))
        self.digests[name] = digest
        if name == "status.json":
            self.owned = True
        # No fallback to a misleading local-only success state.
        self.volume.commit()


class VolumeV2Committer:
    """Explicit authenticated-by-mount v2 persistence; no Modal resource API.

    The launcher must verify the volume's remote backend version before creating
    the Sandbox. Successful `sync <mountpoint>` commits all data and metadata
    for v2 mounts; it is not the documented v1 commit mechanism. See Modal's
    sandbox-files guide, "Committing Volume changes with sync (v2 only)".
    """
    def __init__(self, mount_root: str | Path, *, verified_version: int, timeout_seconds: float = 30):
        if type(verified_version) is not int or verified_version != 2:
            raise ValueError("Explicit remote verification of Volume version 2 is required")
        if not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 30:
            raise ValueError("Volume sync timeout must be positive and at most 30 seconds")
        self.mount_root = Path(mount_root)
        if not self.mount_root.is_absolute() or not self.mount_root.is_dir():
            raise ValueError("Volume sync requires an existing absolute mountpoint")
        self.resolved_root = self.mount_root.resolve(strict=True)
        if self.resolved_root == Path("/"):
            raise ValueError("Refusing to sync the filesystem root instead of a dedicated Volume")
        self.timeout_seconds = float(timeout_seconds)

    def commit(self) -> None:
        if self.mount_root.resolve(strict=True) != self.resolved_root:
            raise ValueError("Volume mountpoint changed after verification")
        subprocess.run(["sync", str(self.mount_root)], check=True, timeout=self.timeout_seconds)


def _runtime_packages() -> list[str]:
    return sorted({f"{distribution.metadata['Name']}=={distribution.version}"
                   for distribution in importlib.metadata.distributions()
                   if distribution.metadata.get("Name")})


def resolve_results_paths(output_path: str | Path, mount_path: str | Path = "/results") -> tuple[Path, Path]:
    """Validate confinement after resolving the Volume's own mount symlink.

    Modal may expose /results as a symlink to an internal mount directory.
    Resolve both sides, while refusing the volume root itself and any nested
    symlink that sends the output outside that resolved volume root.
    """
    mount = Path(mount_path)
    output = Path(output_path)
    if not mount.is_absolute() or not output.is_absolute():
        raise ValueError("Volume mount and output paths must be absolute")
    try:
        root = mount.resolve(strict=True)
        target = output.resolve()
    except (OSError, RuntimeError) as error:
        raise ValueError("Unable to resolve the results Volume mount or output path") from error
    if not root.is_dir():
        raise ValueError("Expected results Volume mount is absent or not a directory")
    if target == root or root not in target.parents:
        raise ValueError("Output must be a dedicated subdirectory of the resolved results Volume")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ValueError("Output directory is not empty; reconcile its existing run instead of replaying it")
    return root, target


def run(args: argparse.Namespace) -> int:
    from src.mixed_domain_pruning.artifacts import read_checkpoint
    from src.mixed_domain_pruning.calibration import canonical_hash

    deadline = Deadline(args.deadline_epoch)
    deadline.require(120)
    volume_root, output_dir = resolve_results_paths(args.output_dir)
    source = json.loads(Path(args.config).read_text())
    recipe = canary_recipe(source)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("HF_HOME", "/tmp/lfm-canary-hf")
    for cache_variable in ("HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "TRANSFORMERS_CACHE"):
        if cache_variable in os.environ:
            cache_path = Path(os.environ[cache_variable]).resolve()
            if cache_path == volume_root or volume_root in cache_path.parents:
                raise ValueError("Model/dataset caches must not use the persistent results volume")

    # Sandboxes need no injected Modal API credentials for explicit v2 sync.
    # This argument is an assertion from the caller's remote metadata check,
    # not a substitute for that check in the budget-gated launcher.
    if args.volume_version != 2:
        raise ValueError("The results volume must be remotely verified as version 2")
    volume = VolumeV2Committer("/results", verified_version=args.volume_version)
    outputs = DurableOutputs(output_dir, volume)
    started = time.time()
    phase = "persistence_probe"
    state = {"schema_version": 1, "kind": "lfm_engineering_canary", "status": "running",
             "phase": phase, "started_epoch": started, "deadline_epoch": deadline.epoch,
             "persistence_reserve_seconds": deadline.reserve, "volume_name": args.volume_name,
             "volume_version": args.volume_version, "persistence_method": "explicit_v2_sync_mountpoint",
             "entrypoint_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "source_config_sha256": canonical_hash(source), "canary_recipe_sha256": canonical_hash(recipe),
             "completed_blocks": 0, "total_blocks": 3, "completed_generations": 0,
             "scientific_results": False, "quality_claim": "None; engineering smoke test only"}

    def status(next_phase: str, **fields):
        nonlocal phase
        phase = next_phase
        state.update(phase=next_phase, updated_epoch=time.time(), **fields)
        outputs.write("status.json", state)
        print(json.dumps({"phase": phase, "status": state["status"],
                          "completed_blocks": state["completed_blocks"],
                          "completed_generations": state["completed_generations"]}), flush=True)

    previous_handlers = {}

    def interrupt(signum, frame):
        raise DeadlineReached(f"Received signal {signum}; preserving completed artifacts")

    try:
        # MUST happen before Torch, CUDA initialization, tokenizer or weights.
        status("persistence_probe")
        outputs.write("recipe.json", {"source": source, "canary": recipe})
        outputs.write("runtime.json", {"python": sys.version, "platform": platform.platform(),
                                       "packages": _runtime_packages()})
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
            previous_handlers[signum] = signal.signal(signum, interrupt)
        signal.setitimer(signal.ITIMER_REAL, deadline.require())

        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
        from src.mixed_domain_pruning.calibration import build_calibration, load_pinned_sources
        from src.mixed_domain_pruning.lfm_scoring import LfmScoreCollector, apply_lfm_pruning, build_pruning_masks

        if transformers.__version__ != TRANSFORMERS_VERSION:
            raise ValueError(f"Expected transformers=={TRANSFORMERS_VERSION}")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("The reserved canary requires exactly one visible CUDA GPU")
        if not torch.cuda.is_bf16_supported():
            raise ValueError("The reserved CUDA device does not support BF16")
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
        # Use one explicit eager expert backend, not automatic grouped kernels.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        gpu = torch.cuda.get_device_properties(0)
        outputs.write("runtime_gpu.json", {"torch": torch.__version__, "transformers": transformers.__version__,
                    "cuda_runtime": torch.version.cuda, "gpu_name": gpu.name,
                    "gpu_total_bytes": gpu.total_memory, "seed": 1234,
                    "attention_implementation": "sdpa", "experts_implementation": "eager",
                    "tf32": False, "dtype": "bfloat16"})
        deadline.require(120)
        status("tokenizer_and_calibration")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
                                                  trust_remote_code=False, token=False)
        template_probe = tokenizer.apply_chat_template([{"role": "user", "content": "Hello"}],
                                                       tokenize=False, add_generation_prompt=True)
        if not template_probe.rstrip().endswith("<think>"):
            raise ValueError("Pinned LFM tokenizer does not expose the expected native reasoning prefix")
        blocks, manifest = build_calibration(recipe, tokenizer, load_pinned_sources(recipe))
        batch_ids = validate_packed_canary(blocks, manifest)
        outputs.write("calibration_tokens.json", {"blocks": blocks})
        outputs.write("calibration_manifest.json", manifest)
        outputs.write("template_probe.json", {"rendered_prompt": template_probe,
                                               "chat_template": tokenizer.chat_template})

        deadline.require(120)
        status("model_loading")
        load_started = time.monotonic()
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16, device_map="cuda:0",
            trust_remote_code=False, token=False, attn_implementation="sdpa", experts_implementation="eager",
        ).eval()
        torch.cuda.synchronize()
        load_seconds = time.monotonic() - load_started
        if model.config.model_type != "lfm2_moe" or model.config._commit_hash != MODEL_REVISION:
            raise ValueError("Loaded model architecture or immutable revision differs from the reviewed protocol")
        if {parameter.dtype for parameter in model.parameters()} != {torch.bfloat16}:
            raise ValueError("Loaded weights do not all use the required BF16 dtype")
        if {parameter.device.type for parameter in model.parameters()} != {"cuda"}:
            raise ValueError("Weights were unexpectedly offloaded outside the reserved GPU")
        outputs.write("model_config.json", {"model": model.config.to_dict(),
                                             "generation_defaults": model.generation_config.to_dict()})
        base = model.model
        provenance = {"model_revision": MODEL_REVISION, "model_id": MODEL_ID,
                      "token_manifest_sha256": canonical_hash(manifest),
                      "source_config_sha256": canonical_hash(source),
                      "canary_recipe_sha256": canonical_hash(recipe), "purpose": "engineering_canary"}
        outputs.write("provenance.json", provenance)
        collector = LfmScoreCollector(base, provenance, chunk_tokens=256)
        parity_input = torch.tensor([blocks[0]], device="cuda", dtype=torch.long)
        deadline.require()
        status("native_forward_parity")
        with torch.inference_mode():
            native = base(input_ids=parity_input, use_cache=False).last_hidden_state.detach().clone()
        calibration_times = []
        for index, block in enumerate(blocks):
            deadline.require()
            status("calibration", current_block=index)
            ids = torch.tensor([block], device="cuda", dtype=torch.long)
            begin = time.monotonic()
            observed = collector.collect_batch(batch_ids[index], input_ids=ids).last_hidden_state
            torch.cuda.synchronize()
            calibration_times.append(time.monotonic() - begin)
            if index == 0:
                torch.testing.assert_close(observed, native, atol=0, rtol=0)
                outputs.write("parity.json", {"native_instrumented_exact_match": True,
                                              "max_absolute_difference": 0.0})
            if not torch.isfinite(observed).all():
                raise ValueError("Non-finite native calibration output")
            outputs.write("raw_accumulators.json", collector.state_dict())
            # Rehydrate every committed state before proceeding. No block replay.
            committed, _ = read_checkpoint(output_dir / "raw_accumulators.json")
            recovered = LfmScoreCollector(base, provenance, chunk_tokens=256)
            recovered.load_state_dict(committed)
            if recovered.state_dict() != collector.state_dict():
                raise ValueError("Committed raw accumulator recovery changed the state")
            collector = recovered
            status("calibration", completed_blocks=index + 1)
            del ids, observed
        del native, parity_input
        statistics = collector.finalize()
        outputs.write("statistics.json", statistics)

        # Six short forward checks, not six benchmark/evaluation runs.
        mask_checks = []
        deadline.require()
        probe_ids = torch.tensor([blocks[0][:128]], device="cuda", dtype=torch.long)
        with torch.inference_mode():
            restored_reference = base(input_ids=probe_ids, use_cache=False).last_hidden_state.clone()
        for strategy in ("reap", "replaceability_only", "energy"):
            for ratio in (0.25, 0.50):
                deadline.require()
                status("mask_validation", current_strategy=strategy, current_ratio=ratio)
                masks = build_pruning_masks(base, statistics, strategy, ratio, expected_provenance=provenance)
                if any(len(removed) != int(model.config.num_experts * ratio) for removed in masks.values()):
                    raise ValueError("Wrong pruning mask cardinality")
                seen = set()
                hooks = []

                def check_exclusion(layer_index, removed):
                    def observe(module, inputs):
                        _, selected, weights = inputs
                        if any(bool((selected == expert).any()) for expert in removed):
                            raise ValueError("A removed expert was selected")
                        if not torch.isfinite(weights).all():
                            raise ValueError("Masked routing returned non-finite weights")
                        seen.add(layer_index)
                    return observe

                try:
                    for layer_index, block in collector.blocks.items():
                        hooks.append(block.experts.register_forward_pre_hook(check_exclusion(layer_index, masks[layer_index])))
                    with apply_lfm_pruning(base, masks), torch.inference_mode():
                        output = base(input_ids=probe_ids, use_cache=False).last_hidden_state
                        if not torch.isfinite(output).all() or seen != set(collector.blocks):
                            raise ValueError("Pruned output was invalid or some sparse layers were not observed")
                finally:
                    for hook in hooks:
                        hook.remove()
                if any(hasattr(block, "_mixed_domain_pruning_mask") for block in collector.blocks.values()):
                    raise ValueError("Pruning restoration left an active mask")
                with torch.inference_mode():
                    restored = base(input_ids=probe_ids, use_cache=False).last_hidden_state
                torch.testing.assert_close(restored, restored_reference, atol=0, rtol=0)
                mask_checks.append({"strategy": strategy, "ratio": ratio, "reduction": "mean",
                                    "masks_removed_ids": {str(key): list(value) for key, value in masks.items()},
                                    "all_layers_observed": True, "removed_experts_never_selected": True,
                                    "native_output_restored_exactly": True})
                outputs.write("mask_checks.json", {"checks": mask_checks})
        del probe_ids, restored_reference, restored, output

        class StopAtWorkDeadline(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return torch.full((input_ids.shape[0],), deadline.remaining() <= 0,
                                  device=input_ids.device, dtype=torch.bool)

        generations = []
        generation_options = {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False,
                              "repetition_penalty": 1.0, "use_cache": True}
        for domain, prompt in PROMPTS:
            deadline.require()
            status("generation_smoke", current_domain=domain)
            rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                      tokenize=False, add_generation_prompt=True)
            if not rendered.rstrip().endswith("<think>"):
                raise ValueError("Native reasoning template changed between prompts")
            encoded = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to("cuda")
            begin = time.monotonic()
            with torch.inference_mode():
                generated = model.generate(**encoded, **generation_options,
                                            stopping_criteria=StoppingCriteriaList([StopAtWorkDeadline()]))
            torch.cuda.synchronize()
            elapsed = time.monotonic() - begin
            token_ids = generated[0, encoded.input_ids.shape[1]:].cpu().tolist()
            raw_text = tokenizer.decode(token_ids, skip_special_tokens=False)
            eos_ids = model.generation_config.eos_token_id
            eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
            ended_eos = bool(token_ids and token_ids[-1] in eos_ids)
            finish_reason = "eos" if ended_eos else ("deadline" if deadline.remaining() <= 0 else "max_new_tokens")
            item = {"domain": domain, "prompt": prompt, "rendered_prompt": rendered,
                    "input_token_ids": encoded.input_ids[0].cpu().tolist(),
                    "generated_token_ids": token_ids, "raw_text": raw_text,
                    "generation_overrides": generation_options, "unpruned": True,
                    "finish_reason": finish_reason, "elapsed_seconds": elapsed,
                    "new_tokens_per_second": len(token_ids) / elapsed if elapsed else None,
                    "extraction": extract_final_answer(raw_text, truncated=not ended_eos),
                    "correctness_evaluated": False, "generated_code_executed": False}
            generations.append(item)
            outputs.write(f"generation_{domain}.json", item)
            status("generation_smoke", completed_generations=len(generations))
        final_ready = all(item["extraction"]["status"] == "complete" for item in generations)
        summary = {"kind": "engineering_canary_not_scientific_results", "engineering_checks_passed": True,
                   "generation_protocol_smoke_passed": final_ready, "generation_correctness_evaluated": False,
                   "full_experiment_authorized": False, "calibration_blocks": 3, "calibration_tokens": 3084,
                   "model_load_seconds": load_seconds, "calibration_block_seconds": calibration_times,
                   "calibration_tokens_per_second": 3084 / sum(calibration_times),
                   "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                   "elapsed_seconds": time.time() - started,
                   "unobserved_experts_per_layer": {key: len(value["unobserved_experts"])
                                                     for key, value in statistics["layers"].items()},
                   "limitations": ["Three blocks are not adequate calibration for scientific comparison.",
                                   "Logical masks do not demonstrate memory or inference-speed compression.",
                                   "Four 512-token greedy prompts are not benchmark accuracy or model-card reproduction.",
                                   "No estimated full-study cost or ETA is authorized by this canary alone.",
                                   "No generated code was executed."]}
        outputs.write("summary.json", summary)
        status("complete", status="engineering_pass" if final_ready else "generation_review_required")
        return 0 if final_ready else 2
    except BaseException as error:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if outputs.owned:
            try:
                status(phase, status="stopped_deadline" if isinstance(error, DeadlineReached) else "failed",
                       error_type=type(error).__name__, error=str(error)[:1500])
            except BaseException as persistence_error:
                print(f"Failed to persist final status: {type(persistence_error).__name__}: {persistence_error}",
                      file=sys.stderr, flush=True)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs/mixed_domain_lfm.json"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--volume-name", required=True)
    parser.add_argument("--volume-version", required=True, type=int, choices=[2],
                        help="Caller must have verified the mounted volume's remote backend is version 2")
    parser.add_argument("--deadline-epoch", required=True, type=float)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
