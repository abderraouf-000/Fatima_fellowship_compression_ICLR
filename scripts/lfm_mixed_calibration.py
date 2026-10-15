#!/usr/bin/env python3
"""One resumable 512 x 1028 LFM mixed calibration; no evaluation or cloud API.

The launcher must reserve the cost and enforce a single writer and a maximum
90-minute Sandbox lifetime.  This runner uses the verified v2 results mount's
explicit sync mechanism, checkpoints every block, and stops 60 seconds before
its externally supplied deadline.  Import is stdlib-only and spends nothing.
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
import re
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

KIND = "lfm_full_mixed_calibration"
MODEL_ID = "LiquidAI/LFM2.5-24B-A2B"
MODEL_REVISION = "1769516ac588c4c558089c94f27d96b0dc67b183"
TOTAL_BLOCKS, BLOCK_LENGTH = 512, 1028
MAX_LIFETIME_SECONDS, RESERVE_SECONDS = 5400, 60
MAX_ARTIFACT_BYTES, MAX_DIRECTORY_BYTES = 8 * 1024**2, 64 * 1024**2
EXPECTED_RUNTIME = {
    "torch": "2.14.1+cu130", "transformers": "5.12.1", "cuda_runtime": "13.0",
    "datasets": "4.4.1", "accelerate": "1.11.0", "dtype": "bfloat16",
    "attention_implementation": "sdpa", "experts_implementation": "eager",
    "tf32": False, "seed": 1234,
}
SOURCE_PINS = [
    ("alpaca", "tatsu-lab/alpaca", "dce01c9b08f87459cf36a430d809084718273017", None, 30),
    ("GSM8K", "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main", 35),
    ("CodeAlpaca", "sahil2801/CodeAlpaca-20k", "152bb5e9a29651266b018106053980070a0521a1", None, 35),
]
ARTIFACT_NAMES = {
    "run_metadata.json", "status.json", "recipe.json", "runtime.json", "runtime_gpu.json",
    "calibration_tokens.json", "calibration_manifest.json", "template_probe.json",
    "model_config.json", "provenance.json", "raw_accumulators.json", "statistics.json", "summary.json",
}


class DeadlineReached(RuntimeError):
    pass


class Deadline:
    def __init__(self, epoch, *, clock=time.time, max_lifetime_seconds=MAX_LIFETIME_SECONDS):
        if type(max_lifetime_seconds) is not int or not 0 < max_lifetime_seconds <= 21600:
            raise ValueError("Invalid reviewed lifetime")
        if not isinstance(epoch, (int, float)) or not math.isfinite(epoch):
            raise ValueError("A finite absolute deadline is required")
        self.epoch, self.clock = float(epoch), clock
        if self.epoch - clock() > max_lifetime_seconds:
            raise ValueError(f"Deadline exceeds the reviewed {max_lifetime_seconds // 60}-minute lifetime")

    def remaining(self):
        return self.epoch - self.clock() - RESERVE_SECONDS

    def require(self, minimum=0):
        if not math.isfinite(minimum) or minimum < 0:
            raise ValueError("Invalid required work duration")
        if self.remaining() <= minimum:
            raise DeadlineReached("Stopping before the 60-second persistence reserve")
        return self.remaining()


def validate_recipe(recipe):
    if recipe.get("model_id") != MODEL_ID or recipe.get("model_revision") != MODEL_REVISION or recipe.get("dtype") != "bfloat16":
        raise ValueError("Unexpected model revision or precision")
    c = recipe.get("calibration", {})
    expected = {"seed": 1234, "sequences": TOTAL_BLOCKS, "sequence_length": BLOCK_LENGTH,
                "total_tokens": TOTAL_BLOCKS * BLOCK_LENGTH, "include_answers": True,
                "add_generation_prompt": True, "append_eos": True,
                "source_order": [item[0] for item in SOURCE_PINS]}
    if any(c.get(key) != value for key, value in expected.items()):
        raise ValueError("Only the full reviewed 512 x 1028 mixed calibration is accepted")
    sources = [{"name": name, "dataset_id": dataset, "revision": revision,
                "configuration": configuration, "split": "train", "percent": percent}
               for name, dataset, revision, configuration, percent in SOURCE_PINS]
    if c.get("sources") != sources:
        raise ValueError("Dataset revisions, ordering or mixture differ from the reviewed recipe")
    return copy.deepcopy(recipe)


def protocol_identity(recipe):
    """Cheap pre-GPU identity, also used by the launcher's resume audit."""
    from src.mixed_domain_pruning.calibration import canonical_hash
    recipe = validate_recipe(recipe)
    paths = ("scripts/lfm_mixed_calibration.py", "scripts/lfm_bounded_canary.py",
             "src/mixed_domain_pruning/lfm_scoring.py", "src/mixed_domain_pruning/calibration.py",
             "src/mixed_domain_pruning/artifacts.py")
    protocol = {"recipe": recipe, "expected_runtime": EXPECTED_RUNTIME,
                "source_files": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in paths},
                "total_blocks": TOTAL_BLOCKS, "block_length": BLOCK_LENGTH,
                "score_reduction": "selected-token means and raw sums; frequency counts",
                "evaluation": False, "checkpoint_every_blocks": 1}
    return {"schema_version": 1, "kind": KIND, "protocol_sha256": canonical_hash(protocol), "protocol": protocol}


def resolve_output(output_path, mount_path="/results"):
    mount, target = Path(mount_path), Path(output_path)
    if not mount.is_absolute() or not target.is_absolute():
        raise ValueError("Absolute mount/output paths required")
    root, output = mount.resolve(strict=True), target.resolve()
    if not root.is_dir() or output == root or root not in output.parents:
        raise ValueError("Output must be a dedicated directory within the results Volume")
    if output.exists() and not output.is_dir():
        raise ValueError("Output is not a directory")
    return root, output


class Outputs:
    """Checksummed, single-writer CAS files; reopen only with explicit resume."""
    def __init__(self, directory, committer, *, resume=False):
        from src.mixed_domain_pruning.artifacts import read_checkpoint, save_checkpoint
        self.directory, self.committer = Path(directory), committer
        self.read_checkpoint, self.save_checkpoint = read_checkpoint, save_checkpoint
        self.digests = {}
        files = list(self.directory.iterdir()) if self.directory.exists() else []
        if files and not resume:
            raise ValueError("Output exists; explicit verified --resume required")
        if resume and not files:
            raise ValueError("Cannot resume an empty/missing output directory")
        for path in files:
            if path.is_symlink() or not path.is_file():
                raise ValueError("Unexpected nested output or symlink")
            if path.name in ARTIFACT_NAMES:
                if path.stat().st_size > MAX_ARTIFACT_BYTES:
                    raise ValueError("Existing artifact exceeds 8 MiB")
                _, digest = read_checkpoint(path)
                self.digests[path.name] = digest
            elif not any(path.name == name + ".lock" or path.name.startswith(name + ".tmp-") for name in ARTIFACT_NAMES):
                raise ValueError("Unrecognized existing output; do not overwrite it")
        if sum(path.stat().st_size for path in files) > MAX_DIRECTORY_BYTES:
            raise ValueError("Existing directory exceeds 64 MiB")
        if resume and "run_metadata.json" not in self.digests:
            raise ValueError("Missing full-calibration metadata; cannot reuse a canary")

    def read(self, name):
        if name not in self.digests:
            return None
        payload, digest = self.read_checkpoint(self.directory / name)
        if digest != self.digests[name]:
            raise ValueError("Artifact changed concurrently; reconcile before proceeding")
        return payload

    def write(self, name, payload):
        if name not in ARTIFACT_NAMES:
            raise ValueError("Unsupported artifact filename")
        size = len(json.dumps(payload, sort_keys=True, allow_nan=False).encode()) + 1024
        if size > MAX_ARTIFACT_BYTES:
            raise ValueError("Artifact exceeds the reserved 8 MiB limit")
        existing = sum(path.stat().st_size for path in self.directory.iterdir()) if self.directory.exists() else 0
        if existing + size > MAX_DIRECTORY_BYTES:
            raise ValueError("Atomic write would exceed the reserved 64 MiB directory limit")
        digest = self.save_checkpoint(self.directory / name, payload, expected_previous_sha256=self.digests.get(name))
        self.digests[name] = digest
        self.committer.commit()

    def ensure(self, name, payload):
        previous = self.read(name)
        if previous is not None:
            if previous != payload:
                raise ValueError(f"Immutable artifact mismatch: {name}")
        else:
            self.write(name, payload)


def validate_tokens(recipe, blocks, manifest):
    from src.mixed_domain_pruning.calibration import canonical_hash, token_hash
    validate_recipe(recipe)
    if len(blocks) != TOTAL_BLOCKS or any(len(block) != BLOCK_LENGTH for block in blocks):
        raise ValueError("Expected exactly 512 complete 1028-token blocks, not canary statistics")
    identity = {"model_id": MODEL_ID, "model_revision": MODEL_REVISION, "calibration": recipe["calibration"]}
    if manifest.get("recipe") != identity or manifest.get("recipe_sha256") != canonical_hash(identity):
        raise ValueError("Token manifest recipe identity mismatch")
    hashes = [token_hash(block) for block in blocks]
    if manifest.get("total_tokens") != TOTAL_BLOCKS * BLOCK_LENGTH or manifest.get("blocks_sha256") != canonical_hash(hashes):
        raise ValueError("Token manifest aggregate mismatch")
    sources = manifest.get("source_manifests", [])
    if len(sources) != 3:
        raise ValueError("Missing source manifests")
    offset = 0
    for expected, count, item in zip(recipe["calibration"]["sources"], (154, 179, 179), sources):
        selected = blocks[offset:offset + count]
        flat = [token for block in selected for token in block]
        if (item.get("source") != expected or item.get("blocks") != count or item.get("tokens") != len(flat)
                or item.get("block_sha256") != hashes[offset:offset + count] or item.get("token_sha256") != token_hash(flat)):
            raise ValueError("Source manifest/token mismatch")
        rows = item.get("rows", [])
        cursor, seen = 0, set()
        for row in rows:
            row_id = row.get("source_row_index")
            if type(row_id) is not int or row_id < 0 or row_id in seen:
                raise ValueError("Invalid source row identity")
            seen.add(row_id)
            used, full = row.get("used_token_count"), row.get("full_token_count")
            if type(used) is not int or type(full) is not int or not 0 < used <= full or row.get("packed_start") != cursor:
                raise ValueError("Invalid packed row boundaries")
            cursor += used
            if row.get("packed_end") != cursor or any(not isinstance(row.get(key), str) or not re.fullmatch(r"[a-f0-9]{64}", row[key]) for key in ("source_row_sha256", "formatted_text_sha256", "full_token_sha256")):
                raise ValueError("Missing row/token provenance")
        if cursor != len(flat):
            raise ValueError("Row provenance does not cover all packed tokens")
        offset += count
    return [f"{i}:{digest}" for i, digest in enumerate(hashes)]


def validate_resume_checkpoint(checkpoint, batch_ids, provenance):
    """Cheap compatibility gate, run before weights are downloaded/loaded."""
    from src.mixed_domain_pruning.calibration import canonical_hash
    if checkpoint is None:
        return []
    count = checkpoint.get("completed_blocks")
    if (checkpoint.get("kind") != KIND or checkpoint.get("schema_version") != 1 or checkpoint.get("total_blocks") != TOTAL_BLOCKS
            or checkpoint.get("provenance") != provenance or checkpoint.get("batch_ids_sha256") != canonical_hash(batch_ids)
            or type(count) is not int or not 0 <= count <= TOTAL_BLOCKS):
        raise ValueError("Incompatible full-calibration checkpoint")
    raw = checkpoint.get("collector", {})
    if raw.get("completed_batches") != batch_ids[:count] or raw.get("provenance") != provenance:
        raise ValueError("Completed batch IDs are not the exact immutable token prefix")
    times = checkpoint.get("block_compute_seconds", [])
    if len(times) != count or any(not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0 for t in times):
        raise ValueError("Invalid checkpoint timing history")
    return list(times)


def restore_progress(collector, checkpoint, batch_ids, provenance):
    times = validate_resume_checkpoint(checkpoint, batch_ids, provenance)
    if checkpoint is not None:
        collector.load_state_dict(checkpoint["collector"])
    return times


def validate_saved_progress(outputs):
    """Status can lag its raw commit by one block, never lead it or reset it."""
    previous = outputs.read("status.json")
    raw = outputs.read("raw_accumulators.json")
    statistics, summary = outputs.read("statistics.json"), outputs.read("summary.json")
    reported = (previous or {}).get("completed_blocks", 0)
    completed = (raw or {}).get("completed_blocks", 0)
    if any(type(count) is not int or not 0 <= count <= TOTAL_BLOCKS for count in (reported, completed)):
        raise ValueError("Invalid persisted completion count")
    if reported > completed or completed - reported > 1:
        raise ValueError("Status/raw progress mismatch; never reset or silently replay completed blocks")
    if raw is not None and previous is None:
        raise ValueError("Raw progress has no preceding durable status")
    if statistics is not None or summary is not None:
        if raw is None or completed != TOTAL_BLOCKS:
            raise ValueError("Final artifacts require a complete 512-block raw checkpoint")
        if statistics is None:
            raise ValueError("Summary exists without finalized statistics")
        collector_state = raw.get("collector", {})
        if (statistics.get("completed_batches") != collector_state.get("completed_batches")
                or statistics.get("provenance") != collector_state.get("provenance")):
            raise ValueError("Final statistics and raw checkpoint disagree")
        from src.mixed_domain_pruning.calibration import canonical_hash
        payload = dict(statistics)
        digest = payload.pop("statistics_sha256", None)
        if digest != canonical_hash(payload):
            raise ValueError("Finalized statistics digest mismatch")
        if summary is not None and summary.get("statistics_sha256") != digest:
            raise ValueError("Summary and finalized statistics digest disagree")
    if (previous or {}).get("status") == "complete" and (completed != TOTAL_BLOCKS or statistics is None or summary is None):
        raise ValueError("Completion status lacks its complete verified artifacts")
    return raw


def collect_blocks(collector, blocks, batch_ids, provenance, outputs, deadline, *, prepare, validate_output,
                   synchronize=lambda: None, progress=lambda **kwargs: None, clock=time.monotonic):
    """Dependency-injected core: exact-prefix resume, one durable CAS per block."""
    from src.mixed_domain_pruning.calibration import canonical_hash
    if (len(blocks) != TOTAL_BLOCKS or any(len(block) != BLOCK_LENGTH for block in blocks)
            or len(batch_ids) != TOTAL_BLOCKS or len(set(batch_ids)) != TOTAL_BLOCKS):
        raise ValueError("Only one complete, uniquely identified 512-block calibration is allowed")
    times = restore_progress(collector, outputs.read("raw_accumulators.json"), batch_ids, provenance)
    start_index = len(times)
    for index in range(start_index, TOTAL_BLOCKS):
        deadline.require(max(10, max(times[-10:], default=0) * 2))
        began = clock()
        result = collector.collect_batch(batch_ids[index], **prepare(blocks[index]))
        synchronize()
        elapsed = clock() - began
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid measured block duration")
        validate_output(result)
        times.append(elapsed)
        raw = {"schema_version": 1, "kind": KIND, "provenance": provenance,
               "batch_ids_sha256": canonical_hash(batch_ids), "completed_blocks": index + 1,
               "total_blocks": TOTAL_BLOCKS, "block_compute_seconds": times,
               "collector": collector.state_dict()}
        outputs.write("raw_accumulators.json", raw)
        if outputs.read("raw_accumulators.json") != raw:
            raise ValueError("Committed accumulator verification failed")
        # This end-to-end duration includes the raw checkpoint write and sync.
        wall = clock() - began
        progress(completed_blocks=index + 1, last_block_compute_seconds=elapsed,
                 last_block_with_checkpoint_seconds=wall,
                 remaining_calibration_seconds_estimate=(TOTAL_BLOCKS - index - 1) * wall)
        del result
    if collector.state_dict()["completed_batches"] != batch_ids:
        raise ValueError("Calibration ended without all 512 exact batch IDs")
    return times


def _packages():
    return sorted({f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions() if d.metadata.get("Name")})


def run(args):
    from src.mixed_domain_pruning.calibration import canonical_hash
    from scripts.lfm_bounded_canary import VolumeV2Committer
    deadline = Deadline(args.deadline_epoch)
    deadline.require(120)
    recipe = validate_recipe(json.loads(Path(args.config).read_text()))
    metadata = protocol_identity(recipe)
    root, directory = resolve_output(args.output_dir)
    outputs = Outputs(directory, VolumeV2Committer("/results", verified_version=args.volume_version), resume=args.resume)
    outputs.ensure("run_metadata.json", metadata)
    previous = outputs.read("status.json")
    if previous is not None and (previous.get("kind") != KIND or previous.get("protocol_sha256") != metadata["protocol_sha256"]):
        raise ValueError("Existing status is not this full-calibration protocol")
    checkpoint = validate_saved_progress(outputs)
    if previous is not None and previous.get("status") == "complete":
        raise ValueError("Calibration already complete; do not launch a duplicate")
    state = {"schema_version": 1, "kind": KIND, "status": "running", "phase": "persistence_probe",
             "protocol_sha256": metadata["protocol_sha256"], "started_epoch": (previous or {}).get("started_epoch", time.time()),
             "attempt_started_epoch": time.time(), "attempt": (previous or {}).get("attempt", 0) + 1,
             "deadline_epoch": deadline.epoch, "persistence_reserve_seconds": RESERVE_SECONDS,
             "volume_name": args.volume_name, "volume_version": 2, "persistence_method": "explicit_v2_sync_mountpoint",
             "completed_blocks": 0, "total_blocks": TOTAL_BLOCKS, "evaluation_performed": False}
    if checkpoint is not None:
        state["completed_blocks"] = checkpoint.get("completed_blocks", 0)

    def status(phase, **fields):
        state.update(phase=phase, updated_epoch=time.time(), **fields)
        outputs.write("status.json", state)
        print(json.dumps({key: state.get(key) for key in ("status", "phase", "completed_blocks", "remaining_calibration_seconds_estimate")}), flush=True)

    handlers = {}
    def interrupt(signum, frame):
        raise DeadlineReached(f"Signal {signum}; retain the last committed block")
    try:
        # Probe+sync and exact recipe/code identity precede Torch or downloads.
        status("persistence_probe")
        outputs.ensure("recipe.json", recipe)
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
            handlers[signum] = signal.signal(signum, interrupt)
        signal.setitimer(signal.ITIMER_REAL, deadline.require())
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ.setdefault("HF_HOME", "/tmp/lfm-mixed-calibration-hf")
        for name in ("HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "TRANSFORMERS_CACHE"):
            if name in os.environ:
                cache = Path(os.environ[name]).resolve()
                if cache == root or root in cache.parents:
                    raise ValueError("Download caches must remain off the persistent results Volume")
        outputs.ensure("runtime.json", {"python": platform.python_version(), "platform": platform.platform(), "packages": _packages()})
        import torch
        import transformers
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from src.mixed_domain_pruning.calibration import build_calibration, load_pinned_sources
        from src.mixed_domain_pruning.lfm_scoring import LfmScoreCollector
        actual = {**EXPECTED_RUNTIME, "torch": torch.__version__, "transformers": transformers.__version__,
                  "cuda_runtime": torch.version.cuda, "datasets": importlib.metadata.version("datasets"),
                  "accelerate": importlib.metadata.version("accelerate")}
        if actual != EXPECTED_RUNTIME:
            raise ValueError(f"Runtime differs from successful canary: {actual}")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise ValueError("Exactly one BF16 CUDA device is required")
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        gpu = torch.cuda.get_device_properties(0)
        runtime = {**actual, "gpu_name": gpu.name, "gpu_total_bytes": gpu.total_memory}
        outputs.ensure("runtime_gpu.json", runtime)
        deadline.require(120)
        status("tokenizer_and_calibration")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False, token=False)
        probe = tokenizer.apply_chat_template([{"role": "user", "content": "Hello"}], tokenize=False, add_generation_prompt=True)
        if not probe.rstrip().endswith("<think>"):
            raise ValueError("Native reasoning template mismatch")
        outputs.ensure("template_probe.json", {"rendered_prompt": probe, "chat_template": tokenizer.chat_template})
        token_artifact, manifest = outputs.read("calibration_tokens.json"), outputs.read("calibration_manifest.json")
        if token_artifact is None or manifest is None:
            blocks, manifest = build_calibration(recipe, tokenizer, load_pinned_sources(recipe))
        else:
            if set(token_artifact) != {"blocks"}:
                raise ValueError("Unexpected token artifact fields")
            blocks = token_artifact["blocks"]
        batch_ids = validate_tokens(recipe, blocks, manifest)
        if manifest["tokenizer_chat_template_sha256"] != canonical_hash(tokenizer.chat_template) or manifest["tokenizer_eos_token"] != tokenizer.eos_token:
            raise ValueError("Tokenizer/manifest mismatch")
        outputs.ensure("calibration_tokens.json", {"blocks": blocks})
        outputs.ensure("calibration_manifest.json", manifest)
        provenance = {"model_id": MODEL_ID, "model_revision": MODEL_REVISION, "purpose": KIND,
                      "protocol_sha256": metadata["protocol_sha256"], "token_manifest_sha256": canonical_hash(manifest),
                      "runtime_sha256": canonical_hash(runtime)}
        outputs.ensure("provenance.json", provenance)
        validate_resume_checkpoint(checkpoint, batch_ids, provenance)
        if checkpoint is not None:
            saved_model = outputs.read("model_config.json")
            raw = checkpoint["collector"]
            expected_collector_runtime = {"transformers": EXPECTED_RUNTIME["transformers"],
                                          "parameter_dtypes": ["torch.bfloat16"],
                                          "attention_implementation": "sdpa", "experts_implementation": "eager"}
            if saved_model is None or raw.get("config_sha256") != canonical_hash(saved_model["model"]) or raw.get("runtime") != expected_collector_runtime:
                raise ValueError("Saved raw accumulator model/runtime mismatch before weight loading")
        deadline.require(120)
        status("model_loading")
        began = time.monotonic()
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16,
                    device_map="cuda:0", trust_remote_code=False, token=False, attn_implementation="sdpa", experts_implementation="eager").eval()
        torch.cuda.synchronize()
        load_seconds = time.monotonic() - began
        expected_architecture = {"model_type": "lfm2_moe", "num_hidden_layers": 40, "num_dense_layers": 2,
                                 "num_experts": 64, "num_experts_per_tok": 4, "hidden_size": 2048, "norm_topk_prob": True,
                                 "_commit_hash": MODEL_REVISION, "_attn_implementation": "sdpa", "_experts_implementation": "eager"}
        if any(getattr(model.config, key, None) != value for key, value in expected_architecture.items()):
            raise ValueError("Model architecture/revision/backend mismatch")
        if {p.dtype for p in model.parameters()} != {torch.bfloat16} or {p.device.type for p in model.parameters()} != {"cuda"}:
            raise ValueError("Unexpected precision or CPU offload")
        outputs.ensure("model_config.json", {"model": model.config.to_dict(), "generation_defaults": model.generation_config.to_dict()})
        collector = LfmScoreCollector(model.model, provenance, chunk_tokens=256)
        status("calibration", model_load_seconds=load_seconds)
        def validate_output(result):
            if not torch.isfinite(result.last_hidden_state).all():
                raise ValueError("Non-finite native calibration output")
        times = collect_blocks(collector, blocks, batch_ids, provenance, outputs, deadline,
                              prepare=lambda block: {"input_ids": torch.tensor([block], dtype=torch.long, device="cuda")},
                              validate_output=validate_output, synchronize=torch.cuda.synchronize,
                              progress=lambda **fields: status("calibration", **fields))
        statistics = collector.finalize()
        if len(statistics["completed_batches"]) != TOTAL_BLOCKS:
            raise ValueError("Refusing completion before all 512 blocks")
        outputs.ensure("statistics.json", statistics)
        outputs.ensure("summary.json", {"kind": KIND, "calibration_blocks": TOTAL_BLOCKS,
                        "calibration_tokens": TOTAL_BLOCKS * BLOCK_LENGTH, "source_blocks": [154, 179, 179],
                        "strategies_collected": ["reap", "replaceability_only", "energy", "frequency"],
                        "reduction": "raw sums plus selected-token means; raw frequency counts",
                        "total_model_compute_seconds": sum(times), "block_compute_seconds": times,
                        "statistics_sha256": statistics["statistics_sha256"], "evaluation_performed": False,
                        "limitations": ["Single fixed calibration seed; no benchmark quality results in this stage.",
                                        "Calibration statistics are not evidence that any pruning method improves accuracy."]})
        status("complete", status="complete", completed_blocks=TOTAL_BLOCKS, remaining_calibration_seconds_estimate=0)
        return 0
    except BaseException as error:
        signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            persisted = outputs.read("raw_accumulators.json")
            status(state["phase"], status="stopped_deadline" if isinstance(error, DeadlineReached) else "failed",
                   completed_blocks=(persisted or {}).get("completed_blocks", 0), error_type=type(error).__name__, error=str(error)[:1500])
        except BaseException as persist_error:
            print(f"Final status persistence failed: {persist_error}", file=sys.stderr, flush=True)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for signum, previous_handler in handlers.items():
            signal.signal(signum, previous_handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/mixed_domain_lfm.json"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--volume-name", required=True)
    parser.add_argument("--volume-version", required=True, type=int, choices=[2])
    parser.add_argument("--deadline-epoch", required=True, type=float)
    parser.add_argument("--resume", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
