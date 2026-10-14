"""No-download/no-GPU tests for full-calibration persistence and resume."""

import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.lfm_mixed_calibration import (
    BLOCK_LENGTH, TOTAL_BLOCKS, KIND, Deadline, DeadlineReached, Outputs,
    collect_blocks, protocol_identity, resolve_output, restore_progress,
    validate_recipe, validate_resume_checkpoint, validate_saved_progress, validate_tokens,
)
from src.mixed_domain_pruning.artifacts import read_checkpoint, save_checkpoint
from src.mixed_domain_pruning.calibration import build_calibration, canonical_hash


@pytest.fixture
def recipe():
    return json.loads((Path(__file__).parents[1] / "configs/mixed_domain_lfm.json").read_text())


class Committer:
    def __init__(self):
        self.calls = 0
    def commit(self):
        self.calls += 1


class MemoryOutputs:
    def __init__(self):
        self.values = {}
        self.writes = 0
    def read(self, name):
        return copy.deepcopy(self.values.get(name))
    def write(self, name, value):
        # Exercise the JSON serialization used by real artifacts.
        self.values[name] = json.loads(json.dumps(value, allow_nan=False))
        self.writes += 1


class FakeCollector:
    """Deterministic accumulator; no torch/model imports needed for these tests."""
    def __init__(self, provenance, fail_batch=None):
        self.provenance = provenance
        self.done = []
        self.sum = 0
        self.fail_batch = fail_batch
        self.executed = []
    def collect_batch(self, batch_id, input_ids):
        if batch_id == self.fail_batch:
            raise RuntimeError("interrupted model call")
        if batch_id in self.done:
            raise ValueError("duplicate model call")
        self.done.append(batch_id)
        self.executed.append(batch_id)
        self.sum += sum(input_ids)
        return self.sum
    def state_dict(self):
        return {"completed_batches": list(self.done), "sum": self.sum, "provenance": self.provenance}
    def load_state_dict(self, state):
        if self.done or state["provenance"] != self.provenance:
            raise ValueError("bad mock provenance/state")
        self.done, self.sum = list(state["completed_batches"]), state["sum"]


def execute(fake, outputs, *, deadline=None, progress=lambda **kwargs: None):
    blocks = [[index, index + 1] * (BLOCK_LENGTH // 2) for index in range(TOTAL_BLOCKS)]
    ids = [f"{index}:immutable-token-hash" for index in range(TOTAL_BLOCKS)]
    ticks = iter(range(10000))
    return collect_blocks(fake, blocks, ids, fake.provenance, outputs,
                          deadline or Deadline(5300, clock=lambda: 100),
                          prepare=lambda block: {"input_ids": block}, validate_output=lambda result: None,
                          progress=progress, clock=lambda: next(ticks))


def test_import_has_no_framework_or_cloud_side_effects():
    result = subprocess.run([sys.executable, "-B", "-c",
        "import sys; import scripts.lfm_mixed_calibration; "
        "assert all(k not in sys.modules for k in ('torch','transformers','datasets','modal'))"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_deadline_is_bounded_and_keeps_margin():
    clock = [100]
    deadline = Deadline(5500, clock=lambda: clock[0])
    assert deadline.remaining() == 5340
    clock[0] = 5440
    with pytest.raises(DeadlineReached):
        deadline.require()
    with pytest.raises(ValueError, match="90-minute"):
        Deadline(5501, clock=lambda: 100)
    for value in (float("inf"), float("nan"), "5500"):
        with pytest.raises(ValueError):
            Deadline(value)


def test_recipe_and_protocol_reject_canary_or_mutable_inputs(recipe):
    original = copy.deepcopy(recipe)
    identity = protocol_identity(recipe)
    assert recipe == original
    assert identity["kind"] == KIND
    assert identity["protocol_sha256"] == canonical_hash(identity["protocol"])
    for changes in ({"sequences": 3, "total_tokens": 3084}, {"seed": 7}, {"include_answers": False}):
        changed = copy.deepcopy(recipe)
        changed["calibration"].update(changes)
        with pytest.raises(ValueError):
            validate_recipe(changed)
    recipe["calibration"]["sources"][0]["revision"] = "main"
    with pytest.raises(ValueError, match="Dataset"):
        validate_recipe(recipe)


def test_full_real_packer_manifest_and_size_limits(recipe):
    class Tokenizer:
        chat_template, eos_token = "test-template", "<eos>"
        def apply_chat_template(self, messages, **kwargs):
            return "".join(item["content"] for item in messages)
        def __call__(self, text, **kwargs):
            return {"input_ids": list(text.encode())}
    rows = {"alpaca": [(101, {"instruction": "a" * 190000, "output": "b"})],
            "GSM8K": [(103, {"question": "c" * 190000, "answer": "d"})],
            "CodeAlpaca": [(107, {"instruction": "e" * 190000, "output": "f"})]}
    blocks, manifest = build_calibration(recipe, Tokenizer(), rows)
    ids = validate_tokens(recipe, blocks, manifest)
    assert len(ids) == TOTAL_BLOCKS and len(set(ids)) == TOTAL_BLOCKS
    assert [item["blocks"] for item in manifest["source_manifests"]] == [154, 179, 179]
    assert sum(map(len, blocks)) == 526336
    assert len(json.dumps({"blocks": blocks}).encode()) + 1024 < 8 * 1024**2
    assert len(json.dumps(manifest).encode()) + 1024 < 8 * 1024**2
    damaged = copy.deepcopy(manifest)
    damaged["source_manifests"][0]["rows"][0]["packed_end"] -= 1
    with pytest.raises(ValueError, match="provenance"):
        validate_tokens(recipe, blocks, damaged)
    blocks[100][20] += 1
    with pytest.raises(ValueError, match="aggregate"):
        validate_tokens(recipe, blocks, manifest)


def test_durable_outputs_resume_verifies_checksums_and_never_silently_overwrites(tmp_path):
    volume = Committer()
    outputs = Outputs(tmp_path, volume)
    outputs.ensure("run_metadata.json", {"kind": KIND})
    outputs.write("status.json", {"status": "running"})
    outputs.write("raw_accumulators.json", {"completed_blocks": 2})
    resumed = Outputs(tmp_path, volume, resume=True)
    assert resumed.read("raw_accumulators.json") == {"completed_blocks": 2}
    resumed.ensure("run_metadata.json", {"kind": KIND})
    assert volume.calls == 3
    with pytest.raises(ValueError, match="Immutable"):
        resumed.ensure("run_metadata.json", {"kind": "canary"})
    with pytest.raises(ValueError, match="explicit"):
        Outputs(tmp_path, volume)
    resumed.write("raw_accumulators.json", {"completed_blocks": 3})
    assert read_checkpoint(tmp_path / "raw_accumulators.json")[0]["completed_blocks"] == 3
    with pytest.raises(ValueError, match="concurrently"):
        outputs.read("raw_accumulators.json")


def test_corrupt_existing_output_and_canary_resume_are_rejected(tmp_path):
    save_checkpoint(tmp_path / "status.json", {"kind": "lfm_engineering_canary"})
    with pytest.raises(ValueError, match="canary"):
        Outputs(tmp_path, Committer(), resume=True)
    save_checkpoint(tmp_path / "run_metadata.json", {"kind": KIND})
    envelope = json.loads((tmp_path / "status.json").read_text())
    envelope["payload"]["kind"] = KIND
    (tmp_path / "status.json").write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="checksum"):
        Outputs(tmp_path, Committer(), resume=True)


def test_artifact_limits_and_commit_failures_propagate(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.lfm_mixed_calibration.MAX_ARTIFACT_BYTES", 1100)
    with pytest.raises(ValueError, match="8 MiB"):
        Outputs(tmp_path, Committer()).write("status.json", {"big": "x" * 1000})
    assert not list(tmp_path.iterdir())
    class BadCommitter:
        def commit(self):
            raise RuntimeError("sync failed")
    with pytest.raises(RuntimeError, match="sync failed"):
        Outputs(tmp_path, BadCommitter()).write("status.json", {"small": True})


def test_full_resume_is_equivalent_and_replays_no_completed_block():
    provenance = {"purpose": KIND, "model_revision": "test-only"}
    uninterrupted, full = FakeCollector(provenance), MemoryOutputs()
    times = execute(uninterrupted, full)
    assert len(times) == TOTAL_BLOCKS
    assert full.writes == TOTAL_BLOCKS
    interrupted, partial = FakeCollector(provenance, fail_batch="7:immutable-token-hash"), MemoryOutputs()
    with pytest.raises(RuntimeError, match="interrupted"):
        execute(interrupted, partial)
    assert partial.read("raw_accumulators.json")["completed_blocks"] == 7
    resumed = FakeCollector(provenance)
    execute(resumed, partial)
    assert resumed.state_dict() == uninterrupted.state_dict()
    assert resumed.executed == [f"{i}:immutable-token-hash" for i in range(7, TOTAL_BLOCKS)]
    assert partial.writes == TOTAL_BLOCKS
    assert partial.read("raw_accumulators.json")["completed_blocks"] == TOTAL_BLOCKS


def test_deadline_preserves_only_committed_progress():
    clock = [100]
    deadline = Deadline(180, clock=lambda: clock[0])
    outputs, fake = MemoryOutputs(), FakeCollector({"purpose": KIND})
    with pytest.raises(DeadlineReached):
        execute(fake, outputs, deadline=deadline, progress=lambda **kwargs: clock.__setitem__(0, 111))
    assert outputs.read("raw_accumulators.json")["completed_blocks"] == 1


def test_resume_rejects_nonprefix_duplicate_or_wrong_protocol():
    provenance = {"purpose": KIND}
    outputs = MemoryOutputs()
    fake = FakeCollector(provenance, fail_batch="2:immutable-token-hash")
    with pytest.raises(RuntimeError):
        execute(fake, outputs)
    good = outputs.read("raw_accumulators.json")
    ids = [f"{i}:immutable-token-hash" for i in range(TOTAL_BLOCKS)]
    assert validate_resume_checkpoint(good, ids, provenance) == [1, 1]
    for alteration in ("nonprefix", "duplicate", "wrongpurpose", "canary", "nan_time"):
        bad = copy.deepcopy(good)
        if alteration == "nonprefix":
            bad["collector"]["completed_batches"].reverse()
        elif alteration == "duplicate":
            bad["collector"]["completed_batches"][1] = bad["collector"]["completed_batches"][0]
        elif alteration == "wrongpurpose":
            bad["provenance"] = {"purpose": "other"}
        elif alteration == "canary":
            bad["total_blocks"] = 3
        else:
            bad["block_compute_seconds"][0] = float("nan")
        with pytest.raises(ValueError):
            restore_progress(FakeCollector(provenance), bad, ids, provenance)


def test_output_confinement_and_existing_symlinks_are_rejected(tmp_path):
    mount = tmp_path / "results"
    mount.mkdir()
    root, output = resolve_output(mount / "run", mount)
    assert root == mount and output == mount / "run"
    for path in (mount, tmp_path / "elsewhere"):
        with pytest.raises(ValueError):
            resolve_output(path, mount)
    output.mkdir()
    (output / "status.json").symlink_to(tmp_path / "other")
    with pytest.raises(ValueError, match="symlink"):
        Outputs(output, Committer(), resume=True)


def test_resume_never_resets_missing_raw_or_accepts_status_ahead():
    outputs = MemoryOutputs()
    outputs.values["status.json"] = {"completed_blocks": 7, "status": "failed"}
    with pytest.raises(ValueError, match="progress mismatch"):
        validate_saved_progress(outputs)
    outputs.values["raw_accumulators.json"] = {"completed_blocks": 6}
    with pytest.raises(ValueError, match="progress mismatch"):
        validate_saved_progress(outputs)
    outputs.values["raw_accumulators.json"]["completed_blocks"] = 8
    assert validate_saved_progress(outputs)["completed_blocks"] == 8
    outputs.values["statistics.json"] = {}
    with pytest.raises(ValueError, match="complete 512"):
        validate_saved_progress(outputs)


def test_finalization_only_resume_retains_complete_raw_checkpoint():
    outputs = MemoryOutputs()
    outputs.values["status.json"] = {"completed_blocks": 511, "status": "running"}
    outputs.values["raw_accumulators.json"] = {"completed_blocks": 512}
    assert validate_saved_progress(outputs)["completed_blocks"] == 512
    outputs.values["status.json"]["status"] = "complete"
    with pytest.raises(ValueError, match="complete verified"):
        validate_saved_progress(outputs)
