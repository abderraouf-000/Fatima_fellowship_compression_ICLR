"""Canary helper tests: stdlib-only module import, no model download or GPU."""

import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.lfm_bounded_canary import (
    Deadline,
    DeadlineReached,
    DurableOutputs,
    VolumeV2Committer,
    canary_recipe,
    extract_final_answer,
    resolve_results_paths,
    validate_packed_canary,
)


def test_import_has_no_torch_transformers_or_modal_side_effects():
    result = subprocess.run([sys.executable, "-B", "-c",
        "import sys; import scripts.lfm_bounded_canary; "
        "assert all(name not in sys.modules for name in ('torch', 'transformers', 'modal', 'datasets'))"],
        capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_deadline_preserves_persistence_margin():
    clock = [100.0]
    deadline = Deadline(300, reserve=60, clock=lambda: clock[0])
    assert deadline.remaining() == 140
    assert deadline.require(120) == 140
    clock[0] = 240
    with pytest.raises(DeadlineReached):
        deadline.require()
    with pytest.raises(DeadlineReached):
        Deadline(100, clock=lambda: 200).require()


@pytest.mark.parametrize("epoch,reserve", [(float("nan"), 0), (float("inf"), 1), (10, -1), (10, float("nan"))])
def test_invalid_deadlines_rejected(epoch, reserve):
    with pytest.raises(ValueError):
        Deadline(epoch, reserve=reserve)


def test_deadline_cannot_expand_provider_lifetime():
    with pytest.raises(ValueError, match="30-minute"):
        Deadline(1901, clock=lambda: 100)


def test_final_answer_is_not_the_reasoning():
    result = extract_final_answer("<think>Maybe 41, no 42.</think>42<|im_end|>", truncated=False)
    assert result == {"status": "complete", "final_text": "42", "reasoning_complete": True, "truncated": False}
    assert extract_final_answer("I think 42", truncated=True)["final_text"] is None
    assert extract_final_answer("Thoughts</think>", truncated=False)["status"] == "empty_final"
    assert extract_final_answer("Thoughts</think>Answer unfinished", truncated=True)["status"] == "truncated_final"
    assert extract_final_answer("x</think>y</think>z", truncated=False)["status"] == "ambiguous_reasoning_end"


def test_canary_recipe_does_not_mutate_or_relabel_full_calibration():
    path = Path(__file__).resolve().parents[1] / "configs/mixed_domain_lfm.json"
    source = json.loads(path.read_text())
    previous = copy.deepcopy(source)
    result = canary_recipe(source)
    assert source == previous
    assert source["calibration"]["sequences"] == 512
    assert result["calibration"]["sequences"] == 3
    assert result["calibration"]["total_tokens"] == 3084
    assert result["status"] == "engineering_canary_not_scientific_results"
    from src.mixed_domain_pruning.calibration import Source, allocate_blocks
    assert allocate_blocks(3, [Source(**item) for item in result["calibration"]["sources"]]) == [1, 1, 1]
    source["model_revision"] = "main"
    with pytest.raises(ValueError):
        canary_recipe(source)


def test_real_packer_manifest_matches_canary_batch_ids():
    from src.mixed_domain_pruning.calibration import build_calibration, token_hash
    class Tokenizer:
        chat_template = "synthetic-test-template"
        eos_token = "<eos>"
        def apply_chat_template(self, messages, **kwargs):
            return "|".join(message["content"] for message in messages)
        def __call__(self, text, **kwargs):
            return {"input_ids": list(text.encode())}
    source = json.loads((Path(__file__).resolve().parents[1] / "configs/mixed_domain_lfm.json").read_text())
    rows = {"alpaca": [(17, {"instruction": "a" * 1100, "output": "b"})],
            "GSM8K": [(19, {"question": "c" * 1100, "answer": "d"})],
            "CodeAlpaca": [(29, {"instruction": "e" * 1100, "output": "f"})]}
    blocks, manifest = build_calibration(canary_recipe(source), Tokenizer(), rows)
    assert validate_packed_canary(blocks, manifest) == [f"{i}:{token_hash(block)}" for i, block in enumerate(blocks)]
    assert [item["rows"][0]["source_row_index"] for item in manifest["source_manifests"]] == [17, 19, 29]
    bad_manifest = copy.deepcopy(manifest)
    bad_manifest["source_manifests"][0]["block_sha256"] = ["incorrect"]
    with pytest.raises(ValueError, match="hashes"):
        validate_packed_canary(blocks, bad_manifest)
    with pytest.raises(ValueError, match="three packed"):
        validate_packed_canary(blocks[:2], manifest)


def test_persistence_probe_and_updates_are_cas_and_committed(tmp_path):
    class Volume:
        commits = 0
        def commit(self):
            self.commits += 1
    volume = Volume()
    outputs = DurableOutputs(tmp_path, volume)
    outputs.write("status.json", {"phase": "probe"})
    outputs.write("status.json", {"phase": "ready"})
    assert volume.commits == 2 and outputs.owned
    with pytest.raises(ValueError):
        DurableOutputs(tmp_path, volume).write("status.json", {"phase": "replay"})
    with pytest.raises(ValueError):
        outputs.write("../other.json", {})


def test_commit_failure_does_not_claim_durability(tmp_path):
    class Volume:
        def commit(self):
            raise RuntimeError("unavailable volume commit")
    with pytest.raises(RuntimeError, match="unavailable volume commit"):
        DurableOutputs(tmp_path, Volume()).write("status.json", {"phase": "probe"})


def test_artifact_limit_rejects_before_write_or_commit(tmp_path, monkeypatch):
    class Volume:
        def commit(self):
            raise AssertionError("oversized output must fail before commit")
    monkeypatch.setattr("scripts.lfm_bounded_canary.MAX_ARTIFACT_BYTES", 100)
    with pytest.raises(ValueError, match="size limit"):
        DurableOutputs(tmp_path, Volume()).write("status.json", {"text": "x" * 100})
    assert not list(tmp_path.iterdir())


def test_symlinked_modal_volume_mount_accepts_a_dedicated_child(tmp_path):
    physical = tmp_path / "internal_mount"
    physical.mkdir()
    mount = tmp_path / "results"
    mount.symlink_to(physical, target_is_directory=True)
    root, output = resolve_results_paths(mount / "canary-unique", mount)
    assert root == physical.resolve()
    assert output == physical.resolve() / "canary-unique"
    # Validation does not create or change directories.
    assert not output.exists()


def test_volume_root_and_outside_paths_are_rejected(tmp_path):
    physical = tmp_path / "internal_mount"
    physical.mkdir()
    mount = tmp_path / "results"
    mount.symlink_to(physical, target_is_directory=True)
    for output in (mount, physical, tmp_path / "outside", mount / ".." / "outside"):
        with pytest.raises(ValueError, match="dedicated subdirectory"):
            resolve_results_paths(output, mount)
    with pytest.raises(ValueError, match="absolute"):
        resolve_results_paths("relative/run", mount)


def test_nested_symlink_escape_is_rejected(tmp_path):
    physical = tmp_path / "internal_mount"
    physical.mkdir()
    mount = tmp_path / "results"
    mount.symlink_to(physical, target_is_directory=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (physical / "escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="dedicated subdirectory"):
        resolve_results_paths(mount / "escape" / "run", mount)
    (physical / "dangling_escape").symlink_to(tmp_path / "missing_outside", target_is_directory=True)
    with pytest.raises(ValueError, match="dedicated subdirectory"):
        resolve_results_paths(mount / "dangling_escape" / "run", mount)


def test_output_reuse_and_missing_mount_fail_closed(tmp_path):
    mount = tmp_path / "results"
    mount.mkdir()
    existing = mount / "existing-run"
    existing.mkdir()
    (existing / "status.json").touch()
    with pytest.raises(ValueError, match="not empty"):
        resolve_results_paths(existing, mount)
    output_file = mount / "not-directory"
    output_file.touch()
    with pytest.raises(ValueError, match="not empty"):
        resolve_results_paths(output_file, mount)
    with pytest.raises(ValueError, match="Unable to resolve"):
        resolve_results_paths(tmp_path / "absent" / "run", tmp_path / "absent")


def test_v2_sync_uses_only_the_original_mountpoint_and_bounded_timeout(tmp_path, monkeypatch):
    physical = tmp_path / "internal_mount"
    physical.mkdir()
    mount = tmp_path / "results"
    mount.symlink_to(physical, target_is_directory=True)
    calls = []
    monkeypatch.setattr("scripts.lfm_bounded_canary.subprocess.run",
                        lambda *args, **kwargs: calls.append((args, kwargs)))
    VolumeV2Committer(mount, verified_version=2).commit()
    assert calls == [((["sync", str(mount)],), {"check": True, "timeout": 30.0})]


@pytest.mark.parametrize("version", [None, 1, "2", True])
def test_sync_rejects_unverified_or_non_v2_volumes(tmp_path, version):
    with pytest.raises(ValueError, match="version 2"):
        VolumeV2Committer(tmp_path, verified_version=version)


@pytest.mark.parametrize("timeout", [0, -1, 31, float("inf"), float("nan")])
def test_sync_timeout_is_always_bounded(tmp_path, timeout):
    with pytest.raises(ValueError, match="30 seconds"):
        VolumeV2Committer(tmp_path, verified_version=2, timeout_seconds=timeout)


@pytest.mark.parametrize("error", [subprocess.CalledProcessError(1, ["sync", "/results"]),
                                   subprocess.TimeoutExpired(["sync", "/results"], 30)])
def test_sync_failures_propagate_without_sdk_or_background_fallback(tmp_path, monkeypatch, error):
    calls = []
    def fail(*args, **kwargs):
        calls.append((args, kwargs))
        raise error
    monkeypatch.setattr("scripts.lfm_bounded_canary.subprocess.run", fail)
    with pytest.raises(type(error)):
        VolumeV2Committer(tmp_path, verified_version=2).commit()
    assert len(calls) == 1
