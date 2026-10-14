"""Offline launcher regression tests. Fake Modal never allocates resources."""

from decimal import Decimal
import json
import sys
from types import SimpleNamespace

import pytest

from scripts import launch_lfm_mixed_calibration as launcher
from src.mixed_domain_pruning.calibration import canonical_hash


def test_quote_bounds_entire_shared_calibration_and_no_retries():
    quote = launcher.quote(launcher.VERIFIED_RATES)
    assert quote.max_runtime_seconds == 5400 and quote.max_idle_seconds == 60
    assert quote.max_attempts == quote.max_containers == quote.gpu_count == 1
    assert quote.cpu_cores == 4 and quote.memory_gib == 96
    assert quote.storage_gib == Decimal("0.1") and quote.storage_retention_seconds == 31 * 86400
    assert quote.fixed_cost_usd == 2 and quote.buffer_fraction == Decimal("0.5")
    assert quote.worst_case_usd() == Decimal("15.235337")


@pytest.mark.parametrize("value", ["a" * 64, "/results/" + "a" * 64, "/results/" + "a" * 64 + "/"])
def test_resume_identity_accepts_only_explicit_configuration(value):
    assert launcher.normalize_resume(value) == "a" * 64


@pytest.mark.parametrize("value", ["", "main", "../" + "a" * 64, "/results/../" + "a" * 64, "a" * 63, "g" * 64])
def test_resume_identity_rejects_ambiguous_or_traversing_paths(value):
    with pytest.raises(ValueError):
        launcher.normalize_resume(value)


def test_entry_has_only_bounded_calibration_and_explicit_resume():
    fresh = launcher.entry_command("/results/" + "a" * 64, 12345, False)
    resumed = launcher.entry_command("/results/" + "a" * 64, 12345, True)
    assert "lfm_mixed_calibration.py" in fresh and "--volume-version 2" in fresh
    assert "--resume" not in fresh and "--resume" in resumed
    assert "lfm_bounded_canary.py --" not in fresh
    assert "lm_eval" not in fresh and "Sandbox.create" not in fresh


@pytest.fixture
def readiness_files(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "configs").mkdir()
    for name in launcher.CANARY_TESTED_FILES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic tested source")
    recipe = {"model_id": "LiquidAI/LFM2.5-24B-A2B", "model_revision": "b" * 40, "dtype": "bfloat16",
              "calibration": {"sequences": 512, "sequence_length": 1028, "total_tokens": 526336}}
    (root / "configs/mixed_domain_lfm.json").write_text(json.dumps(recipe))
    bundle = tmp_path / "canary"
    bundle.mkdir()
    (bundle / "recipe.json").write_text(json.dumps({"payload": {"source": recipe}, "payload_sha256": "c" * 64}))
    identity = "a" * 64
    ledger_path = tmp_path / "budget.json"
    record = {"status": "complete", "resources_terminated": True, "app_id": "ap-canary", "call_id": "sb-canary",
              "config": {"source_files": {name: launcher._file_hash(root / name) for name in launcher.CANARY_TESTED_FILES}}}
    ledger = {"reservations": {identity: record}}
    ledger_path.write_text(json.dumps(ledger))
    intake = {"budget": {"authoritative_ledger": str(ledger_path)},
              "canary_02": {"status": "engineering_pass", "exit_code": 0, "configuration_sha256": identity,
                            "app_id": "ap-canary", "sandbox_id": "sb-canary", "bundle_directory": str(bundle)}}
    intake_path = tmp_path / "intake.json"
    intake_path.write_text(json.dumps(intake))
    monkeypatch.setattr(launcher, "ROOT", root)
    monkeypatch.setattr(launcher, "REQUIRED", {"recipe.json"})
    monkeypatch.setattr(launcher, "verify_canary_bundle", lambda *args: {"complete": True, "engineering_checks_passed": True, "generation_protocol_smoke_passed": True})
    return intake_path, ledger_path, intake, ledger, root


def test_readiness_reads_reconciled_canary_and_matches_reviewed_recipe(readiness_files):
    intake_path, ledger_path, *_ = readiness_files
    result = launcher.verify_readiness(intake_path, ledger_path)
    assert result["engineering_checks_passed"] and result["canary_sandbox_id"] == "sb-canary"


def test_readiness_rejects_unreconciled_or_changed_evidence(readiness_files):
    intake_path, ledger_path, intake, ledger, root = readiness_files
    ledger["reservations"]["a" * 64]["status"] = "launched"
    ledger_path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="reconciled"):
        launcher.verify_readiness(intake_path, ledger_path)
    ledger["reservations"]["a" * 64]["status"] = "complete"
    ledger_path.write_text(json.dumps(ledger))
    (root / launcher.CANARY_TESTED_FILES[0]).write_text("changed after canary")
    with pytest.raises(ValueError, match="implementation changed"):
        launcher.verify_readiness(intake_path, ledger_path)


def test_readiness_rejects_new_ledger_or_failed_canary(readiness_files):
    intake_path, ledger_path, intake, *_ = readiness_files
    with pytest.raises(ValueError, match="authoritative"):
        launcher.verify_readiness(intake_path, ledger_path.parent / "reset-budget.json")
    intake["canary_02"]["status"] = "running"
    intake_path.write_text(json.dumps(intake))
    with pytest.raises(ValueError, match="terminated engineering-pass"):
        launcher.verify_readiness(intake_path, ledger_path)


@pytest.fixture
def fake_launch(monkeypatch):
    calls = []
    readiness = {"model_revision": "b" * 40, "engineering_checks_passed": True}
    app = SimpleNamespace(app_id="ap-calibration", get_dashboard_url=lambda: "https://modal.com/id/ap-calibration")

    class Image:
        def add_local_file(self, *args, **kwargs):
            assert kwargs == {"copy": False}
            return self

    class Volume:
        def hydrate(self):
            calls.append(("hydrate", {}))

    class Ledger:
        def __init__(self, *args):
            pass
        def snapshot(self):
            return {"reservations": {}}
        def reserve(self, config, quote, **kwargs):
            calls.append(("reserve", {"config": config, "quote": quote, **kwargs}))
            return "d" * 64
        def record_launch(self, identity, **kwargs):
            calls.append(("record", kwargs))

    def volume_from_name(name, **kwargs):
        assert name == launcher.VOLUME_NAME and kwargs["version"] == 2
        calls.append(("volume", kwargs))
        return Volume()
    def create(*args, **kwargs):
        calls.append(("create", {"entry": args[2], **kwargs}))
        return SimpleNamespace(object_id="sb-calibration")

    fake_modal = SimpleNamespace(Image=SimpleNamespace(from_id=lambda *args: Image()),
        App=SimpleNamespace(lookup=lambda *args, **kwargs: app),
        Volume=SimpleNamespace(from_name=volume_from_name), Sandbox=SimpleNamespace(create=create))
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    monkeypatch.setattr(sys, "argv", ["launch", "--launch"])
    monkeypatch.setattr(launcher, "verify_readiness", lambda *args: readiness)
    monkeypatch.setattr(launcher, "run_config", lambda proof, resume=None: {"stage": launcher.STAGE, "resume": resume, "model_revision": proof["model_revision"]})
    monkeypatch.setattr(launcher.subprocess, "check_output", lambda *args, **kwargs: "")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *args, **kwargs: calls.append(("tests", {})))
    monkeypatch.setattr(launcher, "command_json", lambda args: [] if "container" in args else launcher.VERIFIED_RATES)
    monkeypatch.setattr(launcher, "BudgetLedger", Ledger)
    monkeypatch.setattr(launcher.time, "time", lambda: 10000)
    return calls, app


def test_one_bounded_calibration_reserves_then_records_public_app_id(fake_launch, capsys):
    calls, app = fake_launch
    assert not hasattr(app, "object_id")
    launcher.main()
    assert [name for name, _ in calls] == ["tests", "reserve", "volume", "hydrate", "create", "record"]
    dispatched = dict(calls)["create"]
    assert dispatched["timeout"] == 5400 and dispatched["cpu"] == (4, 4)
    assert dispatched["memory"] == (65536, 98304) and dispatched["gpu"] == "A100-80GB"
    assert "--deadline-epoch 15280" in dispatched["entry"]
    assert "--resume" not in dispatched["entry"]
    assert dict(calls)["record"] == {"app_id": "ap-calibration", "call_id": "sb-calibration"}
    output = json.loads(capsys.readouterr().out)
    assert output["evaluation_enabled"] is False and output["results_path"] == "/results/" + "d" * 64


def test_dry_run_never_imports_or_invokes_cloud(fake_launch, monkeypatch, capsys):
    calls, _ = fake_launch
    monkeypatch.setattr(sys, "argv", ["launch"])
    launcher.main()
    assert not calls and json.loads(capsys.readouterr().out)["mode"] == "dry_run"


def test_active_containers_prevent_reservation(fake_launch, monkeypatch):
    calls, _ = fake_launch
    monkeypatch.setattr(launcher, "command_json", lambda args: [{"id": "already-running"}])
    with pytest.raises(RuntimeError, match="Active containers"):
        launcher.main()
    assert [name for name, _ in calls] == ["tests"]


def test_missing_app_id_prevents_paid_creation(fake_launch):
    calls, app = fake_launch
    app.app_id = None
    with pytest.raises(RuntimeError, match="public app_id"):
        launcher.main()
    assert [name for name, _ in calls] == ["tests", "reserve"]


def test_resume_readonly_validation_precedes_reservation(fake_launch, monkeypatch, capsys):
    calls, _ = fake_launch
    original = "a" * 64
    resume = {"output_configuration_sha256": original, "checkpoint_sha256": "b" * 64, "completed_blocks": 25}
    monkeypatch.setattr(sys, "argv", ["launch", "--launch", "--resume-from", original])
    monkeypatch.setattr(launcher, "verify_resume", lambda *args: resume)
    launcher.main()
    assert [name for name, _ in calls] == ["tests", "volume", "hydrate", "reserve", "create", "record"]
    assert dict(calls)["volume"]["create_if_missing"] is False
    assert dict(calls)["reserve"]["config"]["resume"] == resume
    assert "--resume" in dict(calls)["create"]["entry"]
    assert json.loads(capsys.readouterr().out)["results_path"] == "/results/" + original


def test_resume_envelope_corruption_fails_closed():
    payload = {"kind": "lfm_full_mixed_calibration"}
    class Volume:
        def read_file(self, path):
            return [json.dumps({"schema_version": 1, "payload": payload, "payload_sha256": "wrong"}).encode()]
    with pytest.raises(ValueError, match="checksum"):
        launcher._read_remote_envelope(Volume(), "/test.json")


def test_canary_checkpoint_is_never_a_full_calibration_resume():
    snapshot = {"reservations": {"a" * 64: {"config": {"stage": "lfm_engineering_canary_not_scientific_sweep"}}}}
    with pytest.raises(ValueError, match="never a canary"):
        launcher.verify_resume(None, "a" * 64, snapshot)


@pytest.fixture
def resume_state(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/mixed_domain_lfm.json").write_text("{}")
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    identity = "a" * 64
    metadata = {"schema_version": 1, "kind": "lfm_full_mixed_calibration", "protocol_sha256": "c" * 64}
    monkeypatch.setitem(sys.modules, "scripts.lfm_mixed_calibration", SimpleNamespace(protocol_identity=lambda recipe: metadata))
    provenance = {"purpose": "lfm_full_mixed_calibration"}
    state = {
        "run_metadata.json": metadata,
        "status.json": {"kind": "lfm_full_mixed_calibration", "protocol_sha256": "c" * 64, "status": "stopped_deadline", "completed_blocks": 25},
        "raw_accumulators.json": {"kind": "lfm_full_mixed_calibration", "total_blocks": 512,
            "completed_blocks": 25, "provenance": provenance,
            "collector": {"completed_batches": [str(i) for i in range(25)], "provenance": provenance}},
    }
    class Volume:
        def read_file(self, path):
            name = path.rsplit("/", 1)[-1]
            if name not in state:
                raise FileNotFoundError(name)
            value = state[name]
            return [json.dumps({"schema_version": 1, "payload": value, "payload_sha256": canonical_hash(value)}).encode()]
    snapshot = {"reservations": {identity: {"status": "complete", "resources_terminated": True,
        "config": {"stage": launcher.STAGE, "results_volume": launcher.VOLUME_NAME}}}}
    return Volume(), identity, snapshot, state


def test_resume_verifies_current_checkpoint_and_attempt_identity(resume_state):
    volume, identity, snapshot, state = resume_state
    proof = launcher.verify_resume(volume, identity, snapshot)
    assert proof["output_configuration_sha256"] == identity and proof["completed_blocks"] == 25
    assert proof["checkpoint_sha256"] == canonical_hash(state["raw_accumulators.json"])


def test_resume_allows_finalization_only_without_replaying512_blocks(resume_state):
    volume, identity, snapshot, state = resume_state
    state["raw_accumulators.json"]["completed_blocks"] = 512
    state["raw_accumulators.json"]["collector"]["completed_batches"] = [str(i) for i in range(512)]
    state["status.json"]["completed_blocks"] = 511
    assert launcher.verify_resume(volume, identity, snapshot)["completed_blocks"] == 512
    state["status.json"]["status"] = "complete"
    with pytest.raises(ValueError, match="already complete"):
        launcher.verify_resume(volume, identity, snapshot)


def test_completed_artifacts_with_stale_status_require_offline_reconciliation(resume_state):
    volume, identity, snapshot, state = resume_state
    state["raw_accumulators.json"]["completed_blocks"] = 512
    state["raw_accumulators.json"]["collector"]["completed_batches"] = [str(i) for i in range(512)]
    state["status.json"]["completed_blocks"] = 512
    state["statistics.json"] = {"test": "final"}
    state["summary.json"] = {"test": "final"}
    with pytest.raises(ValueError, match="reconcile final status offline"):
        launcher.verify_resume(volume, identity, snapshot)


@pytest.mark.parametrize("count,total", [(3, 3), (0, 512), (513, 512)])
def test_resume_rejects_canary_empty_and_invalid_checkpoint_counts(resume_state, count, total):
    volume, identity, snapshot, state = resume_state
    state["raw_accumulators.json"].update(completed_blocks=count, total_blocks=total)
    with pytest.raises(ValueError, match="full512-block"):
        launcher.verify_resume(volume, identity, snapshot)


def test_resume_rejects_unreconciled_related_attempt(resume_state):
    volume, identity, snapshot, _ = resume_state
    snapshot["reservations"]["d" * 64] = {"status": "launched", "config": {"resume": {"output_configuration_sha256": identity}}}
    with pytest.raises(ValueError, match="Every prior attempt"):
        launcher.verify_resume(volume, identity, snapshot)


def test_source_changes_cannot_launch_a_second_fresh_calibration():
    snapshot = {"reservations": {"old-source-hash": {"status": "complete", "config": {"stage": launcher.STAGE}}}}
    with pytest.raises(RuntimeError, match="explicit --resume-from"):
        launcher.verify_stage_admission(snapshot, None)
    launcher.verify_stage_admission(snapshot, "a" * 64)
    launcher.verify_stage_admission({"reservations": {"canary": {"config": {"stage": "lfm_engineering_canary_not_scientific_sweep"}}}}, None)


def test_explicit_resume_recovers_zero_progress_download_without_raw(resume_state):
    volume, identity, snapshot, state = resume_state
    del state["raw_accumulators.json"]
    state["status.json"]["completed_blocks"] = 0
    proof = launcher.verify_resume(volume, identity, snapshot)
    assert proof["completed_blocks"] == 0 and proof["checkpoint_sha256"] is None
    assert proof["zero_progress_status_sha256"] == canonical_hash(state["status.json"])


def test_missing_positive_progress_raw_checkpoint_never_restarts_from_zero(resume_state):
    volume, identity, snapshot, state = resume_state
    del state["raw_accumulators.json"]
    with pytest.raises(ValueError, match="Missing raw checkpoint"):
        launcher.verify_resume(volume, identity, snapshot)


def test_zero_progress_resume_rejects_existing_final_outputs(resume_state):
    volume, identity, snapshot, state = resume_state
    del state["raw_accumulators.json"]
    state["status.json"]["completed_blocks"] = 0
    state["statistics.json"] = {"test": "must not overwrite"}
    with pytest.raises(ValueError, match="offline reconciliation"):
        launcher.verify_resume(volume, identity, snapshot)


@pytest.mark.parametrize("status_count", [26, 23, True, -1])
def test_resume_rejects_inconsistent_status_progress(resume_state, status_count):
    volume, identity, snapshot, state = resume_state
    state["status.json"]["completed_blocks"] = status_count
    with pytest.raises(ValueError, match="count|inconsistent"):
        launcher.verify_resume(volume, identity, snapshot)
