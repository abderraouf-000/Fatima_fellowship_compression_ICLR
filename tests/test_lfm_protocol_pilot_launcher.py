"""Pure/fake-provider tests; never allocate cloud resources or run generated code."""

import copy
from decimal import Decimal
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scripts import launch_lfm_protocol_pilot as launcher
from src.mixed_domain_pruning.calibration import canonical_hash, token_hash
from src.mixed_domain_pruning.pilot_records import KIND, protocol_metadata, response_identity


def test_fixed_quote_has_one_entire_bounded_sandbox_and_permanent_margin():
    quote = launcher.quote(launcher.VERIFIED_RATES)
    assert quote.max_runtime_seconds == 5400 and quote.max_idle_seconds == 60
    assert quote.max_attempts == quote.max_containers == quote.gpu_count == 1
    assert quote.cpu_cores == 4 and quote.memory_gib == 96
    assert quote.storage_gib == Decimal(".1") and quote.storage_retention_seconds == 31 * 86400
    assert quote.worst_case_usd() == Decimal("15.235337")


@pytest.mark.parametrize("value", ["a" * 64, "/results/" + "a" * 64, "/results/" + "a" * 64 + "/"])
def test_resume_path_is_one_exact_configuration(value):
    assert launcher.normalize_resume(value) == "a" * 64


@pytest.mark.parametrize("value", ["", "..", "../" + "a" * 64, "/results/../" + "a" * 64, "a" * 63, "A" * 64])
def test_ambiguous_resume_paths_rejected(value):
    with pytest.raises(ValueError):
        launcher.normalize_resume(value)


def test_entry_is_only_pilot_and_no_generated_code_execution():
    fresh = launcher.entry_command("/results/" + "a" * 64, "/calibration/" + "b" * 64, 12345, False)
    assert "--volume-version 2" in fresh and "lfm_protocol_pilot.py" in fresh
    assert "--expected-calibration-metadata" in fresh and "--resume" not in fresh
    assert "--resume" in launcher.entry_command("/results/a", "/calibration/b", 12345, True)
    assert "code_grader" not in fresh and "lm_eval" not in fresh and "Sandbox.create" not in fresh
    assert "scripts/lfm_mixed_calibration.py" in launcher.FILES


@pytest.fixture
def readiness_files(tmp_path, monkeypatch):
    manifest = json.loads(launcher.MANIFEST.read_text())
    identity = manifest["calibration_configuration_sha256"]
    root = tmp_path / "repo"
    sources = {}
    for name in ("src/mixed_domain_pruning/lfm_scoring.py", "src/mixed_domain_pruning/artifacts.py"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("verified source")
        sources[name] = launcher._hash(path)
    expected = {"protocol": {"source_files": sources, "expected_runtime": {"torch": "synthetic"}}}
    expected["protocol_sha256"] = canonical_hash(expected["protocol"])
    checked = {"valid": True, "mask_ready": True, "envelope_checksums_verified": True,
               "model_id": manifest["model_id"], "model_revision": manifest["model_revision"],
               "statistics_sha256": "b" * 64, "protocol_sha256": expected["protocol_sha256"],
               "artifact_payload_sha256": {"statistics.json": "c" * 64}}
    ledger = {"reservations": {identity: {"status": "complete", "resources_terminated": True,
        "app_id": "ap-calibration", "call_id": "sb-calibration",
        "config": {"source_files": sources, "results_volume": "lfm-mixed-calibration-results-v2"}}}}
    paths = {name: tmp_path / (name + ".json") for name in ("intake", "ledger", "proposal", "manifest", "anchor")}
    intake = {"budget": {"authoritative_ledger": str(paths["ledger"])}, "calibration_01": {
        "status": "complete_verified", "exit_code": 0, "configuration_sha256": identity,
        "app_id": "ap-calibration", "sandbox_id": "sb-calibration", "results_volume": "lfm-mixed-calibration-results-v2",
        "results_path": "/" + identity, "bundle_directory": str(tmp_path / "bundle"),
        "protocol_sha256": expected["protocol_sha256"]}}
    proposal = {"calibration_configuration_sha256": identity, "maximum_generations": 32,
        "conditions": manifest["conditions"], "model_id": manifest["model_id"], "model_revision": manifest["model_revision"]}
    values = dict(intake=intake, ledger=ledger, proposal=proposal, manifest=manifest, anchor=expected)
    def save():
        for name, payload in values.items():
            paths[name].write_text(json.dumps(payload))
    save()
    monkeypatch.setattr(launcher, "ROOT", root)
    monkeypatch.setattr(launcher, "validate_calibration_bundle", lambda *args, **kwargs: checked)
    def verify():
        return launcher.verify_readiness(*(paths[name] for name in ("intake", "ledger", "proposal", "manifest", "anchor")))
    return SimpleNamespace(paths=paths, values=values, checked=checked, root=root, save=save, verify=verify, identity=identity)


def test_readiness_requires_external_verified_full_calibration_and_shared_semantics(readiness_files):
    data = readiness_files
    result = data.verify()
    wanted = protocol_metadata(data.values["manifest"], data.checked, data.values["anchor"])
    assert result["pilot_metadata"] == wanted
    assert result["semantic_pilot_sha256"] == wanted["semantic_run_sha256"]
    assert result["calibration_sandbox_id"] == "sb-calibration"


@pytest.mark.parametrize("change", ["active", "unreconciled", "wrong_sandbox", "wrong_volume", "wrong_anchor", "wrong_model", "bad_validation", "source_drift", "wrong_calibration"])
def test_readiness_rejects_unsafe_evidence(readiness_files, change):
    data = readiness_files
    run = data.values["intake"]["calibration_01"]
    record = data.values["ledger"]["reservations"][data.identity]
    if change == "active": run["status"] = "running_calibration"
    elif change == "unreconciled": record["status"] = "launched"
    elif change == "wrong_sandbox": run["sandbox_id"] = "sb-other"
    elif change == "wrong_volume": run["results_volume"] = "other-volume"
    elif change == "wrong_anchor": data.values["anchor"]["protocol_sha256"] = "e" * 64
    elif change == "wrong_model": data.checked["model_revision"] = "e" * 40
    elif change == "bad_validation": data.checked["envelope_checksums_verified"] = False
    elif change == "source_drift": (data.root / "src/mixed_domain_pruning/lfm_scoring.py").write_text("changed")
    elif change == "wrong_calibration": run["configuration_sha256"] = "e" * 64
    data.save()
    with pytest.raises(ValueError): data.verify()


def test_cannot_replace_authoritative_budget_with_new_allowance(readiness_files):
    data = readiness_files
    data.values["intake"]["budget"]["authoritative_ledger"] = str(data.paths["ledger"].with_name("new-budget.json"))
    data.save()
    with pytest.raises(ValueError, match="authoritative"): data.verify()


def test_semantic_dedupe_survives_source_commit_changes():
    snapshot = {"reservations": {"a" * 64: {"config": {"stage": launcher.STAGE, "semantic_pilot_sha256": "b" * 64, "source_commit": "old"}}}}
    with pytest.raises(ValueError, match="already reserved"):
        launcher.verify_stage_admission(snapshot, "b" * 64, None)
    launcher.verify_stage_admission(snapshot, "b" * 64, "a" * 64)
    with pytest.raises(ValueError): launcher.verify_stage_admission(snapshot, "b" * 64, "c" * 64)


@pytest.fixture
def resume_data(readiness_files):
    data = readiness_files
    proof = data.verify()
    metadata = proof["pilot_metadata"]
    identity = "d" * 64
    snapshot = {"reservations": {identity: {"status": "complete", "resources_terminated": True,
        "config": {"stage": launcher.STAGE, "semantic_pilot_sha256": proof["semantic_pilot_sha256"],
                   "results_volume": launcher.VOLUME_NAME, "resume": None}}}}
    payloads = {"run_metadata.json": metadata,
        "status.json": {"kind": KIND, "semantic_run_sha256": metadata["semantic_run_sha256"],
                        "status": "stopped_deadline", "attempted_generations": 0, "terminal_pairs": 0}}
    class Volume:
        def listdir(self, path, recursive=False):
            return [SimpleNamespace(path=f"/{identity}/{name}", type=1, size=100) for name in payloads]
        def read_file(self, path):
            payload = payloads[Path(path).name]
            yield json.dumps({"schema_version": 1, "payload": payload, "payload_sha256": canonical_hash(payload)}).encode()
    def verify(): return launcher.verify_resume(Volume(), identity, proof, snapshot, data.values["manifest"])
    def add_attempt():
        item = data.values["manifest"]["items"][0]
        prompt = {"item_id": item["item_id"], "user_prompt": item["user_prompt"], "input_token_ids": [1], "input_tokens_sha256": token_hash([1])}
        mask, generation = {"mask_sha256": "f" * 64}, {"do_sample": False}
        key = item["item_id"] + "::unpruned"
        record = {"pair_id": key, "item_id": item["item_id"], "item": item, "domain": item["domain"],
                  "prompt": prompt, "mask_sha256": mask["mask_sha256"], "generation_config": generation,
                  "condition": "unpruned", "state": "inflight",
                  "identity": response_identity(metadata, item, prompt, mask, generation)}
        payloads.update({"prompts.json": {"prompts": {item["item_id"]: prompt}}, "masks.json": {"conditions": {"unpruned": mask}},
            "model_config.json": {"pilot_generation_config": generation}, "runtime_gpu.json": {},
            "records.json": {"schema_version": 1, "kind": KIND, "semantic_run_sha256": metadata["semantic_run_sha256"],
                             "maximum_generations": 32, "records": {key: record}, "invocations": []}})
        return record
    return SimpleNamespace(payloads=payloads, snapshot=snapshot, identity=identity, proof=proof, verify=verify, add_attempt=add_attempt)


def test_explicit_zero_progress_recovery_is_allowed(resume_data):
    result = resume_data.verify()
    assert result["attempted_generations"] == 0 and result["retry_inflight_generations"] is False


def test_inflight_attempt_is_spent_and_never_automatically_retried(resume_data):
    record = resume_data.add_attempt()
    result = resume_data.verify()
    assert result["attempted_generations"] == 1 and result["inflight"] == [record["pair_id"]]
    assert result["retry_inflight_generations"] is False


def test_finished_response_and_equal_mask_alias_preserved_on_resume(resume_data):
    record = resume_data.add_attempt()
    record.update(state="finished", result={"generated_token_ids": [10], "generated_tokens_sha256": token_hash([10]),
        "raw_text": "reason</think>#### 18", "finish_reason": "eos", "elapsed_seconds": 1.5, "generated_code_executed": False})
    alias = copy.deepcopy(record)
    alias.update(pair_id=record["item_id"] + "::reap", condition="reap", state="alias", alias_of=record["pair_id"])
    del alias["result"]
    resume_data.payloads["records.json"]["records"][alias["pair_id"]] = alias
    resume_data.payloads["masks.json"]["conditions"]["reap"] = {"mask_sha256": record["mask_sha256"]}
    result = resume_data.verify()
    assert result["attempted_generations"] == 1 and result["terminal_pairs"] == 2 and result["aliases"] == 1


def test_all_pairs_attempted_requires_offline_finalization(resume_data, monkeypatch):
    resume_data.add_attempt()
    document = resume_data.payloads["records.json"]
    document["records"] = {str(i): {} for i in range(32)}
    # Exercise admission independently of the already separately tested strict
    # record validator: no further model load is useful when all pairs exist.
    monkeypatch.setattr(launcher, "validate_record_document", lambda *args: {
        "attempted_generations": 32, "terminal_pairs": 31, "aliases": 0, "inflight": ["31"]})
    with pytest.raises(ValueError, match="finalize interrupted status offline"): resume_data.verify()


def test_remote_checksum_corruption_is_rejected():
    volume = SimpleNamespace(read_file=lambda path: iter([json.dumps({"schema_version": 1, "payload": {}, "payload_sha256": "0" * 64}).encode()]))
    with pytest.raises(ValueError, match="checksum"): launcher._read_envelope(volume, "/a/records.json")


def test_file_hashes_cover_runner_transitive_dependencies_and_frozen_manifest():
    required = {"scripts/lfm_protocol_pilot.py", "scripts/lfm_mixed_calibration.py", "scripts/lfm_bounded_canary.py",
                "configs/lfm_protocol_pilot_manifest.json", "src/mixed_domain_pruning/pilot_records.py",
                "src/mixed_domain_pruning/pilot_protocol.py", "src/mixed_domain_pruning/calibration_validation.py"}
    assert required <= set(launcher.FILES) and len(launcher.FILES) == len(set(launcher.FILES))


@pytest.mark.parametrize("change", ["progress_no_records", "complete", "terminal_summary", "metadata", "active", "unknown_file", "status_ahead", "missing_masks", "foreign_item", "wrong_identity"])
def test_resume_fail_closed(resume_data, change):
    data = resume_data
    if change == "progress_no_records": data.payloads["status.json"]["attempted_generations"] = 1
    elif change == "complete": data.payloads["status.json"]["status"] = "complete"
    elif change == "terminal_summary": data.payloads["summary.json"] = {**data.payloads["status.json"], "all_pairs_terminal": True}
    elif change == "metadata": data.payloads["run_metadata.json"] = {"bad": True}
    elif change == "active": data.snapshot["reservations"][data.identity]["status"] = "launched"
    elif change == "unknown_file": data.payloads["unexpected.json"] = {}
    else:
        record = data.add_attempt()
        if change == "status_ahead": data.payloads["status.json"]["attempted_generations"] = 2
        elif change == "missing_masks": del data.payloads["masks.json"]
        elif change == "foreign_item": record["item_id"] = "other"
        elif change == "wrong_identity": data.payloads["masks.json"]["conditions"]["unpruned"]["mask_sha256"] = "a" * 64
    with pytest.raises(ValueError): data.verify()


@pytest.mark.parametrize("dirty,remote", [(True, "abc"), (False, "other")])
def test_uncommitted_or_unpushed_sources_cannot_launch(monkeypatch, dirty, remote):
    def output(args, **kwargs):
        if args[1] == "status": return " M modified" if dirty else ""
        if args[1] == "symbolic-ref": return "mixed-domain-experiment"
        if args[1] == "rev-parse": return "abc"
        return remote + "\trefs/heads/mixed-domain-experiment"
    monkeypatch.setattr(launcher.subprocess, "check_output", output)
    with pytest.raises(RuntimeError): launcher.assert_clean_pushed()


@pytest.fixture
def fake_launch(monkeypatch):
    calls = []
    proof = {"semantic_pilot_sha256": "b" * 64, "calibration_volume": "calibration-existing", "calibration_subdirectory": "c" * 64}
    app = SimpleNamespace(app_id="ap-pilot", get_dashboard_url=lambda: "https://modal.com/id/ap-pilot")
    class Image:
        def add_local_file(self, *args, **kwargs):
            assert kwargs == {"copy": False}
            return self
    class Volume:
        def __init__(self, name): self.name = name
        def hydrate(self): calls.append(("hydrate", self.name))
        def with_mount_options(self, **kwargs):
            assert kwargs == {"read_only": True}
            calls.append(("readonly", self.name))
            return "server-readonly-mount"
    class Ledger:
        def __init__(self, *args): pass
        def snapshot(self): return {"reservations": {}}
        def reserve(self, config, quote, **kwargs):
            calls.append(("reserve", kwargs))
            return "d" * 64
        def record_launch(self, identity, **kwargs): calls.append(("record", kwargs))
    def volume(name, **kwargs):
        calls.append(("volume", {"name": name, **kwargs}))
        return Volume(name)
    def create(*args, **kwargs):
        calls.append(("create", {"entry": args[2], **kwargs}))
        return SimpleNamespace(object_id="sb-pilot")
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(Image=SimpleNamespace(from_id=lambda *args: Image()),
        App=SimpleNamespace(lookup=lambda *args, **kwargs: app), Volume=SimpleNamespace(from_name=volume), Sandbox=SimpleNamespace(create=create)))
    monkeypatch.setattr(sys, "argv", ["launch", "--launch"])
    monkeypatch.setattr(launcher, "verify_readiness", lambda *args: proof)
    monkeypatch.setattr(launcher, "run_config", lambda *args: {"stage": launcher.STAGE})
    monkeypatch.setattr(launcher, "assert_clean_pushed", lambda: calls.append(("clean_pushed", {})))
    monkeypatch.setattr(launcher.subprocess, "run", lambda *args, **kwargs: calls.append(("tests", {})))
    monkeypatch.setattr(launcher, "command_json", lambda args: [] if "container" in args else launcher.VERIFIED_RATES)
    monkeypatch.setattr(launcher, "BudgetLedger", Ledger)
    monkeypatch.setattr(launcher.time, "time", lambda: 10000)
    return calls, app


def test_one_reserved_bounded_sandbox_readonly_calibration_and_public_app_id(fake_launch, capsys):
    calls, app = fake_launch
    assert not hasattr(app, "object_id")
    launcher.main()
    created = dict(calls)["create"]
    assert created["timeout"] == 5400 and created["cpu"] == (4, 4) and created["memory"] == (65536, 98304)
    assert created["gpu"] == "A100-80GB" and created["volumes"]["/calibration"] == "server-readonly-mount"
    assert "--deadline-epoch 15280" in created["entry"]
    names = [name for name, _ in calls]
    assert names.index("reserve") < names.index("create") < names.index("record")
    volumes = [value for name, value in calls if name == "volume"]
    assert volumes[0] == {"name": "calibration-existing", "create_if_missing": False, "version": 2}
    assert volumes[1] == {"name": launcher.VOLUME_NAME, "create_if_missing": True, "version": 2}
    assert dict(calls)["record"] == {"app_id": "ap-pilot", "call_id": "sb-pilot"}
    result = json.loads(capsys.readouterr().out)
    assert result["generated_code_execution"] is False and result["maximum_generation_attempts"] == 32


def test_missing_public_app_id_prevents_sandbox(fake_launch):
    calls, app = fake_launch
    app.app_id = None
    with pytest.raises(RuntimeError, match="public app_id"): launcher.main()
    assert "create" not in [name for name, _ in calls]


def test_active_containers_prevent_reservation_or_launch(fake_launch, monkeypatch):
    calls, _ = fake_launch
    monkeypatch.setattr(launcher, "command_json", lambda args: [{"id": "healthy-calibration"}])
    with pytest.raises(RuntimeError, match="Active containers"): launcher.main()
    assert not {"reserve", "create"} & {name for name, _ in calls}


def test_default_dryrun_creates_nothing(fake_launch, monkeypatch, capsys):
    calls, _ = fake_launch
    monkeypatch.setattr(sys, "argv", ["launch"])
    launcher.main()
    assert calls == []
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "dry_run" and result["cloud_resources_created"] is False


def test_active_calibration_readiness_blocker_is_explicit_offline(fake_launch, monkeypatch, capsys):
    calls, _ = fake_launch
    monkeypatch.setattr(sys, "argv", ["launch"])
    def blocked(*args): raise ValueError("Full calibration is still running")
    monkeypatch.setattr(launcher, "verify_readiness", blocked)
    launcher.main()
    assert calls == []
    result = json.loads(capsys.readouterr().out)
    assert result["gates_ready"] is False and "still running" in result["blocker"]
