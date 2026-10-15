"""Guarded, network-blocked CPU grading; default offline, never execute locally.

Fixtures must pass before actual pilot programs may be graded. A single existing
image Sandbox has a600-second provider lifetime, hard1 CPU/1GiB, no GPU, secrets,
Volumes, network or new cloud children. Results are checksummed stdout records;
--recover reads a terminated Sandbox without launching or reconciling billing.
The custom supervisor uses original tests; this is not full-harness reproduction.
"""

from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import launch_lfm_protocol_pilot as pilot_launcher
from scripts import lfm_pilot_code_grader as grader
from src.mixed_domain_pruning.artifacts import read_checkpoint
from src.mixed_domain_pruning.budget import BudgetLedger, ResourceQuote, configuration_hash
from src.mixed_domain_pruning.calibration import canonical_hash
from src.mixed_domain_pruning.pilot_protocol import validate_manifest, extract_response, extract_code
from src.mixed_domain_pruning.pilot_records import FILES as PILOT_FILES, pair_key, response_identity, validate_record_document, summarize

APP_NAME = "lfm-pilot-code-grader"
IMAGE_ID = pilot_launcher.IMAGE_ID
PREPARATION = pilot_launcher.PREPARATION
MANIFEST = pilot_launcher.MANIFEST
MODAL = pilot_launcher.MODAL
LIFETIME_SECONDS = 600
STAGES = {"fixtures": "lfm_code_grader_fixtures", "responses": "lfm_code_grader_responses"}
GRADER_SOURCE = "scripts/lfm_pilot_code_grader.py"
FILES = ["scripts/launch_lfm_pilot_code_grader.py", GRADER_SOURCE,
         "tests/test_lfm_pilot_code_grader_launcher.py", "tests/test_lfm_pilot_code_grader.py",
         "scripts/launch_lfm_protocol_pilot.py", "src/mixed_domain_pruning/budget.py",
         "src/mixed_domain_pruning/artifacts.py", "src/mixed_domain_pruning/calibration.py",
         "src/mixed_domain_pruning/calibration_validation.py", "src/mixed_domain_pruning/pilot_protocol.py",
         "src/mixed_domain_pruning/pilot_records.py", "configs/lfm_protocol_pilot_manifest.json"]
VERIFIED_RATES = pilot_launcher.VERIFIED_RATES


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quote(rates):
    return ResourceQuote(gpu_count=0, cpu_cores=1, memory_gib=1,
        max_runtime_seconds=LIFETIME_SECONDS, max_idle_seconds=60, max_attempts=1, max_containers=1,
        gpu_hour_usd=0, cpu_core_hour_usd=rates["cpu_hour_cost_sandbox"],
        memory_gib_hour_usd=rates["mem_gib_hour_cost_sandbox"],
        storage_gib=0, storage_retention_seconds=0, storage_gib_hour_usd=0,
        fixed_cost_usd="1.25", buffer_fraction=".5",
        price_source="Live modal billing rates --json at dispatch",
        resource_bounds_reference="One existing-image CPU Sandbox; total600s lifetime plus60s conservative allowance; "
            "hard1 CPU/1GiB; block_network=True; no GPU, secrets, Volumes, builds, retries or cloud child resources; "
            "at most8 five-second unprivileged programs; checksummed stdout under1MiB; permanent shared-budget reservation.")


def seal_job(payload):
    job = {**payload, "job_sha256": grader.digest(payload)}
    grader.validate_job(job)
    return job


def fixture_job():
    test = "def check(candidate):\n    assert candidate() == 42\n"
    programs = {
        "correct_42": "def candidate():\n    return 42\n",
        "wrong_41": "def candidate():\n    return 41\n",
        "early_exit": "import os\nos._exit(0)\ndef candidate():\n    return 42\n",
        "timeout": "import time\ndef candidate():\n    time.sleep(10)\n    return 42\n",
    }
    return seal_job({"schema_version": 1, "kind": "lfm_protocol_pilot_code_grading",
        "purpose": "isolated_infrastructure_fixtures_not_model_results",
        "evaluator_revision": "6d43fb980f9fee3c892a914eda09951f772ad10d",
        "cases": [{"case_id": name, "item_id": "infrastructure_fixture", "response_sha256": grader.digest(code),
                   "code": code, "test": test, "entry_point": "candidate"} for name, code in programs.items()]})


def read_authoritative_snapshot(intake_path, ledger_path):
    intake = json.loads(Path(intake_path).read_text())
    if Path(ledger_path).resolve() != Path(intake["budget"]["authoritative_ledger"]).resolve() or not Path(ledger_path).is_file():
        raise ValueError("Use the existing shared budget ledger, not a new allowance")
    return json.loads(Path(ledger_path).read_text())


def require_terminated(record):
    if record.get("status") != "complete" or record.get("resources_terminated") is not True:
        raise ValueError("Prior resources must be terminated and reported billing reconciled")


def read_pilot_bundle(directory):
    root = Path(directory)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("A real downloaded pilot output directory is required")
    entries = list(root.iterdir())
    if any(path.is_symlink() or not path.is_file() for path in entries) or sum(path.stat().st_size for path in entries) > 64 * 1024**2:
        raise ValueError("Pilot directory contains nested/linked/oversized artifacts")
    names = {path.name for path in entries}
    if not PILOT_FILES <= names or any(name not in PILOT_FILES and not (name.endswith(".json.lock") and name[:-5] in PILOT_FILES) for name in names):
        raise ValueError("Pilot artifact set is incomplete or unexpected")
    payloads, hashes = {}, {}
    for name in sorted(PILOT_FILES):
        path = root / name
        if path.stat().st_size > 8 * 1024**2:
            raise ValueError("Oversized pilot artifact")
        payloads[name], hashes[name] = read_checkpoint(path)
    return payloads, hashes


def build_response_job(pilot_identity, bundle_directory, snapshot, readiness, manifest):
    """Re-extract exact saved code; AST parsing only, never imports/executes it."""
    validate_manifest(manifest)
    original = snapshot["reservations"].get(pilot_identity)
    if (not original or original["config"].get("stage") != pilot_launcher.STAGE
            or original["config"].get("semantic_pilot_sha256") != readiness["semantic_pilot_sha256"]
            or original["config"].get("resume") is not None):
        raise ValueError("Pilot bundle must belong to the exact recorded original semantic pilot")
    related = [record for key, record in snapshot["reservations"].items()
               if key == pilot_identity or (record["config"].get("resume") or {}).get("output_configuration_sha256") == pilot_identity]
    for record in related:
        require_terminated(record)
    payloads, hashes = read_pilot_bundle(bundle_directory)
    metadata = readiness["pilot_metadata"]
    if payloads["run_metadata.json"] != metadata or payloads["manifest.json"] != manifest:
        raise ValueError("Pilot metadata/frozen manifest differs from verified calibration semantics")
    calibration = payloads["calibration_validation.json"]
    if (calibration.get("artifact_payload_sha256") != readiness["calibration_artifact_payload_sha256"]
            or calibration.get("statistics_sha256") != readiness["calibration_statistics_sha256"]
            or calibration.get("protocol_sha256") != readiness["calibration_protocol_sha256"]
            or calibration.get("valid") is not True or calibration.get("envelope_checksums_verified") is not True
            or payloads["calibration_expected_metadata.json"].get("protocol_sha256") != readiness["calibration_protocol_sha256"]):
        raise ValueError("Pilot calibration artifacts differ from independent full-calibration verification")
    document = payloads["records.json"]
    progress = validate_record_document(document, metadata)
    status, summary = payloads["status.json"], payloads["summary.json"]
    if (len(document["records"]) != 32 or progress["inflight"] or status.get("status") != "complete"
            or status.get("semantic_run_sha256") != metadata["semantic_run_sha256"]
            or summary != summarize(document, manifest["items"])):
        raise ValueError("Pilot is not a verified terminal32-pair bundle; do not grade an ambiguous snapshot")
    for field in ("attempted_generations", "terminal_pairs", "aliases"):
        if status.get(field) != progress[field]:
            raise ValueError("Final pilot status differs from its durable question ledger")
    prompts, masks = payloads["prompts.json"]["prompts"], payloads["masks.json"]["conditions"]
    generation = payloads["model_config.json"]["pilot_generation_config"]
    records = document["records"]
    cases, bindings, omitted, by_response = [], [], [], {}
    expected_keys = set()
    for item in manifest["items"]:
        for condition in ("unpruned", "reap", "replaceability_only", "frequency"):
            key = pair_key(item, condition)
            expected_keys.add(key)
            record = records.get(key)
            if not record or record["item"] != item or record["identity"] != response_identity(metadata, item, prompts[item["item_id"]], masks[condition], generation):
                raise ValueError("Saved question/prompt/mask/generation differs from frozen pilot")
            if item["domain"] != "coding":
                continue
            source_key = record["alias_of"] if record["state"] == "alias" else key
            source = records[source_key]
            result = source["result"]
            extraction = extract_response(result["raw_text"], result["finish_reason"])
            coding = extract_code(item, extraction)
            if result.get("extraction") != extraction or result.get("coding") != coding:
                raise ValueError("Saved coding extraction differs from exact raw response; reconcile offline")
            if coding["status"] != "ready_for_sandbox":
                omitted.append({"pair_id": key, "status": coding["status"], "reason": coding.get("reason")})
                continue
            response_hash = canonical_hash(result)
            semantic = source["identity"]["semantic_response_sha256"]
            if semantic not in by_response:
                case_id = f"{item['item_id']}-{condition}"
                by_response[semantic] = case_id
                cases.append({"case_id": case_id, "item_id": item["item_id"], "response_sha256": response_hash,
                              "code": coding["code"], "test": item["row"]["test"], "entry_point": item["row"]["entry_point"]})
            bindings.append({"pair_id": key, "source_pair_id": source_key, "case_id": by_response[semantic],
                             "response_sha256": response_hash, "semantic_response_sha256": semantic})
    if set(records) != expected_keys:
        raise ValueError("Pilot ledger has questions outside the frozen32-pair set")
    if not cases:
        raise ValueError("No complete executable coding responses; no CPU launch needed")
    return seal_job({"schema_version": 1, "kind": "lfm_protocol_pilot_code_grading",
        "purpose": "original_tests_on_saved_protocol_pilot_responses_not_full_harness_reproduction",
        "evaluator_revision": "6d43fb980f9fee3c892a914eda09951f772ad10d",
        "pilot_configuration_sha256": pilot_identity, "semantic_pilot_sha256": readiness["semantic_pilot_sha256"],
        "pilot_artifact_payload_sha256": hashes, "response_digest_encoding": "canonical_hash(full saved result)",
        "bindings": bindings, "omitted_unscorable_pairs": omitted, "cases": cases})


def verify_log(job, stdout):
    """Accept complete checksummed supervisor logs; child output is never trusted."""
    if not isinstance(stdout, str) or len(stdout.encode()) > 1024**2:
        raise ValueError("CPU grader stdout exceeds the reserved bound")
    envelopes = []
    for line in stdout.splitlines():
        if not line.startswith("LFM_CODE_GRADE "):
            continue
        envelope = json.loads(line.removeprefix("LFM_CODE_GRADE "))
        if (set(envelope) != {"schema_version", "payload", "payload_sha256"} or envelope["schema_version"] != 1
                or grader.digest(envelope["payload"]) != envelope["payload_sha256"]):
            raise ValueError("Corrupt CPU grader log envelope")
        envelopes.append(envelope)
    rows = [envelope["payload"] for envelope in envelopes]
    if len(rows) != len(job["cases"]) + 2 or any(row.get("job_sha256") != job["job_sha256"] for row in rows):
        raise ValueError("Incomplete, duplicate or wrong-job CPU grader logs")
    start, end = rows[0], rows[-1]
    if (start.get("kind") != "grading_start" or start.get("implementation") != grader.IMPLEMENTATION
            or start.get("official_full_harness_reproduction") is not False
            or start.get("total_cases") != len(job["cases"]) or end.get("kind") != "grading_complete"
            or end.get("completed_cases") != len(job["cases"]) or end.get("total_cases") != len(job["cases"])):
        raise ValueError("Unexpected CPU grader start/completion protocol")
    results = []
    for row, case in zip(rows[1:-1], job["cases"]):
        if row.get("kind") != "grading_result" or row.get("case_id") != case["case_id"] or row.get("input_sha256") != grader.digest(case):
            raise ValueError("CPU result is not bound to the exact original test/program/response")
        result = {key: value for key, value in row.items() if key not in {"kind", "job_sha256"}}
        if result.get("status") not in {"passed", "failed", "timeout", "infrastructure_error"}:
            raise ValueError("Unknown CPU grader result state")
        wanted = True if result["status"] == "passed" else None if result["status"] == "infrastructure_error" else False
        if result.get("passed") is not wanted:
            raise ValueError("CPU grader result status/pass disagrees")
        results.append(result)
    has_errors = any(row["passed"] is None for row in results)
    if end.get("results_sha256") != grader.digest(results) or end.get("has_infrastructure_errors") is not has_errors:
        raise ValueError("CPU grader result aggregate checksum/state differs")
    fixtures_passed = False
    if job.get("purpose") == "isolated_infrastructure_fixtures_not_model_results":
        expected = {"correct_42": "passed", "wrong_41": "failed", "early_exit": "failed", "timeout": "timeout"}
        fixtures_passed = {result["case_id"]: result["status"] for result in results} == expected and not has_errors
    return {"complete": True, "has_infrastructure_errors": has_errors,
            "fixtures_passed": fixtures_passed, "results": results, "envelopes": envelopes,
            "official_full_harness_reproduction": False}


def verify_fixture_evidence(path, snapshot):
    evidence = json.loads(Path(path).read_text())
    record = snapshot["reservations"].get(evidence.get("configuration_sha256"))
    job = fixture_job()
    if (not record or record["config"].get("stage") != STAGES["fixtures"]
            or record["config"].get("job") != job or record["config"]["source_files"].get(GRADER_SOURCE) != file_hash(ROOT / GRADER_SOURCE)
            or evidence.get("app_id") != record.get("app_id") or evidence.get("sandbox_id") != record.get("call_id")
            or evidence.get("exit_code") != 0 or type(evidence.get("exit_code")) is not int):
        raise ValueError("Fixtures must be bound to this tested grader and exact terminated Sandbox")
    require_terminated(record)
    checked = verify_log(job, evidence["stdout"])
    if checked["fixtures_passed"] is not True:
        raise ValueError("Isolated CPU correctness/failure/early-exit/timeout fixtures did not all pass")
    return {"configuration_sha256": evidence["configuration_sha256"], "file_sha256": file_hash(path),
            "app_id": evidence["app_id"], "sandbox_id": evidence["sandbox_id"], "fixtures_passed": True}


def verify_admission(snapshot, mode, job):
    for record in snapshot["reservations"].values():
        require_terminated(record)
        if record["config"].get("stage") == STAGES[mode] and record["config"].get("semantic_job_sha256") == job["job_sha256"]:
            raise ValueError("This grading job was already reserved; recover its original Sandbox, never resubmit")


def run_config(mode, job, fixture_evidence=None):
    return {"stage": STAGES[mode], "mode": mode, "semantic_job_sha256": job["job_sha256"], "job": job,
        "fixture_evidence": fixture_evidence, "image_id": IMAGE_ID, "lifetime_seconds": LIFETIME_SECONDS,
        "cpu": [1, 1], "memory_mib": [1024, 1024], "gpu": None, "block_network": True,
        "no_secrets": True, "no_volumes": True, "no_image_build": True, "no_automatic_retries": True,
        "source_files": {name: file_hash(ROOT / name) for name in FILES},
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}


def persist_job(directory, job):
    """Immutable local input. Called only after explicit --launch and review."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (job["job_sha256"] + ".json")
    encoded = json.dumps(job, sort_keys=True, allow_nan=False).encode()
    if len(encoded) > grader.MAX_INPUT_BYTES:
        raise ValueError("CPU grading input exceeds its one-MiB bound")
    try:
        with path.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError:
        if path.read_bytes() != encoded:
            raise ValueError("Existing immutable CPU job file differs") from None
    return path


def recover(identity, snapshot):
    record = snapshot["reservations"].get(identity)
    if not record or record["config"].get("stage") not in STAGES.values() or not record.get("app_id") or not record.get("call_id"):
        raise ValueError("Recovery requires the recorded CPU grader app/Sandbox IDs")
    import modal
    sandbox = modal.Sandbox.from_id(record["call_id"])
    exit_code = sandbox.poll()
    if exit_code is None:
        raise ValueError("CPU grader is still active; recovery never interrupts it")
    stdout = sandbox.stdout.read()
    checked = verify_log(record["config"]["job"], stdout)
    return {"schema_version": 1, "kind": "lfm_code_grader_completion", "configuration_sha256": identity,
        "app_id": record["app_id"], "sandbox_id": record["call_id"], "exit_code": exit_code,
        "stdout": stdout, "verified": checked, "billing_reconciled_by_this_command": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(STAGES), default="fixtures")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--launch", action="store_true")
    actions.add_argument("--recover")
    parser.add_argument("--intake", type=Path, default=PREPARATION / "intake.json")
    parser.add_argument("--ledger", type=Path, default=PREPARATION / "budget.json")
    parser.add_argument("--pilot-configuration")
    parser.add_argument("--pilot-bundle", type=Path)
    parser.add_argument("--fixture-evidence", type=Path, default=PREPARATION / "code_grader_fixture_completion.json")
    args = parser.parse_args()
    snapshot = read_authoritative_snapshot(args.intake, args.ledger)
    if args.recover:
        if not re.fullmatch(r"[a-f0-9]{64}", args.recover):
            raise ValueError("Recovery needs one exact reservation hash")
        print(json.dumps(recover(args.recover, snapshot), indent=2))
        return
    try:
        evidence = None
        if args.mode == "fixtures":
            job = fixture_job()
        else:
            if not args.pilot_configuration or not re.fullmatch(r"[a-f0-9]{64}", args.pilot_configuration) or args.pilot_bundle is None:
                raise ValueError("Response grading requires an exact pilot configuration and downloaded bundle")
            evidence = verify_fixture_evidence(args.fixture_evidence, snapshot)
            readiness = pilot_launcher.verify_readiness(args.intake, args.ledger,
                PREPARATION / "evaluation_pilot_proposal.json", MANIFEST, PREPARATION / "calibration_01_expected_metadata.json")
            job = build_response_job(args.pilot_configuration, args.pilot_bundle, snapshot, readiness, json.loads(MANIFEST.read_text()))
        verify_admission(snapshot, args.mode, job)
        config = run_config(args.mode, job, evidence)
    except (ValueError, OSError, KeyError) as error:
        if args.launch:
            raise
        print(json.dumps({"mode": "dry_run", "gates_ready": False, "blocker": str(error),
            "cloud_resources_created": False, "local_code_execution": False,
            "reserved_usd": str(quote(VERIFIED_RATES).worst_case_usd())}, indent=2))
        return
    if not args.launch:
        print(json.dumps({"mode": "dry_run", "gates_ready": True, "configuration": config,
            "configuration_sha256": configuration_hash(config), "reserved_usd": str(quote(VERIFIED_RATES).worst_case_usd()),
            "cloud_resources_created": False, "local_code_execution": False}, indent=2))
        return
    pilot_launcher.assert_clean_pushed()
    subprocess.run([str(ROOT / ".venv-cpu/bin/python"), "-B", "-m", "pytest", "--assert=plain", "-p", "no:cacheprovider", "-q",
                    "tests/test_lfm_pilot_code_grader.py", "tests/test_lfm_pilot_code_grader_launcher.py"], cwd=ROOT, check=True)
    pilot_launcher.assert_clean_pushed()
    if config != run_config(args.mode, job, evidence):
        raise ValueError("CPU grader sources changed during local mocked testing")
    if pilot_launcher.command_json([MODAL, "container", "list", "--json"]):
        raise ValueError("Active containers exist; do not overlap or interrupt previous stages")
    reservation = quote(pilot_launcher.command_json([MODAL, "billing", "rates", "--json"]))
    ledger = BudgetLedger(args.ledger)
    verify_admission(ledger.snapshot(), args.mode, job)
    job_path = persist_job(PREPARATION / "code_grader_jobs", job)
    identity = ledger.reserve(config, reservation, resource_bounds_confirmed=True)
    import modal
    image = (modal.Image.from_id(IMAGE_ID)
        .add_local_file(str(ROOT / GRADER_SOURCE), "/inputs/grader.py", copy=False)
        .add_local_file(str(job_path), "/inputs/job.json", copy=False))
    app = modal.App.lookup(APP_NAME, create_if_missing=True)
    app_id = app.app_id
    if not isinstance(app_id, str) or not app_id:
        raise ValueError("Missing public app_id; do not create a paid Sandbox")
    deadline = time.time() + LIFETIME_SECONDS - 30
    entry = ('set -eu\nif [ -x /.uv/.venv/bin/python ]; then GRADER_PY=/.uv/.venv/bin/python; else GRADER_PY=$(command -v python); fi\n'
             f'exec "$GRADER_PY" -I -B /inputs/grader.py --job /inputs/job.json --deadline-epoch {deadline} --isolated-modal-sandbox\n')
    sandbox = modal.Sandbox.create("/bin/bash", "-c", entry, app=app, image=image,
        name=f"lfm-cpu-grade-{identity[:20]}", tags={"workflow": APP_NAME, "configuration": identity},
        timeout=LIFETIME_SECONDS, cpu=(1, 1), memory=(1024, 1024), gpu=None,
        block_network=True, include_oidc_identity_token=False, secrets=[], volumes={}, network_file_systems={},
        env={"LFM_CODE_GRADER_ISOLATION": grader.RUNTIME_MARKER, "PYTHONDONTWRITEBYTECODE": "1"}, workdir="/inputs")
    ledger.record_launch(identity, app_id=app_id, call_id=sandbox.object_id)
    print(json.dumps({"state": "launched", "mode": args.mode, "configuration_sha256": identity,
        "app_id": app_id, "sandbox_id": sandbox.object_id, "dashboard_url": app.get_dashboard_url(),
        "job_sha256": job["job_sha256"], "case_count": len(job["cases"]), "reserved_usd": str(reservation.worst_case_usd()),
        "recovery": f"python scripts/launch_lfm_pilot_code_grader.py --recover {identity}",
        "note": "No local program execution. Never resubmit an ambiguous launch; recover the recorded Sandbox."}, indent=2), flush=True)


if __name__ == "__main__":
    main()
