"""Guarded 32-generation protocol pilot; no benchmark-quality or code execution.

Default is an offline readiness/quote report. --launch requires the completed,
independently verified and reconciled full calibration, frozen eight-item pilot
manifest, tests, a clean PUSHED checkout, live-state checks and a new permanent
reservation in the shared USD200 ledger. One90-minute Sandbox, no image build,
no automatic retries. Calibration is mounted server-side READ ONLY. Generated
programs are saved as text and are never executed by this launcher or GPU job.
"""

from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.mixed_domain_pruning.budget import BudgetLedger, ResourceQuote, configuration_hash
from src.mixed_domain_pruning.calibration import canonical_hash
from src.mixed_domain_pruning.calibration_validation import validate_calibration_bundle
from src.mixed_domain_pruning.pilot_records import (
    FILES as PILOT_FILES, KIND, protocol_metadata, validate_record_document, response_identity, pair_key,
)

STAGE = "lfm_32_generation_protocol_pilot"
APP_NAME, VOLUME_NAME = "lfm-protocol-pilot", "lfm-protocol-pilot-results-v2"
IMAGE_ID = "im-kkPBL08aPkFveTcQeaBiHv"
LIFETIME_SECONDS = 5400
MODAL = "/Users/tausifiqbal/Library/Python/3.13/bin/modal"
PREPARATION = ROOT.parent / "experiment_preparation/abderrouf_handoff_2026-10-15"
MANIFEST = ROOT / "configs/lfm_protocol_pilot_manifest.json"
REMOTE_ANCHOR = "/experiment/calibration_01_expected_metadata.json"
FILES = [
    "scripts/launch_lfm_protocol_pilot.py", "scripts/lfm_protocol_pilot.py",
    "scripts/lfm_bounded_canary.py", "scripts/lfm_mixed_calibration.py", "configs/lfm_protocol_pilot_manifest.json",
    "src/mixed_domain_pruning/__init__.py", "src/mixed_domain_pruning/budget.py",
    "src/mixed_domain_pruning/artifacts.py", "src/mixed_domain_pruning/calibration.py",
    "src/mixed_domain_pruning/calibration_validation.py", "src/mixed_domain_pruning/lfm_scoring.py",
    "src/mixed_domain_pruning/pilot_protocol.py", "src/mixed_domain_pruning/pilot_records.py",
    "tests/test_lfm_protocol_pilot_launcher.py", "tests/test_lfm_protocol_pilot.py",
    "tests/test_pilot_protocol.py", "tests/test_pilot_records.py", "tests/test_lfm_scoring.py",
    "tests/test_calibration_validation.py", "tests/test_mixed_artifacts.py", "tests/test_mixed_budget.py",
]
VERIFIED_RATES = {
    "gpu_hour_cost_a100_80gb": "2.50000", "cpu_hour_cost_sandbox": "0.141900",
    "mem_gib_hour_cost_sandbox": "0.024000", "volume_storage_gib_month_cost": "0.09000",
}


def quote(rates):
    return ResourceQuote(gpu_count=1, cpu_cores=4, memory_gib=96,
        max_runtime_seconds=LIFETIME_SECONDS, max_idle_seconds=60, max_attempts=1, max_containers=1,
        gpu_hour_usd=rates["gpu_hour_cost_a100_80gb"], cpu_core_hour_usd=rates["cpu_hour_cost_sandbox"],
        memory_gib_hour_usd=rates["mem_gib_hour_cost_sandbox"],
        storage_gib="0.1", storage_retention_seconds=31 * 86400,
        storage_gib_hour_usd=Decimal(rates["volume_storage_gib_month_cost"]) / Decimal(28 * 24),
        fixed_cost_usd="2", buffer_fraction="0.5",
        price_source="modal billing rates --json, rechecked at dispatch",
        resource_bounds_reference=("One existing-image Sandbox lifetime5400s, A10080GB, hardCPU4/memory96GiB, "
            "no image build, no children/retries, atmost32 generation attempts; no generated code execution. "
            "Calibration volume mountedread-only; modelcache ephemeral. New output volume bounded0.1GiB "
            "and consolidated/removed within31days. Permanent reservation in sharedUSD200 allowance."))


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def command_json(args):
    return json.loads(subprocess.check_output(args, text=True))


def normalize_resume(value):
    if value is None:
        return None
    match = re.fullmatch(r"(?:/results/)?([0-9a-f]{64})/?", value)
    if match is None:
        raise ValueError("Resume must identify one full configuration hash or /results/<hash>")
    return match.group(1)


def verify_readiness(intake_path, ledger_path, proposal_path, manifest_path, anchor_path):
    """Local immutable evidence only. Active calibration always fails this gate."""
    from src.mixed_domain_pruning.pilot_protocol import validate_manifest
    manifest = json.loads(Path(manifest_path).read_text())
    validate_manifest(manifest)
    proposal = json.loads(Path(proposal_path).read_text())
    intake = json.loads(Path(intake_path).read_text())
    ledger_path = Path(ledger_path)
    if ledger_path.resolve() != Path(intake["budget"]["authoritative_ledger"]).resolve() or not ledger_path.is_file():
        raise ValueError("Use the existing authoritative ledger, never a fresh pilot allowance")
    calibration = intake["calibration_01"]
    if calibration.get("status") not in ("complete", "complete_verified") or type(calibration.get("exit_code")) is not int or calibration["exit_code"] != 0:
        raise ValueError("Full calibration is not yet verified complete and terminated")
    identity = calibration["configuration_sha256"]
    if manifest.get("calibration_configuration_sha256") != identity:
        raise ValueError("Frozen pilot manifest does not refer to this completed calibration")
    if proposal.get("calibration_configuration_sha256") != identity or proposal.get("maximum_generations") != 32:
        raise ValueError("Pilot proposal must refer to this calibration and cap generations at32")
    if proposal.get("conditions") != [
        {"strategy": "unpruned", "pruning_ratio": 0}, {"strategy": "reap", "pruning_ratio": 0.5},
        {"strategy": "replaceability_only", "pruning_ratio": 0.5}, {"strategy": "frequency", "pruning_ratio": 0.5}]:
        raise ValueError("Proposal changed beyond the four agreed pilot conditions")
    ledger = json.loads(ledger_path.read_text())
    record = ledger["reservations"].get(identity)
    if not record or record.get("status") != "complete" or record.get("resources_terminated") is not True:
        raise ValueError("Calibration must be terminated and its reported billing reconciled")
    if record.get("app_id") != calibration["app_id"] or record.get("call_id") != calibration["sandbox_id"]:
        raise ValueError("Calibration app/Sandbox identity disagrees with authoritative ledger")
    if record["config"].get("results_volume") != calibration["results_volume"]:
        raise ValueError("Calibration volume identity differs from its reserved launch")
    expected = json.loads(Path(anchor_path).read_text())
    if expected.get("protocol_sha256") != calibration.get("protocol_sha256"):
        raise ValueError("Expected metadata does not match calibration's launch-time protocol")
    for name, digest in expected["protocol"]["source_files"].items():
        if record["config"]["source_files"].get(name) != digest:
            raise ValueError("Calibration anchor code hashes differ from recorded launch")
    checked = validate_calibration_bundle(calibration["bundle_directory"], expected_metadata=expected)
    if checked.get("valid") is not True or checked.get("mask_ready") is not True or checked.get("envelope_checksums_verified") is not True:
        raise ValueError("Full calibration bundle has not passed its independent offline verifier")
    if checked["model_id"] != proposal["model_id"] or checked["model_revision"] != proposal["model_revision"]:
        raise ValueError("Pilot and calibrated model identities differ")
    if calibration["results_path"].strip("/") != identity:
        raise ValueError("Calibration result directory must be the recorded configuration hash")
    for name in ("src/mixed_domain_pruning/lfm_scoring.py", "src/mixed_domain_pruning/artifacts.py"):
        if _hash(ROOT / name) != expected["protocol"]["source_files"].get(name):
            raise ValueError("Previously verified scoring/artifact implementation changed; review before paid pilot")
    # The runner independently verifies the same anchor against the read-only
    # cloud mount before model loading; a local audit cannot authorize drift.
    metadata = protocol_metadata(manifest, checked, expected)
    return {"calibration_configuration_sha256": identity,
        "calibration_app_id": calibration["app_id"], "calibration_sandbox_id": calibration["sandbox_id"],
        "calibration_volume": calibration["results_volume"], "calibration_subdirectory": identity,
        "calibration_statistics_sha256": checked["statistics_sha256"],
        "calibration_protocol_sha256": checked["protocol_sha256"],
        "calibration_artifact_payload_sha256": checked["artifact_payload_sha256"],
        "expected_metadata_file_sha256": _hash(anchor_path), "proposal_file_sha256": _hash(proposal_path),
        "manifest_sha256": manifest["manifest_sha256"], "model_revision": checked["model_revision"],
        "semantic_pilot_sha256": metadata["semantic_run_sha256"], "pilot_metadata": metadata,
        "maximum_generation_attempts": 32}


def run_config(readiness, anchor_path, resume=None):
    return {"stage": STAGE, "semantic_pilot_sha256": readiness["semantic_pilot_sha256"],
        "readiness": readiness, "image_id": IMAGE_ID, "lifetime_seconds": LIFETIME_SECONDS,
        "gpu": "A100-80GB", "cpu": [4, 4], "memory_mib": [65536, 98304],
        "maximum_generation_attempts": 32, "generated_code_execution": False,
        "benchmark_quality_claims": False, "automatic_retries": False, "resume": resume,
        "calibration_mount_read_only": True, "results_volume": VOLUME_NAME, "results_volume_version": 2,
        "source_files": {name: _hash(ROOT / name) for name in FILES},
        "external_anchor_sha256": _hash(anchor_path),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}


def assert_clean_pushed():
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("Review and commit the isolated checkout before paid dispatch")
    branch = subprocess.check_output(["git", "symbolic-ref", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    remote = subprocess.check_output(["git", "ls-remote", "--exit-code", "origin", f"refs/heads/{branch}"], cwd=ROOT, text=True).strip()
    if not remote or remote.split()[0] != head:
        raise RuntimeError("Exact reviewed source commit must already be pushed on this branch")


def verify_stage_admission(snapshot, semantic_identity, resume_identity):
    matching = {key: record for key, record in snapshot["reservations"].items()
                if record["config"].get("stage") == STAGE and record["config"].get("semantic_pilot_sha256") == semantic_identity}
    if matching and resume_identity is None:
        raise ValueError("This semantic pilot was already reserved; explicit resume only, even if code changed")
    if resume_identity is not None and resume_identity not in matching:
        raise ValueError("Resume must belong to this exact manifest/calibration semantic pilot")


def _read_envelope(volume, path):
    chunks, length = [], 0
    for chunk in volume.read_file(path):
        length += len(chunk)
        if length > 8 * 1024**2:
            raise ValueError("Pilot checkpoint exceeds reserved artifact bound")
        chunks.append(chunk)
    envelope = json.loads(b"".join(chunks))
    if not isinstance(envelope, dict) or set(envelope) != {"schema_version", "payload", "payload_sha256"} or envelope["schema_version"] != 1:
        raise ValueError("Malformed pilot checkpoint envelope")
    if not isinstance(envelope["payload"], dict) or envelope["payload_sha256"] != canonical_hash(envelope["payload"]):
        raise ValueError("Pilot checkpoint checksum mismatch")
    return envelope


def verify_resume(volume, output_identity, readiness, snapshot, manifest):
    """Read-only admission; the runner repeats checks before weights/generation.

    A saved inflight attempt remains spent and is finalized as interrupted, not
    regenerated. If all32 pairs were attempted, finish/report offline instead.
    """
    verify_stage_admission(snapshot, readiness["semantic_pilot_sha256"], output_identity)
    original = snapshot["reservations"][output_identity]
    if original["config"].get("resume") is not None or original["config"].get("results_volume") != VOLUME_NAME:
        raise ValueError("Resume must name the original pilot output configuration")
    related = [record for key, record in snapshot["reservations"].items()
               if key == output_identity or (record["config"].get("resume") or {}).get("output_configuration_sha256") == output_identity]
    if any(record.get("status") != "complete" or record.get("resources_terminated") is not True for record in related):
        raise ValueError("Every previous attempt must be terminated and reconciled")
    envelopes, total_bytes = {}, 0
    for entry in volume.listdir(f"/{output_identity}", recursive=False):
        path = PurePosixPath(entry.path)
        if path.parent.as_posix().strip("/") != output_identity or entry.type != 1:
            raise ValueError("Nested/linked/unknown pilot output requires offline reconciliation")
        if type(entry.size) is not int or entry.size < 0 or entry.size > 8 * 1024**2:
            raise ValueError("Pilot output file exceeds the reserved bound")
        total_bytes += entry.size
        if total_bytes > 64 * 1024**2:
            raise ValueError("Pilot output directory exceeds the reserved bound")
        if path.name.endswith(".json.lock") and path.name[:-5] in PILOT_FILES:
            continue
        if path.name not in PILOT_FILES or path.name in envelopes:
            raise ValueError("Unknown or duplicate pilot checkpoint file")
        envelopes[path.name] = _read_envelope(volume, entry.path)
    payloads = {name: value["payload"] for name, value in envelopes.items()}
    metadata = readiness["pilot_metadata"]
    if payloads.get("run_metadata.json") != metadata:
        raise ValueError("Pilot checkpoint has incompatible semantic protocol metadata")
    if "manifest.json" in payloads and payloads["manifest.json"] != manifest:
        raise ValueError("Pilot checkpoint frozen manifest differs")
    status, summary = payloads.get("status.json"), payloads.get("summary.json")
    for saved in (status, summary):
        if saved is not None and (saved.get("kind") != KIND or saved.get("semantic_run_sha256") != metadata["semantic_run_sha256"]):
            raise ValueError("Incompatible saved pilot progress identity")
    if status is not None and status.get("status") == "complete":
        raise ValueError("Pilot already complete; never rerun completed responses")
    if status is not None and status.get("status") not in {"running", "failed", "stopped_deadline"}:
        raise ValueError("Unknown pilot checkpoint status; reconcile before another paid attempt")
    if summary is not None and summary.get("all_pairs_terminal") is True:
        raise ValueError("Pilot already terminal; reconcile its final status offline")
    document = payloads.get("records.json")
    if document is None:
        if summary is not None or (status or {}).get("attempted_generations", 0) != 0 or (status or {}).get("terminal_pairs", 0) != 0:
            raise ValueError("Saved progress exists without its per-question records")
        progress = {"attempted_generations": 0, "terminal_pairs": 0, "inflight": [], "aliases": 0}
    else:
        progress = validate_record_document(document, metadata)
        records = document["records"]
        if len(records) == 32:
            raise ValueError("All32 pairs already attempted; finalize interrupted status offline, not another GPU load")
        items = {item["item_id"]: item for item in manifest["items"]}
        for saved in (status, summary):
            if saved is not None:
                for field in ("attempted_generations", "terminal_pairs", "aliases"):
                    value = saved.get(field, 0)
                    if type(value) is not int or not 0 <= value <= progress[field]:
                        raise ValueError("Saved status/summary is ahead of durable question records")
        if records:
            if status is None:
                raise ValueError("Saved attempts have no status artifact; reconcile offline")
            if any(name not in payloads for name in ("prompts.json", "masks.json", "model_config.json", "runtime_gpu.json")):
                raise ValueError("Saved attempts lack immutable prompts, masks or runtime artifacts")
            prompts = payloads["prompts.json"]["prompts"]
            masks = payloads["masks.json"]["conditions"]
            generation = payloads["model_config.json"]["pilot_generation_config"]
            for key, record in records.items():
                item = items.get(record.get("item_id"))
                if item is None or key != pair_key(item, record["condition"]) or record.get("item") != item:
                    raise ValueError("Recorded pair is outside the frozen pilot selection")
                wanted = response_identity(metadata, item, prompts[item["item_id"]], masks[record["condition"]], generation)
                if record["identity"] != wanted:
                    raise ValueError("Recorded prompt/mask/generation semantics differ from immutable artifacts")
    return {"output_configuration_sha256": output_identity,
            "checkpoint_payload_sha256": {name: value["payload_sha256"] for name, value in sorted(envelopes.items())},
            "semantic_run_sha256": metadata["semantic_run_sha256"],
            **progress, "retry_inflight_generations": False}


def entry_command(output_dir, calibration_dir, deadline, resume):
    command = ('"$PILOT_PY" -B /experiment/scripts/lfm_protocol_pilot.py '
        "--manifest /experiment/configs/lfm_protocol_pilot_manifest.json "
        f"--calibration-dir {shlex.quote(calibration_dir)} --expected-calibration-metadata {REMOTE_ANCHOR} "
        f"--output-dir {shlex.quote(output_dir)} --volume-name {VOLUME_NAME} --volume-version 2 "
        f"--deadline-epoch {deadline}" + (" --resume" if resume else ""))
    return ("set -eu\n"
        "if [ -x /.uv/.venv/bin/python ]; then PILOT_PY=/.uv/.venv/bin/python; else PILOT_PY=$(command -v python); fi\n"
        "if [ -x /.uv/uv ]; then\n"
        '  /.uv/uv pip install --python "$PILOT_PY" --no-cache transformers==5.12.1 modal==1.5.5 pytest==9.0.2 datasets==4.4.1 accelerate==1.11.0\n'
        "else\n"
        '  "$PILOT_PY" -m pip install --no-cache-dir transformers==5.12.1 modal==1.5.5 pytest==9.0.2 datasets==4.4.1 accelerate==1.11.0\n'
        "fi\n"
        '"$PILOT_PY" -B -m pytest --assert=plain -p no:cacheprovider -s -q '
        "/experiment/tests/test_lfm_scoring.py /experiment/tests/test_lfm_protocol_pilot.py /experiment/tests/test_pilot_records.py /experiment/tests/test_pilot_protocol.py\n"
        f"exec {command}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--intake", type=Path, default=PREPARATION / "intake.json")
    parser.add_argument("--ledger", type=Path, default=PREPARATION / "budget.json")
    parser.add_argument("--proposal", type=Path, default=PREPARATION / "evaluation_pilot_proposal.json")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--expected-calibration-metadata", type=Path, default=PREPARATION / "calibration_01_expected_metadata.json")
    parser.add_argument("--resume-from")
    args = parser.parse_args()
    resume_identity = normalize_resume(args.resume_from)
    if args.manifest.resolve() != MANIFEST.resolve():
        raise ValueError("Use the reviewed versioned pilot manifest; alternate selections require review")
    try:
        readiness = verify_readiness(args.intake, args.ledger, args.proposal, args.manifest, args.expected_calibration_metadata)
        config = run_config(readiness, args.expected_calibration_metadata)
    except (ValueError, OSError, KeyError, ImportError) as error:
        if args.launch:
            raise
        print(json.dumps({"mode": "dry_run", "gates_ready": False, "blocker": str(error),
                          "stage": STAGE, "maximum_generation_attempts": 32,
                          "reserved_usd": str(quote(VERIFIED_RATES).worst_case_usd()), "cloud_resources_created": False}, indent=2))
        return
    if not args.launch:
        print(json.dumps({"mode": "dry_run", "gates_ready": True, "configuration": config,
            "configuration_sha256": configuration_hash(config) if not resume_identity else None,
            "resume_from": resume_identity, "resume_remote_validation_pending": bool(resume_identity),
            "reserved_usd": str(quote(VERIFIED_RATES).worst_case_usd()), "cloud_resources_created": False}, indent=2))
        return
    assert_clean_pushed()
    subprocess.run([str(ROOT / ".venv-cpu/bin/python"), "-B", "-m", "pytest", "--assert=plain",
        "-p", "no:cacheprovider", "-s", "-q", *[name for name in FILES if name.startswith("tests/")]], cwd=ROOT, check=True)
    assert_clean_pushed()
    if run_config(readiness, args.expected_calibration_metadata) != config:
        raise ValueError("Reviewed sources changed while testing")
    if command_json([MODAL, "container", "list", "--json"]):
        raise RuntimeError("Active containers exist; never interrupt or overlap the calibration stage")
    reservation = quote(command_json([MODAL, "billing", "rates", "--json"]))
    ledger = BudgetLedger(args.ledger)
    snapshot = ledger.snapshot()
    if any(record["status"] != "complete" for record in snapshot["reservations"].values()):
        raise ValueError("An earlier reservation remains active or ambiguous")
    verify_stage_admission(snapshot, readiness["semantic_pilot_sha256"], resume_identity)
    import modal
    # Existing calibration lookup is read-only and cannot create a replacement.
    calibration_volume = modal.Volume.from_name(readiness["calibration_volume"], create_if_missing=False, version=2)
    calibration_volume.hydrate()
    calibration_mount = calibration_volume.with_mount_options(read_only=True)
    output_volume = None
    if resume_identity:
        output_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False, version=2)
        output_volume.hydrate()
        resume = verify_resume(output_volume, resume_identity, readiness, snapshot, json.loads(args.manifest.read_text()))
        config = run_config(readiness, args.expected_calibration_metadata, resume)
    identity = ledger.reserve(config, reservation, resource_bounds_confirmed=True)
    image = modal.Image.from_id(IMAGE_ID)
    for name in FILES:
        image = image.add_local_file(str(ROOT / name), f"/experiment/{name}", copy=False)
    image = image.add_local_file(str(args.expected_calibration_metadata), REMOTE_ANCHOR, copy=False)
    app = modal.App.lookup(APP_NAME, create_if_missing=True)
    app_id = app.app_id
    if not isinstance(app_id, str) or not app_id.strip():
        raise RuntimeError("Looked-up App has no public app_id; no Sandbox may be created")
    if output_volume is None:
        output_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
        output_volume.hydrate()
    deadline = time.time() + LIFETIME_SECONDS - 120
    destination = f"/results/{resume_identity or identity}"
    calibration_dir = f"/calibration/{readiness['calibration_subdirectory']}"
    dashboard = app.get_dashboard_url()
    sandbox = modal.Sandbox.create("/bin/bash", "-c", entry_command(destination, calibration_dir, deadline, bool(resume_identity)),
        app=app, name=f"lfm-pilot-{identity[:20]}", tags={"workflow": APP_NAME, "configuration": identity},
        image=image, gpu="A100-80GB", timeout=LIFETIME_SECONDS, cpu=(4, 4), memory=(65536, 98304),
        env={"PYTHONPATH": "/experiment", "HF_HOME": "/tmp/lfm-protocol-pilot-hf",
             "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false"},
        volumes={"/calibration": calibration_mount, "/results": output_volume}, workdir="/experiment")
    ledger.record_launch(identity, app_id=app_id, call_id=sandbox.object_id)
    print(json.dumps({"state": "launched", "stage": STAGE, "app_id": app_id, "sandbox_id": sandbox.object_id,
        "configuration": identity, "semantic_pilot_sha256": readiness["semantic_pilot_sha256"],
        "reserved_usd": str(reservation.worst_case_usd()), "dashboard_url": dashboard,
        "results_volume": VOLUME_NAME, "results_path": destination, "deadline_epoch": deadline,
        "maximum_generation_attempts": 32, "generated_code_execution": False,
        "note": "Protocol pilot only, not benchmark evidence. Never resubmit an ambiguous launch."}, indent=2), flush=True)


if __name__ == "__main__":
    main()
