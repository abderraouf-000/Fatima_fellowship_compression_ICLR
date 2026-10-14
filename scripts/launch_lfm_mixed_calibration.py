"""Launch one bounded shared 512-block LFM calibration, never evaluation.

Default is an offline dry run. Paid dispatch requires the verified local cloud
canary bundle, its reconciled reservation, a clean/tested checkout and no active
containers. A named Sandbox has a 90-minute provider lifetime, no retries and
hard resource ceilings. Its worst-case cost is reserved before submission in
the existing shared USD 200 ledger. Ambiguous submissions are never retried.

Explicit --resume-from HASH (or /results/HASH) resumes compatible full-calibration
accumulators in their original directory. A new reservation covers the attempt;
checkpoint identity prevents replaying the same attempt. Canary data cannot be
used as a full-calibration checkpoint.
"""

from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.mixed_domain_pruning.budget import BudgetLedger, ResourceQuote, configuration_hash
from src.mixed_domain_pruning.calibration import canonical_hash
from src.mixed_domain_pruning.canary_validation import REQUIRED, verify_canary_bundle

IMAGE_ID = "im-kkPBL08aPkFveTcQeaBiHv"
APP_NAME = "lfm-mixed-calibration"
VOLUME_NAME = "lfm-mixed-calibration-results-v2"
STAGE = "lfm_full_mixed_calibration_only"
MODAL = "/Users/tausifiqbal/Library/Python/3.13/bin/modal"
LIFETIME_SECONDS = 5400
PREPARATION = ROOT.parent / "experiment_preparation/abderrouf_handoff_2026-10-15"
FILES = [
    "scripts/launch_lfm_mixed_calibration.py", "scripts/lfm_mixed_calibration.py",
    "scripts/lfm_bounded_canary.py", "configs/mixed_domain_lfm.json",
    "src/mixed_domain_pruning/__init__.py", "src/mixed_domain_pruning/calibration.py",
    "src/mixed_domain_pruning/lfm_scoring.py", "src/mixed_domain_pruning/artifacts.py",
    "src/mixed_domain_pruning/budget.py", "src/mixed_domain_pruning/canary_validation.py",
    "tests/test_lfm_mixed_calibration.py", "tests/test_lfm_mixed_calibration_launcher.py",
    "tests/test_lfm_scoring.py", "tests/test_lfm_canary_protocol.py",
    "tests/test_mixed_budget.py", "tests/test_mixed_calibration.py",
    "tests/test_mixed_artifacts.py", "tests/test_canary_validation.py",
]
CANARY_TESTED_FILES = (
    "scripts/lfm_bounded_canary.py", "src/mixed_domain_pruning/lfm_scoring.py",
    "src/mixed_domain_pruning/calibration.py", "src/mixed_domain_pruning/artifacts.py",
)
VERIFIED_RATES = {
    "gpu_hour_cost_a100_80gb": "2.50000", "cpu_hour_cost_sandbox": "0.141900",
    "mem_gib_hour_cost_sandbox": "0.024000", "volume_storage_gib_month_cost": "0.09000",
}


def quote(rates: dict) -> ResourceQuote:
    return ResourceQuote(
        gpu_count=1, cpu_cores=4, memory_gib=96,
        max_runtime_seconds=LIFETIME_SECONDS, max_idle_seconds=60,
        max_attempts=1, max_containers=1,
        gpu_hour_usd=rates["gpu_hour_cost_a100_80gb"],
        cpu_core_hour_usd=rates["cpu_hour_cost_sandbox"],
        memory_gib_hour_usd=rates["mem_gib_hour_cost_sandbox"],
        storage_gib="0.1", storage_retention_seconds=31 * 86400,
        storage_gib_hour_usd=Decimal(rates["volume_storage_gib_month_cost"]) / Decimal(28 * 24),
        fixed_cost_usd="2", buffer_fraction="0.5",
        price_source="modal billing rates --json, verified again before dispatch",
        resource_bounds_reference=(
            "Modal Sandbox maximum lifetime5400s; one A100-80GB; hard CPU(4,4), memory(65536,98304)MiB; "
            "one named Sandbox/create, no retry or child jobs; existing image avoids image builds. "
            "HF caches are ephemeral; full-calibration artifacts bounded below0.1GiB. Consolidate and "
            "remove only this new temporary results volume within31days. No evaluation is launched."
        ),
    )


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command_json(args: list[str]):
    return json.loads(subprocess.check_output(args, text=True))


def normalize_resume(value: str | None) -> str | None:
    if value is None:
        return None
    match = re.fullmatch(r"(?:/results/)?([0-9a-f]{64})/?", value)
    if not match:
        raise ValueError("--resume-from must be a full configuration SHA-256 or /results/<SHA-256>")
    return match.group(1)


def verify_readiness(intake_path: Path, ledger_path: Path) -> dict:
    """Offline checks only; no budget creation or cloud request."""
    intake = json.loads(intake_path.read_text())
    authoritative = Path(intake["budget"]["authoritative_ledger"]).resolve()
    if ledger_path.resolve() != authoritative or not ledger_path.is_file():
        raise ValueError("Use the existing authoritative shared budget ledger; do not reset the allowance")
    ledger = json.loads(ledger_path.read_text())
    canary = intake["canary_02"]
    if canary.get("status") != "engineering_pass" or type(canary.get("exit_code")) is not int or canary["exit_code"] != 0:
        raise ValueError("A verified terminated engineering-pass cloud canary is required")
    identity = canary["configuration_sha256"]
    record = ledger["reservations"].get(identity)
    if not record or record.get("status") != "complete" or record.get("resources_terminated") is not True:
        raise ValueError("Canary resources and reported billing must be reconciled before a new stage")
    if record.get("app_id") != canary["app_id"] or record.get("call_id") != canary["sandbox_id"]:
        raise ValueError("Canary app/Sandbox identity differs from the shared ledger")
    expected_sources = record["config"]["source_files"]
    for name in CANARY_TESTED_FILES:
        if _file_hash(ROOT / name) != expected_sources.get(name):
            raise ValueError(f"Canary-tested implementation changed: {name}; validate before paid calibration")
    directory = Path(canary["bundle_directory"])
    bundle = {name: json.loads((directory / name).read_text()) for name in sorted(REQUIRED)}
    recipe = json.loads((ROOT / "configs/mixed_domain_lfm.json").read_text())
    verified = verify_canary_bundle(bundle, expected_sources["scripts/lfm_bounded_canary.py"], recipe["model_revision"])
    if not all(verified.get(key) is True for key in ("complete", "engineering_checks_passed", "generation_protocol_smoke_passed")):
        raise ValueError("Cloud canary did not pass all required engineering checks")
    previous_recipe = bundle["recipe.json"]["payload"]["source"]
    for key in ("model_id", "model_revision", "dtype", "calibration"):
        if recipe.get(key) != previous_recipe.get(key):
            raise ValueError(f"Full calibration {key} differs from the canary-reviewed recipe")
    if recipe["calibration"].get("sequences") != 512 or recipe["calibration"].get("sequence_length") != 1028 or recipe["calibration"].get("total_tokens") != 526336:
        raise ValueError("This launch is exclusively the agreed512x1028 shared calibration")
    return {
        "canary_configuration_sha256": identity,
        "canary_app_id": canary["app_id"], "canary_sandbox_id": canary["sandbox_id"],
        "verified_bundle_sha256": canonical_hash({name: item["payload_sha256"] for name, item in bundle.items()}),
        "calibration_recipe_sha256": canonical_hash({key: recipe[key] for key in ("model_id", "model_revision", "dtype", "calibration")}),
        "model_revision": recipe["model_revision"], "engineering_checks_passed": True,
    }


def run_config(readiness: dict, resume: dict | None = None) -> dict:
    return {
        "stage": STAGE, "image_id": IMAGE_ID, "gpu": "A100-80GB",
        "lifetime_seconds": LIFETIME_SECONDS, "cpu": [4, 4], "memory_mib": [65536, 98304],
        "no_automatic_relaunch": True, "evaluation_enabled": False,
        "calibration_sequences": 512, "calibration_sequence_length": 1028,
        "model_id": "LiquidAI/LFM2.5-24B-A2B", "model_revision": readiness["model_revision"],
        "canary_gate": readiness, "resume": resume,
        "source_files": {name: _file_hash(ROOT / name) for name in FILES},
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "results_volume": VOLUME_NAME, "results_volume_version": 2,
    }


def _read_remote_envelope(volume, path: str) -> dict:
    chunks, length = [], 0
    for chunk in volume.read_file(path):
        length += len(chunk)
        if length > 8 * 1024 * 1024:
            raise ValueError("Resume artifact exceeds the reviewed size bound")
        chunks.append(chunk)
    envelope = json.loads(b"".join(chunks))
    if set(envelope) != {"schema_version", "payload", "payload_sha256"} or envelope["schema_version"] != 1:
        raise ValueError("Malformed resume checkpoint envelope")
    if not isinstance(envelope["payload"], dict) or canonical_hash(envelope["payload"]) != envelope["payload_sha256"]:
        raise ValueError("Corrupt resume checkpoint checksum")
    return envelope


def verify_stage_admission(snapshot: dict, resume_identity: str | None) -> None:
    """A source-code change cannot silently authorize another fresh calibration."""
    prior = [record for record in snapshot["reservations"].values()
             if record["config"].get("stage") == STAGE]
    if prior and resume_identity is None:
        raise RuntimeError("A full-calibration stage is already recorded; require explicit --resume-from, never a second fresh sweep")


def verify_resume(volume, identity: str, snapshot: dict) -> dict:
    """Read-only admission checks; runner revalidates full compatibility before use."""
    original = snapshot["reservations"].get(identity)
    if not original or original["config"].get("stage") != STAGE or original["config"].get("results_volume") != VOLUME_NAME:
        raise ValueError("Resume directory must belong to a recorded full-calibration run, never a canary")
    related = [record for key, record in snapshot["reservations"].items()
               if key == identity or (record["config"].get("resume") or {}).get("output_configuration_sha256") == identity]
    if any(record.get("status") != "complete" or record.get("resources_terminated") is not True for record in related):
        raise ValueError("Every prior attempt on this checkpoint must be terminated and reconciled")
    from scripts.lfm_mixed_calibration import protocol_identity
    recipe = json.loads((ROOT / "configs/mixed_domain_lfm.json").read_text())
    metadata = _read_remote_envelope(volume, f"/{identity}/run_metadata.json")
    if metadata["payload"] != protocol_identity(recipe):
        raise ValueError("Resume protocol/source/model/recipe differs from this full calibration")
    status_envelope = _read_remote_envelope(volume, f"/{identity}/status.json")
    status = status_envelope["payload"]
    if (status.get("kind") != "lfm_full_mixed_calibration"
            or status.get("protocol_sha256") != metadata["payload"]["protocol_sha256"]
            or status.get("status") not in ("running", "failed", "stopped_deadline")):
        raise ValueError("Resume status is incompatible or calibration already complete")
    status_count = status.get("completed_blocks")
    if type(status_count) is not int or not 0 <= status_count <= 512:
        raise ValueError("Resume status has invalid completion count")
    try:
        checkpoint = _read_remote_envelope(volume, f"/{identity}/raw_accumulators.json")
    except FileNotFoundError:
        if status_count != 0:
            raise ValueError("Missing raw checkpoint for previously completed blocks") from None
        for name in ("statistics.json", "summary.json"):
            try:
                _read_remote_envelope(volume, f"/{identity}/{name}")
            except FileNotFoundError:
                continue
            raise ValueError("Final outputs without raw accumulators require offline reconciliation")
        # An interrupted initial download has no completed work to discard.
        # Require explicit resume of its full-protocol metadata, never a fresh
        # configuration or a canary. Bind this zero-progress attempt's status.
        return {"output_configuration_sha256": identity, "checkpoint_sha256": None,
                "metadata_sha256": metadata["payload_sha256"],
                "zero_progress_status_sha256": status_envelope["payload_sha256"], "completed_blocks": 0}
    state = checkpoint["payload"]
    done = state.get("completed_blocks")
    # A checkpoint at512 with an incomplete status may need finalization only;
    # the runner must never replay those already committed512 blocks.
    if state.get("kind") != "lfm_full_mixed_calibration" or state.get("total_blocks") != 512 or type(done) is not int or not 0 < done <= 512:
        raise ValueError("Only a full512-block protocol checkpoint can resume; canary/empty data rejected")
    if done - status_count not in (0, 1):
        raise ValueError("Resume status/raw checkpoint progress is inconsistent")
    collector = state.get("collector", {})
    if len(collector.get("completed_batches", [])) != done or state.get("provenance") != collector.get("provenance"):
        raise ValueError("Resume accumulator completion/provenance is inconsistent")
    if done == 512:
        finals = []
        for name in ("statistics.json", "summary.json"):
            try:
                finals.append(_read_remote_envelope(volume, f"/{identity}/{name}"))
            except FileNotFoundError:
                pass
        if len(finals) == 2:
            raise ValueError("Final statistics and summary already exist; reconcile final status offline, not with another paid model load")
    return {
        "output_configuration_sha256": identity,
        "checkpoint_sha256": checkpoint["payload_sha256"],
        "metadata_sha256": metadata["payload_sha256"], "completed_blocks": done,
    }


def entry_command(destination: str, deadline: float, resume: bool) -> str:
    runner = (
        f'"$CALIBRATION_PY" -B /experiment/scripts/lfm_mixed_calibration.py '
        f"--output-dir {shlex.quote(destination)} --volume-name {VOLUME_NAME} --volume-version 2 "
        f"--deadline-epoch {deadline} --config /experiment/configs/mixed_domain_lfm.json"
        + (" --resume" if resume else "")
    )
    return (
        "set -eu\n"
        "if [ -x /.uv/.venv/bin/python ]; then CALIBRATION_PY=/.uv/.venv/bin/python; else CALIBRATION_PY=$(command -v python); fi\n"
        "if [ -x /.uv/uv ]; then\n"
        '  /.uv/uv pip install --python "$CALIBRATION_PY" --no-cache transformers==5.12.1 modal==1.5.5 pytest==9.0.2 datasets==4.4.1 accelerate==1.11.0\n'
        "else\n"
        '  "$CALIBRATION_PY" -m pip install --no-cache-dir transformers==5.12.1 modal==1.5.5 pytest==9.0.2 datasets==4.4.1 accelerate==1.11.0\n'
        "fi\n"
        '"$CALIBRATION_PY" -B -m pytest --assert=plain -p no:cacheprovider -s -q '
        "/experiment/tests/test_lfm_scoring.py /experiment/tests/test_lfm_mixed_calibration.py\n"
        f"exec {runner}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--intake", type=Path, default=PREPARATION / "intake.json")
    parser.add_argument("--ledger", type=Path, default=PREPARATION / "budget.json")
    parser.add_argument("--resume-from")
    args = parser.parse_args()
    resume_identity = normalize_resume(args.resume_from)
    readiness = verify_readiness(args.intake, args.ledger)
    config = run_config(readiness)
    reservation = quote(VERIFIED_RATES)
    if not args.launch:
        print(json.dumps({"mode": "dry_run", "configuration": config,
            "configuration_sha256": configuration_hash(config) if not resume_identity else None,
            "resume_from": resume_identity, "resume_remote_validation_pending": bool(resume_identity),
            "reserved_usd": str(reservation.worst_case_usd()), "quote": reservation.to_dict()}, indent=2))
        return

    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("Commit and review this isolated checkout before paid calibration")
    subprocess.run([str(ROOT / ".venv-cpu/bin/python"), "-B", "-m", "pytest", "--assert=plain",
        "-p", "no:cacheprovider", "-s", "-q", *[name for name in FILES if name.startswith("tests/")]], cwd=ROOT, check=True)
    # Recheck exact source identity after tests; test execution never authorizes
    # a changed/dirty implementation to inherit the preceding canary evidence.
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip() or run_config(readiness) != config:
        raise RuntimeError("Source changed during validation; do not dispatch")
    if command_json([MODAL, "container", "list", "--json"]):
        raise RuntimeError("Active containers exist; reconcile them before dispatch")
    rates = command_json([MODAL, "billing", "rates", "--json"])
    reservation = quote(rates)
    ledger = BudgetLedger(args.ledger)
    snapshot = ledger.snapshot()
    if any(record["status"] != "complete" for record in snapshot["reservations"].values()):
        raise RuntimeError("An earlier reservation remains active or ambiguous")
    verify_stage_admission(snapshot, resume_identity)
    import modal
    volume = None
    if resume_identity:
        # Read existing volume only. A missing/incompatible checkpoint must not
        # create a volume or consume a paid GPU reservation.
        volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False, version=2)
        volume.hydrate()
        config = run_config(readiness, verify_resume(volume, resume_identity, snapshot))
    identity = ledger.reserve(config, reservation, resource_bounds_confirmed=True)
    image = modal.Image.from_id(IMAGE_ID)
    for name in FILES:
        image = image.add_local_file(str(ROOT / name), f"/experiment/{name}", copy=False)
    app = modal.App.lookup(APP_NAME, create_if_missing=True)
    app_id = app.app_id
    if not isinstance(app_id, str) or not app_id.strip():
        raise RuntimeError("Looked-up Modal App has no public app_id; do not create a Sandbox")
    if volume is None:
        volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
        volume.hydrate()
    deadline = time.time() + LIFETIME_SECONDS - 120
    destination = f"/results/{resume_identity or identity}"
    dashboard_url = app.get_dashboard_url()
    sandbox = modal.Sandbox.create(
        "/bin/bash", "-c", entry_command(destination, deadline, resume_identity is not None),
        app=app, name=f"lfm-calibration-{identity[:20]}",
        tags={"workflow": APP_NAME, "configuration": identity},
        image=image, gpu="A100-80GB", timeout=LIFETIME_SECONDS,
        cpu=(4, 4), memory=(65536, 98304),
        env={"PYTHONPATH": "/experiment", "HF_HOME": "/tmp/lfm-mixed-calibration-hf",
             "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false"},
        volumes={"/results": volume}, workdir="/experiment",
    )
    # Record immediately. A subsequent printing failure cannot make a submitted
    # Sandbox appear unlaunched. A recording failure leaves its reservation held.
    ledger.record_launch(identity, app_id=app_id, call_id=sandbox.object_id)
    print(json.dumps({"state": "launched", "stage": STAGE, "app_id": app_id,
        "sandbox_id": sandbox.object_id, "configuration": identity,
        "reserved_usd": str(reservation.worst_case_usd()), "dashboard_url": dashboard_url,
        "deadline_epoch": deadline, "provider_lifetime_seconds": LIFETIME_SECONDS,
        "results_volume": VOLUME_NAME, "results_path": destination,
        "evaluation_enabled": False, "resume_from": resume_identity,
        "note": "One shared calibration only. Never relaunch an ambiguous reservation."}, indent=2), flush=True)


if __name__ == "__main__":
    main()
