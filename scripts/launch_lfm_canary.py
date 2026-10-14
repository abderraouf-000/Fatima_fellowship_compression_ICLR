"""One provider-lifetime-bounded canary, never a sweep or an automatic retry.

Default is a local dry run. --launch runs local tests, requires a clean checkout,
checks live containers, reserves the worst-case stage cost first, then creates ONE
named Sandbox using an already built image. No image builds or cloud children.
An ambiguous outcome leaves the ledger reserved; reconcile, do not re-run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.mixed_domain_pruning.budget import BudgetLedger, ResourceQuote, configuration_hash

IMAGE_ID = "im-kkPBL08aPkFveTcQeaBiHv"
APP_NAME = "lfm-mixed-canary"
VOLUME_NAME = "lfm-mixed-canary-results-v2"
MODAL = "/Users/tausifiqbal/Library/Python/3.13/bin/modal"
LIFETIME_SECONDS = 1800
FILES = [
    "scripts/lfm_bounded_canary.py", "scripts/launch_lfm_canary.py",
    "configs/mixed_domain_lfm.json",
    "src/mixed_domain_pruning/__init__.py", "src/mixed_domain_pruning/calibration.py",
    "src/mixed_domain_pruning/lfm_scoring.py", "src/mixed_domain_pruning/artifacts.py",
    "src/mixed_domain_pruning/budget.py",
    "tests/test_lfm_scoring.py", "tests/test_lfm_canary_protocol.py",
    "tests/test_mixed_budget.py", "tests/test_mixed_calibration.py", "tests/test_mixed_artifacts.py",
    "tests/test_lfm_canary_launcher.py",
]
VERIFIED_RATES = {
    "gpu_hour_cost_a100_80gb": "2.50000",
    "cpu_hour_cost_sandbox": "0.141900",
    "mem_gib_hour_cost_sandbox": "0.024000",
    "volume_storage_gib_month_cost": "0.09000",
}


def quote(rates: dict) -> ResourceQuote:
    from decimal import Decimal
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
            "https://modal.com/docs/sdk/py/latest/Sandbox: maximum lifetime and hard CPU/memory tuples; "
            "one named Sandbox, one create, no retry loop; existing Image.from_id avoids image build; "
            "HF cache is ephemeral, results limited to 0.1 GiB; download and remove this new temporary "
            "results volume after verified local consolidation, no later than 31 days. "
            "No old experiment volume is modified."
        ),
    )


def command_json(args: list[str]):
    return json.loads(subprocess.check_output(args, text=True))


def run_config() -> dict:
    return {
        "stage": "lfm_engineering_canary_not_scientific_sweep",
        "image_id": IMAGE_ID, "gpu": "A100-80GB", "lifetime_seconds": LIFETIME_SECONDS,
        "cpu": [4, 4], "memory_mib": [65536, 98304], "no_relaunch": True,
        "model_id": "LiquidAI/LFM2.5-24B-A2B",
        "model_revision": "1769516ac588c4c558089c94f27d96b0dc67b183",
        "source_files": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "results_volume": VOLUME_NAME, "results_volume_version": 2,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--ledger", type=Path, default=ROOT.parent / "experiment_preparation/abderrouf_handoff_2026-10-15/budget.json")
    args = parser.parse_args()
    config = run_config()
    reservation = quote(VERIFIED_RATES)
    if not args.launch:
        print(json.dumps({"mode": "dry_run", "configuration": config, "configuration_sha256": configuration_hash(config), "reserved_usd": str(reservation.worst_case_usd()), "quote": reservation.to_dict()}, indent=2))
        return

    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("Commit and review this isolated checkout before a paid canary")
    subprocess.run([
        str(ROOT / ".venv-cpu/bin/python"), "-B", "-m", "pytest", "--assert=plain",
        "-p", "no:cacheprovider", "-s", "-q",
        *[file for file in FILES if file.startswith("tests/")],
    ], cwd=ROOT, check=True)
    if command_json([MODAL, "container", "list", "--json"]):
        raise RuntimeError("Active containers exist: reconcile live state before dispatch")
    rates = command_json([MODAL, "billing", "rates", "--json"])
    reservation = quote(rates)
    ledger = BudgetLedger(args.ledger)
    identity = ledger.reserve(config, reservation, resource_bounds_confirmed=True)
    # Every operation below follows a durable reservation. Any failure deliberately
    # leaves it unresolved, even if no Sandbox ID was returned.
    import modal
    image = modal.Image.from_id(IMAGE_ID)
    for name in FILES:
        image = image.add_local_file(str(ROOT / name), f"/experiment/{name}", copy=False)
    app = modal.App.lookup(APP_NAME, create_if_missing=True)
    # App is not a Modal Object: its public identity is app_id, not object_id.
    # Validate it before creating any paid Sandbox, keeping failures fail-closed.
    app_id = app.app_id
    if not isinstance(app_id, str) or not app_id.strip():
        raise RuntimeError("Looked-up Modal App has no public app_id; do not create a Sandbox")
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
    # Sandbox-side explicit sync commits require v2; hydration validates that
    # an existing named volume has the requested backend before GPU creation.
    volume.hydrate()
    deadline = time.time() + LIFETIME_SECONDS - 120
    destination = f"/results/{identity}"
    # The image's uv environment is reused; only lightweight runtime packages are
    # changed inside the provider-bounded lifetime. Freeze is captured by canary.
    entry = (
        "set -eu\n"
        "if [ -x /.uv/.venv/bin/python ]; then CANARY_PY=/.uv/.venv/bin/python; else CANARY_PY=$(command -v python); fi\n"
        "if [ -x /.uv/uv ]; then\n"
        "  /.uv/uv pip install --python \"$CANARY_PY\" --no-cache transformers==5.12.1 modal==1.5.5 pytest==9.0.2 datasets==4.4.1 accelerate==1.11.0\n"
        "else\n"
        "  \"$CANARY_PY\" -m pip install --no-cache-dir transformers==5.12.1 modal==1.5.5 pytest==9.0.2 datasets==4.4.1 accelerate==1.11.0\n"
        "fi\n"
        "\"$CANARY_PY\" -B -m pytest --assert=plain -p no:cacheprovider -s -q /experiment/tests/test_lfm_scoring.py /experiment/tests/test_lfm_canary_protocol.py\n"
        f"exec \"$CANARY_PY\" -B /experiment/scripts/lfm_bounded_canary.py --output-dir {destination} --volume-name {VOLUME_NAME} --volume-version 2 --deadline-epoch {deadline} --config /experiment/configs/mixed_domain_lfm.json\n"
    )
    sandbox = modal.Sandbox.create(
        "/bin/bash", "-c", entry, app=app, name=f"lfm-canary-{identity[:20]}",
        tags={"workflow": APP_NAME, "configuration": identity},
        image=image, gpu="A100-80GB", timeout=LIFETIME_SECONDS,
        cpu=(4, 4), memory=(65536, 98304),
        env={"PYTHONPATH": "/experiment", "HF_HOME": "/tmp/lfm-canary-hf", "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false"},
        volumes={"/results": volume}, workdir="/experiment",
    )
    ledger.record_launch(identity, app_id=app_id, call_id=sandbox.object_id)
    dashboard_url = app.get_dashboard_url()
    print(json.dumps({"state": "launched", "app_id": app_id, "sandbox_id": sandbox.object_id,
        "configuration": identity, "reserved_usd": str(reservation.worst_case_usd()),
        "dashboard_url": dashboard_url,
        "deadline_epoch": deadline, "results_volume": VOLUME_NAME, "results_path": destination,
        "note": "Engineering canary only; do not relaunch if outcome is ambiguous."}, indent=2), flush=True)


if __name__ == "__main__":
    main()
