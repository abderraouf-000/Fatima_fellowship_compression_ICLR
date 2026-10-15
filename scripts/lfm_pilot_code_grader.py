#!/usr/bin/env python3
"""Run at most eight HumanEval programs in a separately bounded CPU Sandbox.

This file never launches cloud resources. Its caller must reserve the whole
attempt, enforce a <=600-second provider lifetime, block all network access,
inject no secrets and mount no research/result volumes. Only the source and
small immutable grading-input file may be supplied. Each result is emitted as
a checksummed JSON log line for read-only recovery after termination.

The Linux/root/explicit-marker gate prevents accidental host execution. It is
not attestation of Modal policy: the external launcher enforces that boundary.
Python resource limits are defense in depth, not a replacement for isolation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time

MAX_CASES = 8
MAX_INPUT_BYTES = 1024 * 1024
MAX_PROGRAM_BYTES = 65536
WALL_SECONDS = 5
CPU_SECONDS = 2
ADDRESS_SPACE_BYTES = 256 * 1024**2
OUTPUT_BYTES = 1024**2
MAX_LIFETIME_SECONDS = 600
RUNTIME_MARKER = "network-blocked-no-secrets-no-volumes-cpu-sandbox"
IMPLEMENTATION = "custom_bounded_supervisor_original_humaneval_tests_v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def validate_job(job):
    if not isinstance(job, dict) or job.get("schema_version") != 1 or job.get("kind") != "lfm_protocol_pilot_code_grading":
        raise ValueError("Wrong grading job schema/kind")
    payload = {key: value for key, value in job.items() if key != "job_sha256"}
    if job.get("job_sha256") != digest(payload):
        raise ValueError("Grading job checksum mismatch")
    if job.get("evaluator_revision") != "6d43fb980f9fee3c892a914eda09951f772ad10d":
        raise ValueError("Unexpected HumanEval test protocol revision")
    cases = job.get("cases")
    if not isinstance(cases, list) or not 1 <= len(cases) <= MAX_CASES:
        raise ValueError("A grading job must contain one to eight unique cases")
    seen = set()
    for case in cases:
        if not isinstance(case, dict) or set(case) != {"case_id", "item_id", "response_sha256", "code", "test", "entry_point"}:
            raise ValueError("Malformed case; preserve exact program/test/response identity")
        case_id = case["case_id"]
        if not isinstance(case_id, str) or not re.fullmatch(r"[a-z0-9_-]{1,100}", case_id) or case_id in seen:
            raise ValueError("Duplicate or invalid case ID")
        seen.add(case_id)
        if not isinstance(case["item_id"], str) or not case["item_id"]:
            raise ValueError("Missing source item identity")
        if not isinstance(case["response_sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", case["response_sha256"]):
            raise ValueError("Missing source response digest")
        if not isinstance(case["entry_point"], str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", case["entry_point"]):
            raise ValueError("Unsafe or missing entry point")
        for key in ("code", "test"):
            if not isinstance(case[key], str) or not 0 < len(case[key].encode()) <= MAX_PROGRAM_BYTES:
                raise ValueError("Empty/oversized code or original test")
    return cases


def require_isolated_runtime(*, explicitly_requested):
    if (not explicitly_requested or platform.system() != "Linux" or os.geteuid() != 0
            or os.environ.get("LFM_CODE_GRADER_ISOLATION") != RUNTIME_MARKER):
        raise RuntimeError("Code execution requires the explicitly configured isolated CPU Sandbox; no host fallback")
    # Root supervises the job; only a credential-free, unprivileged child runs
    # generated code. Refuse a container without a real unprivileged account.
    import pwd
    account = pwd.getpwnam("nobody")
    if account.pw_uid == 0 or account.pw_gid == 0:
        raise RuntimeError("Unprivileged execution account unavailable")
    return account.pw_uid, account.pw_gid


def child_limits(uid, gid):
    """Called after fork and before exec in this single-threaded CPU supervisor."""
    import resource
    os.setsid()
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
    resource.setrlimit(resource.RLIMIT_AS, (ADDRESS_SPACE_BYTES, ADDRESS_SPACE_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (OUTPUT_BYTES, OUTPUT_BYTES))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    # Set NPROC only after exec in _child_source: lowering it before setuid
    # can make Linux reject execve with EAGAIN (PF_NPROC_EXCEEDED).
    os.setgroups([])
    os.setgid(gid)
    os.setuid(uid)
    if os.geteuid() == 0:
        raise RuntimeError("Privilege drop failed")


def _child_source(case, nonce):
    # JSON string literals avoid shell interpolation and keep code/test text
    # separate. This standard HumanEval check is not an adversarial-code proof.
    return (
        "import os, resource\n"
        "resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))\n"
        "_trusted_write = os.write\n"
        "_scope = {}\n"
        f"exec(compile({case['code']!r}, '<candidate>', 'exec'), _scope)\n"
        f"exec(compile({case['test']!r}, '<original-tests>', 'exec'), _scope)\n"
        f"_scope['check'](_scope[{case['entry_point']!r}])\n"
        f"_trusted_write(1, {('CHECK_COMPLETED_' + nonce).encode()!r})\n"
    )


def _kill_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # The child can exit between wait(timeout) and killpg.


def run_case(case, uid, gid, *, popen=subprocess.Popen, clock=time.monotonic):
    """Execute only after the caller has passed require_isolated_runtime."""
    if popen is subprocess.Popen:
        verified_uid, verified_gid = require_isolated_runtime(explicitly_requested=True)
        if (uid, gid) != (verified_uid, verified_gid):
            raise RuntimeError("Execution account differs from the isolated runtime gate")
    started = clock()
    nonce = secrets.token_hex(24)
    marker = ("CHECK_COMPLETED_" + nonce).encode()
    # root-owned scratch prevents candidate writes to the supervisor's files;
    # the candidate still has its OS-wide /tmp, bounded by platform isolation.
    with tempfile.TemporaryDirectory(prefix="lfm-code-case-") as scratch:
        os.chmod(scratch, 0o755)
        program = Path(scratch) / "case.py"
        program.write_text(_child_source(case, nonce), encoding="utf-8")
        program.chmod(0o444)
        with tempfile.TemporaryFile() as captured:
            process = None
            timed_out = False
            try:
                process = popen(
                    [sys.executable, "-I", "-B", str(program)], cwd=scratch,
                    stdin=subprocess.DEVNULL, stdout=captured, stderr=captured,
                    env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "OMP_NUM_THREADS": "1"},
                    close_fds=True, preexec_fn=lambda: child_limits(uid, gid),
                )
                try:
                    code = process.wait(timeout=WALL_SECONDS)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    _kill_group(process)
                    code = process.wait(timeout=2)
            except (OSError, subprocess.SubprocessError) as error:
                return {"case_id": case["case_id"], "input_sha256": digest(case), "status": "infrastructure_error",
                        "passed": None, "elapsed_seconds": clock() - started,
                        "error_type": type(error).__name__, "error": str(error)[:1000]}
            finally:
                if process is not None and process.poll() is None:
                    _kill_group(process)
                    process.wait(timeout=2)
            captured.seek(0)
            output = captured.read(OUTPUT_BYTES + 1)
            passed = not timed_out and code == 0 and output.endswith(marker)
            clean = output[:-len(marker)] if output.endswith(marker) else output
            return {"case_id": case["case_id"], "input_sha256": digest(case),
                    "status": "passed" if passed else ("timeout" if timed_out else "failed"),
                    "passed": passed, "return_code": code, "elapsed_seconds": clock() - started,
                    "diagnostic_tail": clean[-2048:].decode("utf-8", errors="replace"),
                    "output_limit_reached": len(output) >= OUTPUT_BYTES}


def emit(payload):
    envelope = {"schema_version": 1, "payload": payload, "payload_sha256": digest(payload)}
    print("LFM_CODE_GRADE " + json.dumps(envelope, sort_keys=True, allow_nan=False), flush=True)


def run_job(job, *, deadline_epoch, explicitly_requested, execute=run_case, clock=time.time):
    cases = validate_job(job)
    if (not isinstance(deadline_epoch, (float, int)) or not math.isfinite(deadline_epoch)
            or not 10 < deadline_epoch - clock() <= MAX_LIFETIME_SECONDS):
        raise ValueError("A bounded absolute grading deadline is required")
    uid, gid = require_isolated_runtime(explicitly_requested=explicitly_requested)
    emit({"kind": "grading_start", "job_sha256": job["job_sha256"], "total_cases": len(cases),
          "implementation": IMPLEMENTATION, "official_full_harness_reproduction": False,
          "wall_seconds_per_program": WALL_SECONDS, "cpu_seconds_per_program": CPU_SECONDS,
          "address_space_bytes": ADDRESS_SPACE_BYTES, "network_policy_required": "block_all"})
    results = []
    for case in cases:
        if deadline_epoch - clock() < WALL_SECONDS + 10:
            emit({"kind": "grading_stopped_deadline", "job_sha256": job["job_sha256"],
                  "completed_cases": len(results), "total_cases": len(cases)})
            return 2
        result = execute(case, uid, gid)
        results.append(result)
        emit({"kind": "grading_result", "job_sha256": job["job_sha256"], **result})
    emit({"kind": "grading_complete", "job_sha256": job["job_sha256"], "completed_cases": len(results),
          "total_cases": len(cases), "results_sha256": digest(results),
          "has_infrastructure_errors": any(item["passed"] is None for item in results)})
    return 1 if any(item["passed"] is None for item in results) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--deadline-epoch", type=float, required=True)
    parser.add_argument("--isolated-modal-sandbox", action="store_true")
    args = parser.parse_args()
    path = Path(args.job)
    if path.stat().st_size > MAX_INPUT_BYTES:
        raise ValueError("Grading input exceeds one MiB")
    return run_job(json.loads(path.read_text()), deadline_epoch=args.deadline_epoch,
                   explicitly_requested=args.isolated_modal_sandbox)


if __name__ == "__main__":
    raise SystemExit(main())
