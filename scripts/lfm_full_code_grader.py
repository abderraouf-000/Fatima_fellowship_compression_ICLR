"""Separate full-study CPU supervisor; no cloud launches or host fallback.

Admission of saved study artifacts belongs to a separate launcher. This runner
accepts only sealed jobs, preserves the original pilot gates unchanged, and
reuses its unprivileged, resource-limited per-program execution implementation.
The future launcher MUST enforce network blocking, no secrets/volumes/GPU and
a 4000-second provider whole-resource lifetime with hard CPU/RAM limits.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import lfm_pilot_code_grader as pilot

KIND = "lfm_full_humaneval_code_grading"
MAX_CASES = 656
MAX_INPUT_BYTES = 4 * 1024**2
MAX_LIFETIME_SECONDS = 4000
REVISION = "6d43fb980f9fee3c892a914eda09951f772ad10d"


def validate_job(job):
    if not isinstance(job, dict) or set(job) != {
        "schema_version", "kind", "evaluator_revision", "cases",
        "study_bundle_sha256", "job_sha256"
    }:
        raise ValueError("Unexpected full-study job fields")
    if job["schema_version"] != 1 or job["kind"] != KIND:
        raise ValueError("Wrong full-study schema/kind")
    if job["evaluator_revision"] != REVISION:
        raise ValueError("Wrong original test revision")
    if not isinstance(job["study_bundle_sha256"], str) or not pilot.re.fullmatch(
        r"[a-f0-9]{64}", job["study_bundle_sha256"]
    ):
        raise ValueError("Missing verified study bundle identity")
    payload = {k: v for k, v in job.items() if k != "job_sha256"}
    if job["job_sha256"] != pilot.digest(payload):
        raise ValueError("Full-study checksum mismatch")
    if len(json.dumps(job, ensure_ascii=False).encode()) > MAX_INPUT_BYTES:
        raise ValueError("Full-study input too large")
    cases = job["cases"]
    if not isinstance(cases, list) or not 1 <= len(cases) <= MAX_CASES:
        raise ValueError("Expected 1 to 656 cases")
    seen = set()
    for case in cases:
        # Reuse strict case validation, not the pilot bundle admission gate.
        single = {"schema_version": 1, "kind": "lfm_protocol_pilot_code_grading",
                  "evaluator_revision": REVISION, "cases": [case]}
        single["job_sha256"] = pilot.digest(single)
        pilot.validate_job(single)
        if case["case_id"] in seen:
            raise ValueError("Duplicate full-study case")
        seen.add(case["case_id"])
    return cases


def run_job(job, *, deadline_epoch, explicitly_requested, execute=None, clock=time.time):
    cases = validate_job(job)
    if (isinstance(deadline_epoch, bool) or not isinstance(deadline_epoch, (int, float))
            or not math.isfinite(deadline_epoch)
            or not 10 < deadline_epoch - clock() <= MAX_LIFETIME_SECONDS):
        raise ValueError("Bounded absolute deadline required")
    uid, gid = pilot.require_isolated_runtime(explicitly_requested=explicitly_requested)
    execute = pilot.run_case if execute is None else execute
    anchor = {"job_sha256": job["job_sha256"], "total_cases": len(cases),
              "study_bundle_sha256": job["study_bundle_sha256"]}
    pilot.emit({"kind": "grading_start", **anchor,
                "implementation": pilot.IMPLEMENTATION,
                "official_full_harness_reproduction": False})
    results = []
    for case in cases:
        if deadline_epoch - clock() < pilot.WALL_SECONDS + 10:
            pilot.emit({"kind": "grading_stopped_deadline", **anchor,
                        "completed_cases": len(results)})
            return 2
        result = execute(case, uid, gid)
        results.append(result)
        pilot.emit({"kind": "grading_result", **anchor, **result})
    errors = any(r["passed"] is None for r in results)
    pilot.emit({"kind": "grading_complete", **anchor,
                "completed_cases": len(results), "results_sha256": pilot.digest(results),
                "has_infrastructure_errors": errors})
    return 1 if errors else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--deadline-epoch", required=True, type=float)
    parser.add_argument("--isolated-modal-sandbox", action="store_true")
    args = parser.parse_args()
    # Bounded read even if a supplied file grows after stat.
    with Path(args.job).open("rb") as handle:
        data = handle.read(MAX_INPUT_BYTES + 1)
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError("Full-study input too large")
    return run_job(json.loads(data), deadline_epoch=args.deadline_epoch,
                   explicitly_requested=args.isolated_modal_sandbox)


def verify_log(job, stdout):
    """Recover only complete, exact-job supervisor evidence; no silent retries."""
    cases = validate_job(job)
    if not isinstance(stdout, str) or len(stdout.encode()) > 8 * 1024**2:
        raise ValueError('Oversized grading log')
    rows = []
    for line in stdout.splitlines():
        if not line.startswith('LFM_CODE_GRADE '):
            continue
        envelope = json.loads(line.removeprefix('LFM_CODE_GRADE '))
        if (set(envelope) != {'schema_version','payload','payload_sha256'}
                or envelope['schema_version'] != 1
                or pilot.digest(envelope['payload']) != envelope['payload_sha256']):
            raise ValueError('Corrupt grading log')
        rows.append(envelope['payload'])
    if len(rows) != len(cases)+2:
        raise ValueError('Incomplete/duplicate grading log; preserve partials')
    for row in rows:
        if (row.get('job_sha256') != job['job_sha256']
                or row.get('study_bundle_sha256') != job['study_bundle_sha256']
                or row.get('total_cases') != len(cases)):
            raise ValueError('Wrong grading job/bundle')
    start,end = rows[0],rows[-1]
    if (start.get('kind') != 'grading_start' or start.get('implementation') != pilot.IMPLEMENTATION
            or start.get('official_full_harness_reproduction') is not False
            or end.get('kind') != 'grading_complete' or end.get('completed_cases') != len(cases)):
        raise ValueError('Incomplete grading protocol')
    results=[]
    for row,case in zip(rows[1:-1],cases):
        if (row.get('kind') != 'grading_result' or row.get('case_id') != case['case_id']
                or row.get('input_sha256') != pilot.digest(case)):
            raise ValueError('Grade not bound to exact saved program/test')
        result={k:v for k,v in row.items() if k not in {
            'kind','job_sha256','study_bundle_sha256','total_cases'}}
        if result.get('status') not in ('passed','failed','timeout','infrastructure_error'):
            raise ValueError('Unknown grading status')
        wanted={'passed':True,'failed':False,'timeout':False,'infrastructure_error':None}[result['status']]
        if result.get('passed') is not wanted:
            raise ValueError('Inconsistent grading status')
        results.append(result)
    if (end.get('results_sha256') != pilot.digest(results)
            or end.get('has_infrastructure_errors') is not any(r['passed'] is None for r in results)):
        raise ValueError('Grading aggregate mismatch')
    return results


if __name__ == "__main__":
    raise SystemExit(main())
