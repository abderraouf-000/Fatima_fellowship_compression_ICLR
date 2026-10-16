"""Offline supervisor tests: never execute generated programs on this host."""
import copy
import pytest
from scripts import lfm_full_code_grader as full
from scripts import lfm_pilot_code_grader as pilot


def job(n=324):
    data = dict(schema_version=1, kind=full.KIND, evaluator_revision=full.REVISION,
                study_bundle_sha256="a" * 64, cases=[dict(
                    case_id=f"humaneval_{i}_unpruned", item_id=f"humaneval_{i}",
                    response_sha256="b" * 64, code="def f(): return 1",
                    test="def check(f): assert f() == 1", entry_point="f") for i in range(n)])
    return seal(data)


def seal(data):
    data["job_sha256"] = pilot.digest({k:v for k,v in data.items() if k != "job_sha256"})
    return data


def test_capacity_and_legacy_limits_unchanged():
    assert len(full.validate_job(job(656))) == 656
    assert pilot.MAX_CASES == 8 and pilot.MAX_LIFETIME_SECONDS == 600
    for n in (0, 657):
        with pytest.raises(ValueError): full.validate_job(job(n))


def test_tamper_duplicate_and_identity():
    j = job(2); j["cases"][0]["code"] += "#tamper"
    with pytest.raises(ValueError): full.validate_job(j)
    j = job(2); j["cases"][1] = copy.deepcopy(j["cases"][0])
    with pytest.raises(ValueError): full.validate_job(seal(j))
    j = job(1); j["study_bundle_sha256"] = ""
    with pytest.raises(ValueError): full.validate_job(seal(j))


def test_no_host_execution(monkeypatch):
    monkeypatch.setattr(pilot.platform, "system", lambda: "Darwin")
    with pytest.raises(RuntimeError, match="no host fallback"):
        full.run_job(job(1), deadline_epoch=100, clock=lambda:0, explicitly_requested=True,
                     execute=lambda *a: pytest.fail("Must never execute"))


@pytest.mark.parametrize("deadline", [True, float("inf"), float("nan"), 10, 4001])
def test_invalid_deadlines(deadline):
    with pytest.raises(ValueError):
        full.run_job(job(1), deadline_epoch=deadline, clock=lambda:0, explicitly_requested=False)


def test_mocked_completion_and_deadline(monkeypatch):
    emitted = []
    monkeypatch.setattr(pilot, "require_isolated_runtime", lambda **kw:(1,1))
    monkeypatch.setattr(pilot, "emit", emitted.append)
    def fake(case, uid, gid):
        return {"case_id":case["case_id"], "passed":False}
    assert full.run_job(job(324), deadline_epoch=4000, clock=lambda:0,
                        explicitly_requested=True, execute=fake) == 0
    assert emitted[-1]["completed_cases"] == 324
    ticks = iter([0, 3990])
    assert full.run_job(job(1), deadline_epoch=4000, clock=lambda:next(ticks),
                        explicitly_requested=True, execute=fake) == 2
    assert emitted[-1]["completed_cases"] == 0


def test_full_log_roundtrip_and_tamper(monkeypatch):
    import json
    lines=[]
    monkeypatch.setattr(pilot,'require_isolated_runtime',lambda **kw:(1,1))
    def emit(payload):
        lines.append('LFM_CODE_GRADE '+json.dumps(dict(schema_version=1,payload=payload,payload_sha256=pilot.digest(payload))))
    monkeypatch.setattr(pilot,'emit',emit)
    j=job(3)
    def fake(c,*args):
        return dict(case_id=c['case_id'],input_sha256=pilot.digest(c),status='failed',passed=False)
    full.run_job(j,deadline_epoch=4000,clock=lambda:0,explicitly_requested=True,execute=fake)
    assert len(full.verify_log(j,'\n'.join(lines)))==3
    for broken in [lines[:-1],lines+lines[-1:],lines[:1]+list(reversed(lines[1:-1]))+lines[-1:]]:
        with pytest.raises(ValueError): full.verify_log(j,'\n'.join(broken))
