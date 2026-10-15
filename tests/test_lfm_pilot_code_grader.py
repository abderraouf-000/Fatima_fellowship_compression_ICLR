"""Host tests never execute a generated or fixture program; Popen is mocked."""

import ast
import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import lfm_pilot_code_grader as grader


def case(index=0):
    return {"case_id": f"humaneval_0_reap_{index}", "item_id": "humaneval_0", "response_sha256": "a" * 64,
            "code": "def answer(): return 42", "test": "def check(candidate): assert candidate() == 42", "entry_point": "answer"}


def job(count=2):
    payload = {"schema_version": 1, "kind": "lfm_protocol_pilot_code_grading",
               "evaluator_revision": "6d43fb980f9fee3c892a914eda09951f772ad10d", "cases": [case(i) for i in range(count)]}
    return {**payload, "job_sha256": grader.digest(payload)}


def reseal(value):
    value["job_sha256"] = grader.digest({k: v for k, v in value.items() if k != "job_sha256"})
    return value


def test_valid_job_and_eight_case_ceiling():
    assert len(grader.validate_job(job(8))) == 8
    for count in (0, 9):
        with pytest.raises(ValueError):
            grader.validate_job(job(count))


@pytest.mark.parametrize("field,value", [
    ("case_id", "../escape"), ("item_id", ""), ("response_sha256", "not-a-digest"),
    ("entry_point", "answer();danger()"), ("entry_point", ""),
    ("code", ""), ("code", "x" * 65537), ("test", 42),
])
def test_reject_malformed_cases(field, value):
    payload = job()
    payload["cases"][0][field] = value
    with pytest.raises(ValueError):
        grader.validate_job(reseal(payload))


def test_reject_tampered_duplicate_or_unknown_protocol():
    payload = job()
    payload["cases"][0]["code"] += "\n# changed"
    with pytest.raises(ValueError, match="checksum"):
        grader.validate_job(payload)
    payload = job()
    payload["cases"][1] = copy.deepcopy(payload["cases"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        grader.validate_job(reseal(payload))
    payload = job()
    payload["evaluator_revision"] = "0" * 40
    with pytest.raises(ValueError, match="revision"):
        grader.validate_job(reseal(payload))


def test_host_execution_gate_fails_before_program_creation(monkeypatch, tmp_path):
    monkeypatch.setattr(grader.platform, "system", lambda: "Darwin")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="no host fallback"):
        grader.run_case(case(), 65534, 65534)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("requested,system,uid,marker", [
    (False, "Linux", 0, grader.RUNTIME_MARKER),
    (True, "Darwin", 0, grader.RUNTIME_MARKER),
    (True, "Linux", 501, grader.RUNTIME_MARKER),
    (True, "Linux", 0, ""),
])
def test_runtime_gate_needs_all_constraints(monkeypatch, requested, system, uid, marker):
    monkeypatch.setattr(grader.platform, "system", lambda: system)
    monkeypatch.setattr(grader.os, "geteuid", lambda: uid)
    monkeypatch.setenv("LFM_CODE_GRADER_ISOLATION", marker)
    with pytest.raises(RuntimeError):
        grader.require_isolated_runtime(explicitly_requested=requested)


def test_resource_limits_and_privilege_drop_are_all_required(monkeypatch):
    import resource
    limits, actions = {}, []
    monkeypatch.setattr(resource, "setrlimit", lambda key, value: limits.update({key: value}))
    monkeypatch.setattr(grader.os, "setsid", lambda: actions.append("new_session"))
    monkeypatch.setattr(grader.os, "setgroups", lambda groups: actions.append(("groups", groups)))
    monkeypatch.setattr(grader.os, "setgid", lambda gid: actions.append(("gid", gid)))
    monkeypatch.setattr(grader.os, "setuid", lambda uid: actions.append(("uid", uid)))
    monkeypatch.setattr(grader.os, "geteuid", lambda: 65534)
    grader.child_limits(65534, 65534)
    assert limits[resource.RLIMIT_CPU] == (2, 2)
    assert limits[resource.RLIMIT_AS] == (256 * 1024**2,) * 2
    assert limits[resource.RLIMIT_FSIZE] == (1024**2,) * 2
    assert resource.RLIMIT_NPROC not in limits
    assert limits[resource.RLIMIT_CORE] == (0, 0)
    assert limits[resource.RLIMIT_NOFILE] == (32, 32)
    assert actions == ["new_session", ("groups", []), ("gid", 65534), ("uid", 65534)]


def test_no_fork_limit_is_set_after_exec_before_candidate():
    source = grader._child_source(case(), "nonce")
    tree = ast.parse(source)  # Inspect only; never execute on host.
    assert ast.unparse(tree.body[1]) == "resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))"
    assert source.index("RLIMIT_NPROC") < source.index("<candidate>")


def test_already_exited_process_group_is_not_infrastructure_failure(monkeypatch):
    def gone(*args):
        raise ProcessLookupError()
    monkeypatch.setattr(grader.os, "killpg", gone)
    result = grader.run_case(case(), 65534, 65534, popen=simulated_process("timeout", []))
    assert result["status"] == "timeout" and result["passed"] is False


def simulated_process(mode, captured_calls):
    def factory(command, **kwargs):
        captured_calls.append((command, kwargs))
        # Inspect only literal AST fields. Never execute this Python file.
        tree = ast.parse(Path(command[-1]).read_text())
        marker = tree.body[-1].value.args[1].value
        if mode == "pass":
            kwargs["stdout"].write(b"candidate-output\n" + marker)
        elif mode == "exit_zero_without_check":
            kwargs["stdout"].write(b"early exit")
        state = {"code": None}
        def wait(timeout):
            if mode == "timeout" and state["code"] is None:
                state["code"] = -9
                raise subprocess.TimeoutExpired(command, timeout)
            state["code"] = state["code"] if state["code"] is not None else (1 if mode == "failure" else 0)
            return state["code"]
        return SimpleNamespace(pid=987654321, wait=wait, poll=lambda: state["code"])
    return factory


@pytest.mark.parametrize("mode,status,passed", [
    ("pass", "passed", True), ("failure", "failed", False),
    ("exit_zero_without_check", "failed", False), ("timeout", "timeout", False),
])
def test_case_results_use_check_completion_and_bounded_dispatch(monkeypatch, mode, status, passed):
    calls, killed = [], []
    monkeypatch.setattr(grader.os, "killpg", lambda pid, sig: killed.append(pid))
    result = grader.run_case(case(), 65534, 65534, popen=simulated_process(mode, calls))
    assert result["status"] == status and result["passed"] is passed
    assert result["input_sha256"] == grader.digest(case())
    command, kwargs = calls[0]
    assert command[1:3] == ["-I", "-B"]
    assert set(kwargs["env"]) == {"PATH", "LANG", "OMP_NUM_THREADS"}
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["close_fds"] is True and callable(kwargs["preexec_fn"])
    assert bool(killed) == (mode == "timeout")
    assert "CHECK_COMPLETED_" not in result["diagnostic_tail"]


def test_spawn_failure_is_infrastructure_not_incorrect_answer():
    def fail(*args, **kwargs):
        raise OSError("isolated runtime unavailable")
    result = grader.run_case(case(), 65534, 65534, popen=fail)
    assert result["status"] == "infrastructure_error" and result["passed"] is None


def logs(capsys):
    lines = capsys.readouterr().out.splitlines()
    envelopes = [json.loads(line.removeprefix("LFM_CODE_GRADE ")) for line in lines]
    assert all(item["payload_sha256"] == grader.digest(item["payload"]) for item in envelopes)
    return [item["payload"] for item in envelopes]


def test_job_emits_incremental_durable_log_records(monkeypatch, capsys):
    monkeypatch.setattr(grader, "require_isolated_runtime", lambda **kwargs: (65534, 65534))
    def fake(case, uid, gid):
        return {"case_id": case["case_id"], "input_sha256": grader.digest(case), "status": "passed", "passed": True}
    assert grader.run_job(job(), deadline_epoch=100, explicitly_requested=True, execute=fake, clock=lambda: 0) == 0
    output = logs(capsys)
    assert [x["kind"] for x in output] == ["grading_start", "grading_result", "grading_result", "grading_complete"]
    assert output[-1]["completed_cases"] == 2 and output[-1]["has_infrastructure_errors"] is False


def test_job_preserves_partial_progress_at_deadline(monkeypatch, capsys):
    monkeypatch.setattr(grader, "require_isolated_runtime", lambda **kwargs: (65534, 65534))
    moments = iter([0, 0, 16])
    attempted = []
    def fake(case, uid, gid):
        attempted.append(case["case_id"])
        return {"case_id": case["case_id"], "passed": False, "status": "failed"}
    assert grader.run_job(job(), deadline_epoch=20, explicitly_requested=True, execute=fake, clock=lambda: next(moments)) == 2
    assert len(attempted) == 1
    output = logs(capsys)
    assert output[-1]["kind"] == "grading_stopped_deadline" and output[-1]["completed_cases"] == 1


@pytest.mark.parametrize("deadline", [0, 10, 601, float("inf"), float("nan")])
def test_unbounded_deadline_rejected_before_execution(deadline):
    with pytest.raises(ValueError, match="bounded"):
        grader.run_job(job(), deadline_epoch=deadline, explicitly_requested=False, clock=lambda: 0)
