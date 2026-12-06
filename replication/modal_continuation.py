"""Existing-image deployment builder. Nothing deploys on import."""
import hashlib
import json
from pathlib import Path
from replication.execution_spec import (EXECUTION_SPEC, EXECUTION_SECONDS, OVERLAY_PATHS,
    remaining_execution_seconds, remaining_outer_seconds, validate_execution_spec, validate_attempt_label)

ROOT = Path(__file__).resolve().parents[1]


def descendant_pids(root_pid, proc_root=Path('/proc')):
    parents = {}
    for entry in proc_root.iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            fields = (entry/'stat').read_text().rsplit(')', 1)[1].split()
            parents[int(entry.name)] = int(fields[1])
        except (OSError, ValueError, IndexError):
            continue
    found = {root_pid}
    while True:
        expanded = found | {pid for pid, parent in parents.items() if parent in found}
        if expanded == found:
            return sorted(found, reverse=True)
        found = expanded


def terminate_process_tree(process):
    """Workers create independent sessions; terminating only the supervisor leaks them."""
    import os, signal, subprocess
    pids = descendant_pids(process.pid)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in pids:
            for send in (os.killpg, os.kill):
                try:
                    send(pid, sig)
                except ProcessLookupError:
                    pass
        try:
            process.wait(timeout=20 if sig == signal.SIGTERM else 10)
        except subprocess.TimeoutExpired:
            pass


def _run_impl(key, authorization, seconds=EXECUTION_SECONDS):
    import os, signal, subprocess, threading, time
    import modal
    # This is deliberately independent of reservation, deployment or queue time.
    entered_monotonic = time.monotonic()
    entered_at = time.time()
    if authorization.get('status') != 'reserved_before_submit' or authorization.get('group') != key:
        raise ValueError('Missing group reservation')
    validate_execution_spec(authorization.get('execution_spec'))
    if seconds != EXECUTION_SECONDS or authorization.get('max_seconds') != seconds:
        raise ValueError('Lifetime reservation mismatch')
    raw = Path('/control/manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != authorization['manifest_sha256']:
        raise ValueError('Manifest mismatch')
    manifest = json.loads(raw)
    attempt=manifest.get('attempt_label','continuation_02')
    validate_attempt_label(attempt)
    validate_execution_spec(manifest.get('execution_spec'))
    if manifest['group_runtime_seconds'][key] != seconds or not manifest['groups'][key]['missing']:
        raise ValueError('Unfrozen or empty continuation')
    for name, digest in authorization['source'].items():
        if hashlib.sha256((Path('/experiment')/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Runtime source mismatch: '+name)
    outputs = modal.Volume.from_name('qwen-two-seed-results-20261206', create_if_missing=False)
    remaining = remaining_execution_seconds(entered_monotonic, time.monotonic())
    if remaining < 120:
        raise TimeoutError('Execution startup consumed worker execution window')
    deadline = time.time()+remaining
    env = dict(os.environ, PYTHONPATH='/prepared/antlr411:/prepared/runtime_v2:/experiment',
               HF_HOME='/prepared/hf', HF_DATASETS_CACHE='/prepared/hf/datasets', HF_MODULES_CACHE='/prepared/hf/modules',
               HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', HF_ALLOW_CODE_EVAL='1',
               QWEN_REPLICATION_GPU_WORKER='authorized-cloud-worker', PYTHONDONTWRITEBYTECODE='1',
               QWEN_BATCH_CHECKPOINT_ROOT='/outputs/qwen-two-seed-20261206/batch_checkpoints')
    command = ['/.uv/.venv/bin/python', '-u', '-m', 'replication.continuation_runtime',
               '--manifest', '/control/manifest.json', '--sha256', authorization['manifest_sha256'],
               '--group', key, '--deadline', str(deadline)]
    if authorization.get('approve_interrupted'):
        command.append('--approve-interrupted')
    from replication.protocol import atomic_json
    status_path = Path('/outputs/qwen-two-seed-20261206/receipts')/(key+'.'+attempt+'.execution.json')
    status = dict(group=key, entered_at=entered_at, internal_deadline=deadline,
                  provider_execution_seconds=seconds, status='running')
    atomic_json(status_path, status)
    outputs.commit()
    from replication.volume_commit import VolumeCommitBridge
    bridge = VolumeCommitBridge(outputs.commit)
    env.update(bridge.environment)
    stop = threading.Event()
    def flush():
        while not stop.wait(300):
            bridge.commit()
    threading.Thread(target=flush, daemon=True).start()
    process = None
    try:
        # Exercise the exact evaluation interpreter and its real environment
        # before admission hashes, model loading or generation consume GPU time.
        subprocess.run([command[0],'-u','-m','replication.volume_commit','--self-test'],
                       cwd='/experiment',env=env,check=True,timeout=60)
        remaining = remaining_execution_seconds(entered_monotonic, time.monotonic())
        if remaining < 120:
            raise TimeoutError('No execution time remains after initial commit')
        process = subprocess.Popen(command, cwd='/experiment', env=env, start_new_session=True)
        try:
            code = process.wait(timeout=remaining_outer_seconds(entered_monotonic, time.monotonic()))
        except subprocess.TimeoutExpired:
            terminate_process_tree(process)
            raise
        if code:
            raise subprocess.CalledProcessError(code, command)
        status.update(status='generation_complete', finished_at=time.time())
    except BaseException as error:
        if process is not None and process.poll() is None:
            terminate_process_tree(process)
        status.update(status='failed', finished_at=time.time(), error=repr(error))
        raise
    finally:
        stop.set()
        atomic_json(status_path, status)
        try:
            bridge.commit()
        finally:
            bridge.close()
    return {'group': key, 'generation': 'complete', 'coding_grading': 'pending'}


def _resume(key, authorization):
    return _run_impl(key, authorization)


def build_deployment(original_source_root, manifest_path, source):
    import modal
    attempt=json.loads(Path(manifest_path).read_bytes()).get('attempt_label','continuation_02')
    validate_attempt_label(attempt)
    app = modal.App('qwen-two-seed-'+attempt.replace('_','-'))
    image = modal.Image.from_id('im-kkPBL08aPkFveTcQeaBiHv')
    for name, digest in source.items():
        path = (ROOT if name in OVERLAY_PATHS else Path(original_source_root))/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('Local deployment source mismatch')
        image = image.add_local_file(str(path), '/experiment/'+name, copy=False)
    image = image.add_local_file(str(manifest_path), '/control/manifest.json', copy=False)
    volumes = {mount: modal.Volume.from_name(name, create_if_missing=False) for mount, name in
               {'/model-cache': 'qwen3-score-hf-cache', '/prepared': 'qwen-two-seed-prepared-20261206',
                '/outputs': 'qwen-two-seed-results-20261206'}.items()}
    spec = EXECUTION_SPEC
    function = app.function(name='resume', image=image, gpu=spec['gpu'], cpu=tuple(spec['cpu']),
                            memory=tuple(spec['memory_mib']), startup_timeout=spec['startup_seconds'],
                            timeout=spec['execution_seconds'], retries=spec['retries'],
                            max_containers=spec['max_containers'], min_containers=spec['min_containers'],
                            scaledown_window=spec['scaledown_seconds'], volumes=volumes, secrets=[])(_resume)
    return app, {EXECUTION_SECONDS: function}
