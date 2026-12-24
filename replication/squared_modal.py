"""Bounded two-worker deployment reusing the archived image. No calls on import."""
import hashlib
import json
from pathlib import Path

from replication.ratio25_modal import IMAGE_ID,VOLUMES
from replication.squared_reap import EXECUTION_SECONDS, STARTUP_SECONDS, PHASE

SPEC = dict(gpu='A100-80GB', cpu=[4,4], memory_mib=[131072,131072],
            execution_seconds=EXECUTION_SECONDS, startup_seconds=STARTUP_SECONDS,
            scaledown_seconds=2, cleanup_seconds=120, retries=0, max_containers=2, min_containers=0)


def validate_manifest(manifest):
    from replication.squared_reap import inventory, PHASE
    rows=inventory()
    groups={f'codealpaca_{s}':[r['identity'] for r in rows if r['seed']==s] for s in (1005,1006)}
    if (manifest.get('phase')!=PHASE or manifest.get('spec')!=SPEC or
        manifest.get('inventory')!=rows or manifest.get('groups')!=groups
        or len({r['identity'] for r in rows})!=8 or any(len(v)!=4 for v in groups.values())
        or manifest.get('image')!=IMAGE_ID or manifest.get('volumes')!=VOLUMES):
        raise ValueError('Unrecognized squared REAP plan')
    if any(r['config']['calibrate'] or r['config']['pruning_strategy']!='reap_squared' for r in rows):
        raise ValueError('Only squared REAP evaluation is allowed')


def remaining(started, now, cleanup=True):
    if now < started:
        raise ValueError('Clock moved backwards')
    return SPEC['execution_seconds']-(now-started)-(SPEC['cleanup_seconds'] if cleanup else 60)


def run_group(key, authorization):
    import os
    import subprocess
    import time
    import threading
    import modal
    from replication.protocol import atomic_json
    from replication.squared_reap import PHASE, group
    OUTPUT_ROOT = "/outputs/"+PHASE
    from replication.volume_commit import VolumeCommitBridge
    from replication.modal_continuation import terminate_process_tree
    entered = time.monotonic()
    raw = Path('/control/squared_manifest.json').read_bytes()
    manifest = json.loads(raw)
    if authorization.get('manifest_sha256') != hashlib.sha256(raw).hexdigest() or authorization.get('group') != key or authorization.get('status') != 'reserved_before_submit':
        raise ValueError('Missing exact attempt reservation')
    # Modal can auto-import the parent package outside the explicit file overlay.
    # Read the reference JSON from the same checksum-verified overlay as the child.
    from replication import ratio25_protocol, squared_reap
    ratio25_protocol.REFS_PATH = Path('/experiment/replication/ratio25_calibration_refs.json')
    squared_reap.ROOT = Path('/experiment')
    validate_manifest(manifest)
    if key not in manifest['groups'] or authorization.get('source') != manifest['source']:
        raise ValueError('Group or source authorization mismatch')
    for name, sha in manifest['source'].items():
        if hashlib.sha256((Path('/experiment')/name).read_bytes()).hexdigest() != sha:
            raise ValueError('Runtime source mismatch: '+name)
    calibration, seed = key.rsplit('_', 1)
    seed = int(seed)
    output = modal.Volume.from_name(VOLUMES['/outputs'], create_if_missing=False)
    status_path = Path(OUTPUT_ROOT)/'executions'/(key+'.json')
    if status_path.exists():
        raise ValueError('Group already entered; no automatic repeat')
    status = {'phase': manifest['phase'], 'group': key, 'status': 'running', 'entered_at': time.time(),
              'provider_execution_seconds': SPEC['execution_seconds'], 'manifest_sha256': authorization['manifest_sha256']}
    status_path.parent.mkdir(parents=True,exist_ok=True)
    with status_path.open('x') as handle:
        json.dump(status,handle)
    output.commit()
    bridge = VolumeCommitBridge(output.commit)
    stop = threading.Event()
    def flush():
        while not stop.wait(300):
            bridge.commit()
    threading.Thread(target=flush, daemon=True).start()
    env = dict(os.environ, PYTHONPATH='/prepared/antlr411:/prepared/runtime_v2:/experiment',
               HF_HOME='/prepared/hf', HF_DATASETS_CACHE='/prepared/hf/datasets', HF_MODULES_CACHE='/prepared/hf/modules',
               HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', HF_ALLOW_CODE_EVAL='1',
               QWEN_REPLICATION_GPU_WORKER='authorized-cloud-worker', PYTHONDONTWRITEBYTECODE='1',
               QWEN_SQUARED_WORKER=PHASE, QWEN_BATCH_CHECKPOINT_ROOT=str(group(seed)/"batch_checkpoints"),
               **bridge.environment)
    child = '/.uv/.venv/bin/python'
    process = None
    try:
        subprocess.run([child,'-u','-m','replication.volume_commit','--self-test'],cwd='/experiment',env=env,check=True,timeout=60)
        deadline = time.time()+remaining(entered,time.monotonic())
        status['internal_deadline'] = deadline
        atomic_json(status_path,status)
        command = [child,'-u','-m','replication.squared_worker','--seed',str(seed),
                   '--deadline',str(deadline)]
        process = subprocess.Popen(command,cwd='/experiment',env=env,start_new_session=True)
        code = process.wait(timeout=max(1,remaining(entered,time.monotonic(),cleanup=False)))
        if code:
            raise subprocess.CalledProcessError(code,command)
        status.update(status='generation_complete',finished_at=time.time())
    except BaseException as error:
        if process is not None and process.poll() is None:
            terminate_process_tree(process)
        status.update(status='failed',finished_at=time.time(),error=repr(error))
        raise
    finally:
        stop.set()
        atomic_json(status_path,status)
        try:
            bridge.commit()
        finally:
            bridge.close()
    return status


def build_deployment(root, manifest_path, source):
    import modal
    app = modal.App(PHASE)
    image = modal.Image.from_id(IMAGE_ID)
    for name, sha in source.items():
        path = Path(root)/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError('Deployment source changed: '+name)
        image = image.add_local_file(str(path),'/experiment/'+name,copy=False)
    image = image.add_local_file(str(manifest_path),'/control/squared_manifest.json',copy=False)
    volumes = {mount: modal.Volume.from_name(name,create_if_missing=False) for mount,name in VOLUMES.items()}
    function = app.function(name='evaluate_squared',image=image,gpu=SPEC['gpu'],cpu=tuple(SPEC['cpu']),
        memory=tuple(SPEC['memory_mib']),startup_timeout=SPEC['startup_seconds'],timeout=SPEC['execution_seconds'],
        retries=0,max_containers=2,min_containers=0,scaledown_window=2,volumes=volumes,secrets=[])(run_group)
    return app,function
