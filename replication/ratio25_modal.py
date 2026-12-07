"""Bounded 25% evaluation functions; importing this module deploys nothing."""
import hashlib
import json
from pathlib import Path
from decimal import Decimal

SPEC = {'gpu': 'A100-80GB', 'cpu': [4, 4], 'memory_mib': [131072, 131072],
        'execution_seconds': 43200, 'startup_seconds': 600, 'scaledown_seconds': 2,
        'cleanup_seconds': 120, 'retries': 0, 'max_containers': 6, 'min_containers': 0}
IMAGE_ID = 'im-kkPBL08aPkFveTcQeaBiHv'
VOLUMES = {'/model-cache': 'qwen3-score-hf-cache', '/prepared': 'qwen-two-seed-prepared-20261206',
           '/outputs': 'qwen-two-seed-results-20261206'}


def pricing(rates):
    hourly = Decimal(rates['gpu_hour_cost_a100_80gb']) + 4*Decimal(rates['cpu_hour_cost']) + 128*Decimal(rates['mem_gib_hour_cost'])
    gpu = hourly * 6 * Decimal(SPEC['execution_seconds']+SPEC['startup_seconds']+SPEC['scaledown_seconds'])/3600
    cpu_attempt = Decimal(rates['cpu_hour_cost_sandbox']) + 4*Decimal(rates['mem_gib_hour_cost_sandbox'])
    if cpu_attempt > Decimal('.26'):
        raise ValueError('Current coding-grader rate exceeds reserved attempt')
    ancillary = 20*Decimal(rates['volume_storage_gib_month_cost'])*Decimal(31)/30 + 20*Decimal(rates['egress_gib_cost'])
    if ancillary > Decimal(5):
        raise ValueError('Storage/egress allowance exceeded')
    total = gpu+Decimal('9.36')+Decimal(5)
    if total > Decimal(300):
        raise ValueError('Whole-attempt cost exceeds approved $300')
    return {'worker_hourly_usd': str(hourly), 'gpu_reserved_usd': str(gpu),
            'grading_reserved_usd': '9.36', 'ancillary_reserved_usd': '5',
            'reserved_usd': str(total), 'approved_cap_usd': '300'}


def validate_manifest(manifest):
    from replication.ratio25_protocol import inventory, PHASE
    rows = inventory()
    if manifest.get('phase') != PHASE or manifest.get('spec') != SPEC or manifest.get('inventory') != rows:
        raise ValueError('Phase, resources or scientific inventory changed')
    if len(rows) != 90 or len({r['identity'] for r in rows}) != 90:
        raise ValueError('Expected 90 unique evaluation identities')
    if any(r['kind'] != 'evaluation' or r['config']['compression_ratio'] != .25 for r in rows):
        raise ValueError('Only 25% evaluation authorized')
    groups = {f"{r['calibration']}_{r['seed']}" for r in rows}
    if set(manifest['groups']) != groups or len(groups) != 6:
        raise ValueError('Expected six groups')
    for key, ids in manifest['groups'].items():
        expected = [r['identity'] for r in rows if f"{r['calibration']}_{r['seed']}" == key]
        if ids != expected or len(ids) != 15:
            raise ValueError('Unexpected group workload')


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
    from replication.ratio25_protocol import OUTPUT_ROOT, group_root, receipt_root
    from replication.volume_commit import VolumeCommitBridge
    from replication.modal_continuation import terminate_process_tree
    entered = time.monotonic()
    raw = Path('/control/ratio25_manifest.json').read_bytes()
    manifest = json.loads(raw)
    if authorization.get('manifest_sha256') != hashlib.sha256(raw).hexdigest() or authorization.get('group') != key or authorization.get('status') != 'reserved_before_submit':
        raise ValueError('Missing exact attempt reservation')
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
    atomic_json(status_path, status)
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
               QWEN_BATCH_CHECKPOINT_ROOT=str(Path(group_root(calibration,seed))/'batch_checkpoints'),
               **bridge.environment)
    child = '/.uv/.venv/bin/python'
    process = None
    try:
        subprocess.run([child,'-u','-m','replication.volume_commit','--self-test'],cwd='/experiment',env=env,check=True,timeout=60)
        deadline = time.time()+remaining(entered,time.monotonic())
        status['internal_deadline'] = deadline
        atomic_json(status_path,status)
        command = [child,'-u','-m','replication.ratio25_supervisor','--calibration',calibration,'--seed',str(seed),
                   '--deadline',str(deadline),'--receipts',str(receipt_root(calibration,seed))]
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
    app = modal.App('qwen-two-seed-25-20261207')
    image = modal.Image.from_id(IMAGE_ID)
    for name, sha in source.items():
        path = Path(root)/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError('Deployment source changed: '+name)
        image = image.add_local_file(str(path),'/experiment/'+name,copy=False)
    image = image.add_local_file(str(manifest_path),'/control/ratio25_manifest.json',copy=False)
    volumes = {mount: modal.Volume.from_name(name,create_if_missing=False) for mount,name in VOLUMES.items()}
    function = app.function(name='evaluate_25',image=image,gpu=SPEC['gpu'],cpu=tuple(SPEC['cpu']),
        memory=tuple(SPEC['memory_mib']),startup_timeout=SPEC['startup_seconds'],timeout=SPEC['execution_seconds'],
        retries=0,max_containers=6,min_containers=0,scaledown_window=2,volumes=volumes,secrets=[])(run_group)
    return app,function
