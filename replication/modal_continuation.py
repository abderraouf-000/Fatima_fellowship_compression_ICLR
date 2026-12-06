"""Existing-image deployment builder. Nothing deploys on import."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def _run_impl(key, authorization, seconds):
    import os, subprocess, threading, time
    import modal
    if authorization.get('status')!='reserved_before_submit' or authorization.get('group')!=key:
        raise ValueError('Missing group reservation')
    if authorization.get('max_seconds')!=seconds:
        raise ValueError('Lifetime reservation mismatch')
    raw=Path('/control/manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=authorization['manifest_sha256']:
        raise ValueError('Manifest mismatch')
    manifest=json.loads(raw)
    if manifest['group_runtime_seconds'][key]!=seconds or not manifest['groups'][key]['missing']:
        raise ValueError('Unfrozen or empty continuation')
    for name,digest in authorization['source'].items():
        if hashlib.sha256((Path('/experiment')/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Runtime source mismatch: '+name)
    outputs=modal.Volume.from_name('qwen-two-seed-results-20261206',create_if_missing=False)
    # The reservation also supplies a fixed wall-clock stop, so an unexpectedly
    # delayed invocation cannot silently extend the intended attempt window.
    remaining=min(seconds-60, authorization['absolute_stop_at']-time.time()-60)
    if remaining<120:raise TimeoutError('Reserved continuation window exhausted')
    deadline=time.time()+remaining
    env=dict(os.environ,PYTHONPATH='/prepared/antlr411:/prepared/runtime_v2:/experiment',
             HF_HOME='/prepared/hf',HF_DATASETS_CACHE='/prepared/hf/datasets',HF_MODULES_CACHE='/prepared/hf/modules',
             HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_ALLOW_CODE_EVAL='1',
             QWEN_REPLICATION_GPU_WORKER='authorized-cloud-worker',PYTHONDONTWRITEBYTECODE='1')
    command=['/.uv/.venv/bin/python','-u','-m','replication.continuation_runtime',
             '--manifest','/control/manifest.json','--sha256',authorization['manifest_sha256'],
             '--group',key,'--deadline',str(deadline)]
    if authorization.get('approve_interrupted'):
        command.append('--approve-interrupted')
    stop=threading.Event()
    def flush():
        while not stop.wait(300):outputs.commit()
    threading.Thread(target=flush,daemon=True).start()
    try:
        subprocess.run(command,cwd='/experiment',env=env,check=True,timeout=remaining)
    finally:
        stop.set();outputs.commit()
    return {'group':key,'generation':'complete','coding_grading':'pending'}


def _short(key, authorization):
    return _run_impl(key,authorization,5400)


def _long(key, authorization):
    return _run_impl(key,authorization,9000)


def build_deployment(original_source_root, manifest_path, source):
    import modal
    app=modal.App('qwen-two-seed-continuation-02')
    image=modal.Image.from_id('im-kkPBL08aPkFveTcQeaBiHv')
    added={'replication/continuation_admission.py','replication/continuation_runtime.py','replication/modal_continuation.py'}
    for name,digest in source.items():
        path=(ROOT if name in added else Path(original_source_root))/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('Local deployment source mismatch')
        image=image.add_local_file(str(path),'/experiment/'+name,copy=False)
    image=image.add_local_file(str(manifest_path),'/control/manifest.json',copy=False)
    volumes={mount:modal.Volume.from_name(name,create_if_missing=False) for mount,name in
             {'/model-cache':'qwen3-score-hf-cache','/prepared':'qwen-two-seed-prepared-20261206',
              '/outputs':'qwen-two-seed-results-20261206'}.items()}
    common=dict(image=image,gpu='A100-80GB',cpu=(4,4),memory=(131072,131072),startup_timeout=60,
                retries=0,max_containers=3,min_containers=0,scaledown_window=2,volumes=volumes,secrets=[])
    short=app.function(name='resume_short',timeout=5400,**common)(_short)
    long=app.function(name='resume_long',timeout=9000,**common)(_long)
    return app,{5400:short,9000:long}
