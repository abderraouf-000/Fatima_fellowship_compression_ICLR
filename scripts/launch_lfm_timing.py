"""One approved timing-only create, bounded at $15; never launches full study."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from scripts.lfm_timing_worker import selected_jobs
from src.mixed_domain_pruning.efficient_eval import HARNESS_COMMIT
STUDY=ROOT.parent/'experiment_preparation/lfm_seven_domains_2026-10-18/rauf_matched_v1_verified'
ATTEMPT=STUDY/'timing_15_v1'
IMAGE='im-kkPBL08aPkFveTcQeaBiHv'
VOLUME='lfm-rauf-timing-15-20261019'
MODAL='/Users/tausifiqbal/Library/Python/3.13/bin/modal'
HARNESS=Path('/tmp/lfm-rauf-harness-20261019')

def source():
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/mixed-domain-experiment'],cwd=ROOT,text=True).split()[0]
    if head!=remote:raise ValueError('Timing source must be pushed')
    files={}
    for name in subprocess.check_output(['git','ls-files','scripts','src'],cwd=ROOT,text=True).splitlines():
        if not name.endswith('.py'):continue
        raw=(ROOT/name).read_bytes()
        if raw!=subprocess.check_output(['git','show',head+':'+name],cwd=ROOT):raise ValueError('Dirty runtime source '+name)
        files[name]=hashlib.sha256(raw).hexdigest()
    for required in ('scripts/lfm_timing_worker.py','scripts/lfm_greedy_backend.py','scripts/launch_lfm_timing.py'):
        if required not in files:raise ValueError('Uncommitted timing source')
    return dict(commit=head,files=files)

def launch():
    import modal
    if (ATTEMPT/'ledger.json').exists():raise ValueError('Already reserved: recover, NEVER repeat create')
    selected_jobs(STUDY)
    src=source()
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=HARNESS,text=True).strip()!=HARNESS_COMMIT:
        raise ValueError('Wrong harness checkout')
    harness_files={}
    for name in subprocess.check_output(['git','ls-files'],cwd=HARNESS,text=True).splitlines():
        raw=(HARNESS/name).read_bytes()
        if raw!=subprocess.check_output(['git','show','HEAD:'+name],cwd=HARNESS):raise ValueError('Dirty harness '+name)
        harness_files[name]=hashlib.sha256(raw).hexdigest()
    harness_hash=save_checkpoint(ATTEMPT/'harness_source.json',dict(commit=HARNESS_COMMIT,files=harness_files))
    rates=json.loads(subprocess.check_output([MODAL,'billing','rates','--json'],text=True))
    live=json.loads(subprocess.check_output([MODAL,'container','list','--json'],text=True))
    if live:raise ValueError('Live containers require reconciliation before launch')
    rate=float(rates['gpu_hour_cost_a100_80gb'])+4*float(rates['cpu_hour_cost_sandbox'])+64*float(rates['mem_gib_hour_cost_sandbox'])
    # 70 min whole lifetime + 60s billing margin; all ancillary within remaining hold.
    compute=4260*rate/3600
    if compute+9>15:raise ValueError('Current rates exceed cap')
    lock=read_checkpoint(STUDY/'offline_dependency_lock.json')[0]['packages']
    packages={k:v for k,v in lock.items() if k not in ('lm_eval',)}
    packages.update({'transformers':'5.12.1','huggingface-hub':'1.33.0','tokenizers':'0.22.2',
        'safetensors':'0.8.0','numpy':'2.4.6','packaging':'26.3','pyyaml':'6.0.3','regex':'2026.9.29'})
    import shlex
    requirements=' '.join(shlex.quote(k+'=='+v) for k,v in sorted(packages.items()))
    command=('set -eu\n'
        'if [ -x /.uv/.venv/bin/python ]; then TIMING_PY=/.uv/.venv/bin/python; else TIMING_PY=$(command -v python); fi\n'
        'if [ -x /.uv/uv ]; then\n'
        f' timeout 600 /.uv/uv pip install --python "$TIMING_PY" --no-deps --no-cache {requirements}\n'
        ' timeout 180 /.uv/uv pip install --python "$TIMING_PY" modal==1.5.5\n'
        ' timeout 180 /.uv/uv pip install --python "$TIMING_PY" --no-deps /harness\n'
        'else\n'
        f' timeout 600 "$TIMING_PY" -m pip install --no-deps --no-cache-dir {requirements}\n'
        ' timeout 180 "$TIMING_PY" -m pip install modal==1.5.5\n'
        ' timeout 180 "$TIMING_PY" -m pip install --no-deps /harness\nfi\n'
        '"$TIMING_PY" -c "import torch, transformers; from lm_eval.models.huggingface import HFLM; print(torch.__version__, transformers.__version__)"\n'
        'exec "$TIMING_PY" -B scripts/lfm_timing_worker.py\n')
    save_checkpoint(ATTEMPT/'source.json',src)
    save_checkpoint(ATTEMPT/'preflight.json',dict(rates=rates,containers=live,packages=packages,command=command))
    ledger=dict(cap_usd=15,permanent_reserved_usd=15,status='reserved_before_create',
        authorization='User explicitly approved remote pinned-weight download and batch1/8 timing only, within $15.',
        full_evaluation_authorized=False,compute_envelope_usd=compute,ancillary_hold_usd=15-compute,
        lifetime_seconds=4200,cpu=[4,4],memory_mib=[65536,65536],image=IMAGE,volume=VOLUME,
        source=src,no_retries=True,no_children=True,no_image_builds=True,created_epoch=time.time())
    save_checkpoint(ATTEMPT/'ledger.json',ledger)
    try:
        image=modal.Image.from_id(IMAGE)
        for name in src['files']:image=image.add_local_file(str(ROOT/name),'/experiment/'+name,copy=False)
        image=image.add_local_dir(str(HARNESS),'/harness',copy=False,ignore=['**/__pycache__/**','**/.pytest_cache/**'])
        for name in ('protocol.json','timing_requests.json'):
            image=image.add_local_file(str(STUDY/name),'/study/'+name,copy=False)
        for folder in ('inputs','jobs'):
            for path in (STUDY/folder).glob('*.json'):image=image.add_local_file(str(path),'/study/'+folder+'/'+path.name,copy=False)
        image=image.add_local_file(str(ATTEMPT/'source.json'),'/study/source.json',copy=False)
        image=image.add_local_file(str(ATTEMPT/'harness_source.json'),'/study/harness_source.json',copy=False)
        app=modal.App.lookup('lfm-seven-domains-20261018',create_if_missing=False)
        volume=modal.Volume.from_name(VOLUME,create_if_missing=True,version=2);volume.hydrate()
        if volume._get_metadata().version!=2:raise ValueError('Volume must be verified v2')
        deadline=time.time()+4200
        sb=modal.Sandbox.create('/bin/bash','-c',command,app=app,image=image,name='lfm-rauf-timing-15-v1',
            timeout=4200,cpu=(4,4),memory=(65536,65536),gpu='A100-80GB',secrets=[],
            volumes={'/results':volume},workdir='/experiment',include_oidc_identity_token=False,
            env={'PYTHONPATH':'/experiment:/harness','HF_HOME':'/tmp/timing-hf',
                 'HF_HUB_DISABLE_IMPLICIT_TOKEN':'1','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1',
                 'TIMING_VOLUME':VOLUME,'TIMING_VOLUME_VERSION':'2','TIMING_DEADLINE':str(deadline),
                 'LFM_HARNESS_MANIFEST':'/study/harness_source.json','LFM_HARNESS_MANIFEST_SHA256':harness_hash},
            tags={'study':'rauf-matched-timing-only','cap':'15'})
        ledger.update(status='submitted',sandbox_id=sb.object_id,submitted_epoch=time.time(),deadline_epoch=deadline)
        _,h=read_checkpoint(ATTEMPT/'ledger.json');save_checkpoint(ATTEMPT/'ledger.json',ledger,expected_previous_sha256=h)
        print(json.dumps(dict(sandbox_id=sb.object_id,poll=sb.poll(),cap=15)),flush=True)
    except BaseException as error:
        ledger.update(status='create_failed_or_ambiguous',error=repr(error))
        _,h=read_checkpoint(ATTEMPT/'ledger.json');save_checkpoint(ATTEMPT/'ledger.json',ledger,expected_previous_sha256=h)
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:launch()
    else:print({'timing_conditions':len(selected_jobs(STUDY)),'launch':False,'cap':15})
