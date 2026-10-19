"""One approved timing-only create, bounded at $15; never launches full study."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import os
import shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash
from scripts.lfm_timing_worker import selected_jobs,expected_timing_variant
from src.mixed_domain_pruning.efficient_eval import HARNESS_COMMIT
STUDY=ROOT.parent/'experiment_preparation/lfm_seven_domains_2026-10-18/rauf_matched_v1_verified'
ATTEMPT_NUMBER=int(os.environ.get('LFM_TIMING_ATTEMPT','1'))
LIFETIME=int(os.environ.get('LFM_TIMING_SECONDS','4200'))
ATTEMPT=STUDY/f'timing_15_v{ATTEMPT_NUMBER}'
IMAGE='im-kkPBL08aPkFveTcQeaBiHv'
VOLUME='lfm-rauf-timing-15-20261019'+('' if ATTEMPT_NUMBER==1 else f'-v{ATTEMPT_NUMBER}')
MODAL='/Users/tausifiqbal/Library/Python/3.13/bin/modal'
HARNESS=Path('/tmp/lfm-rauf-harness-20261019')
VARIANT=os.environ.get('LFM_TIMING_VARIANT','standard')

def reserve_retry(compute):
    """Suballocate the existing $15 envelope; never refund earlier attempt bounds."""
    path=STUDY/'timing_15_budget.json'
    if path.exists():budget,previous=read_checkpoint(path)
    else:
        first,first_hash=read_checkpoint(STUDY/'timing_15_v1/ledger.json')
        budget=dict(cap_usd=15,permanent_envelope_usd=15,ancillary_hold_usd=1,
            authorization='User authorized fixing and retrying timing autonomously within the SAME $15 total, never full evaluation.',
            original_envelope_ledger_sha256=first_hash,
            note='Suballocations of original envelope, not additional spending. Original ledger preserved. Prior compute worst cases never refunded.',
            attempts={'1':dict(compute_reserved_usd=first['compute_envelope_usd'],sandbox_id=first['sandbox_id'])})
        previous=None
    key=str(ATTEMPT_NUMBER)
    if key in budget['attempts']:raise ValueError('Attempt already reserved: never repeat ambiguous create')
    total=sum(x['compute_reserved_usd'] for x in budget['attempts'].values())+compute+budget['ancillary_hold_usd']
    if total>15:raise ValueError('Cumulative worst-case timing cap exhausted')
    budget['attempts'][key]=dict(compute_reserved_usd=compute,status='reserved_before_create')
    budget['total_allocated_usd']=total
    save_checkpoint(path,budget,expected_previous_sha256=previous)
    return total

def terminal_bound_epoch(ledger,directory):
    """Use exact provider end when available; preserve observation fallback."""
    observed=ledger['terminal_observed_epoch']
    path=Path(directory)/'provider_terminal.json'
    if not path.exists():return observed
    evidence,_=read_checkpoint(path)
    if (evidence.get('sandbox_id')!=ledger['sandbox_id'] or
        evidence.get('app_id')!='ap-RIGtQ0a0hndnWQ8Mw8p1vv' or
        evidence.get('exit_code')!=ledger['exit_code'] or
        evidence.get('source')!='Modal TaskGetInfo plus Sandbox.poll'):
        raise ValueError('Wrong provider terminal identity')
    finished=evidence['finished_at']
    if not ledger['created_epoch']<=evidence['started_at']<=finished<=min(observed,evidence['observed_epoch']):
        raise ValueError('Invalid provider terminal chronology')
    return finished


def reserve_after_verified_termination(compute,current_rate):
    """Bound actual exposure, retaining every historical reservation unchanged.

    Only confirmed terminal jobs qualify. Observation time is later than exit,
    and reservation creation is earlier than provisioning: their difference
    plus 60 seconds is a conservative charged-lifetime upper bound.
    """
    path=STUDY/'timing_15_terminal_exposure.json'
    if path.exists():budget,previous=read_checkpoint(path)
    else:budget={'cap_usd':15,'ancillary_hold_usd':1,'attempts':{}};previous=None
    key=str(ATTEMPT_NUMBER)
    if key in budget['attempts']:raise ValueError('Already reserved; never repeat create')
    priors=[]
    for p in sorted(STUDY.glob('timing_15_v*/ledger.json')):
        old,h=read_checkpoint(p)
        if old.get('status')!='terminal' or old.get('exit_code') is None:
            raise ValueError('Only independently confirmed terminal jobs can be bounded')
        observed=terminal_bound_epoch(old,p.parent);created=old['created_epoch']
        if observed<created:raise ValueError('Invalid terminal observation')
        rates=read_checkpoint(p.parent/'preflight.json')[0]['rates']
        prior_rate=float(rates['gpu_hour_cost_a100_80gb'])+4*float(rates['cpu_hour_cost_sandbox'])+64*float(rates['mem_gib_hour_cost_sandbox'])
        bound=min(old['compute_envelope_usd'],(observed-created+60)*max(prior_rate,current_rate)/3600)
        priors.append(dict(ledger=str(p),sha256=h,sandbox_id=old['sandbox_id'],
            original_compute_reservation_usd=old['compute_envelope_usd'],terminal_upper_bound_usd=bound))
    # An earlier reservation without a matching terminal ledger remains exposure.
    known={p['sandbox_id'] for p in priors}
    for entry in budget['attempts'].values():
        ledger_path=Path(entry['ledger'])
        if not ledger_path.exists() or read_checkpoint(ledger_path)[0].get('sandbox_id') not in known:
            raise ValueError('Unresolved previous reservation')
    total=sum(p['terminal_upper_bound_usd'] for p in priors)+compute+budget['ancillary_hold_usd']
    if total>15:raise ValueError('Timing actual-exposure upper bound exceeds $15')
    budget.update(note='Same user-approved $15 total; original reservation ledgers untouched. Terminal duration upper bounds replace impossible future exposure, not recorded charges. No full evaluation.',
        prior_terminal_evidence=priors,total_exposure_upper_bound_usd=total)
    budget['attempts'][key]=dict(compute_reserved_usd=compute,ledger=str(ATTEMPT/'ledger.json'))
    save_checkpoint(path,budget,expected_previous_sha256=previous)
    return total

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

def freeze_source(src):
    """Upload a hash-checked snapshot, never a concurrently edited checkout."""
    root=ATTEMPT/'runtime_source'
    for name,expected in src['files'].items():
        target=root/name
        if not target.resolve().is_relative_to(root.resolve()):raise ValueError('Invalid source path')
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copyfile(ROOT/name,target)
        if hashlib.sha256(target.read_bytes()).hexdigest()!=expected:
            raise ValueError('Source changed before staging: '+name)
    return root

def launch():
    import modal
    if VARIANT not in ('standard','prepared_task_index','optimized_resume'):raise ValueError('Unknown timing variant')
    if (ATTEMPT/'ledger.json').exists():raise ValueError('Already reserved: recover, NEVER repeat create')
    selected_jobs(STUDY)
    src=source()
    staged_source=freeze_source(src)
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=HARNESS,text=True).strip()!=HARNESS_COMMIT:
        raise ValueError('Wrong harness checkout')
    subprocess.run(['git','diff','--exit-code','HEAD','--'],cwd=HARNESS,check=True,stdout=subprocess.DEVNULL)
    harness_files={}
    for name in subprocess.check_output(['git','ls-files'],cwd=HARNESS,text=True).splitlines():
        raw=(HARNESS/name).read_bytes()
        harness_files[name]=hashlib.sha256(raw).hexdigest()
    subprocess.run(['git','diff','--exit-code','HEAD','--'],cwd=HARNESS,check=True,stdout=subprocess.DEVNULL)
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=HARNESS,text=True).strip()!=HARNESS_COMMIT:
        raise ValueError('Harness changed during source hashing')
    harness_hash=save_checkpoint(ATTEMPT/'harness_source.json',dict(commit=HARNESS_COMMIT,files=harness_files))
    rates=json.loads(subprocess.check_output([MODAL,'billing','rates','--json'],text=True))
    live=json.loads(subprocess.check_output([MODAL,'container','list','--json'],text=True))
    # Unrelated live apps are preserved. Every earlier timing sandbox must be terminal.
    for prior in STUDY.glob('timing_15_v*/ledger.json'):
        old,_=read_checkpoint(prior)
        if not old.get('sandbox_id') or modal.Sandbox.from_id(old['sandbox_id']).poll() is None:
            raise ValueError('Prior timing attempt active or ambiguous')
    known={canonical_hash(x['job']['binding']) for x in selected_jobs(STUDY)}
    completed={}
    for pair_path in STUDY.glob('timing_15_v*/recovered/pair_*.json'):
        pair,digest=read_checkpoint(pair_path);key=canonical_hash(pair['binding'])
        if pair.get('timing_variant','standard')!=expected_timing_variant(pair['binding'],VARIANT):continue
        if key not in known or len(pair['exact_parity'])!=8:raise ValueError('Unrecognized completed timing pair')
        if key in completed:raise ValueError('Duplicate completed timing pair')
        completed[key]=dict(path=str(pair_path),sha256=digest)
    completed_hash=save_checkpoint(ATTEMPT/'completed_timing_bindings.json',dict(completed=completed))
    rate=float(rates['gpu_hour_cost_a100_80gb'])+4*float(rates['cpu_hour_cost_sandbox'])+64*float(rates['mem_gib_hour_cost_sandbox'])
    # 70 min whole lifetime + 60s billing margin; all ancillary within remaining hold.
    if not 1200<=LIFETIME<=4200:raise ValueError('Timing lifetime outside bounds')
    compute=(LIFETIME+60)*rate/3600
    if compute+1>15:raise ValueError('Current rates exceed cap')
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
    allocation=(reserve_after_verified_termination(compute,rate) if ATTEMPT_NUMBER>=4 else reserve_retry(compute))
    ledger=dict(cap_usd=15,permanent_reserved_usd=compute,status='reserved_before_create',
        timing_variant=VARIANT,
        allocation_note='Compute suballocation within existing $15 envelope; not a new $15 budget.',
        exposure_policy=('confirmed_terminal_duration_upper_bounds' if ATTEMPT_NUMBER>=4 else 'gross_prior_lifetime_bounds'),
        cumulative_allocated_usd=allocation,
        authorization='User authorized remote pinned-weight timing and autonomous fixes/retries within the same $15 total.',
        full_evaluation_authorized=False,compute_envelope_usd=compute,shared_ancillary_hold_usd=1,
        lifetime_seconds=LIFETIME,cpu=[4,4],memory_mib=[65536,65536],image=IMAGE,volume=VOLUME,
        source=src,no_retries=True,no_children=True,no_image_builds=True,created_epoch=time.time())
    save_checkpoint(ATTEMPT/'ledger.json',ledger)
    try:
        image=modal.Image.from_id(IMAGE)
        for name in src['files']:image=image.add_local_file(str(staged_source/name),'/experiment/'+name,copy=False)
        image=image.add_local_dir(str(HARNESS),'/harness',copy=False,ignore=['**/__pycache__/**','**/.pytest_cache/**'])
        for name in ('protocol.json','timing_requests.json'):
            image=image.add_local_file(str(STUDY/name),'/study/'+name,copy=False)
        for folder in ('inputs','jobs'):
            for path in (STUDY/folder).glob('*.json'):image=image.add_local_file(str(path),'/study/'+folder+'/'+path.name,copy=False)
        image=image.add_local_file(str(ATTEMPT/'source.json'),'/study/source.json',copy=False)
        image=image.add_local_file(str(ATTEMPT/'harness_source.json'),'/study/harness_source.json',copy=False)
        image=image.add_local_file(str(ATTEMPT/'completed_timing_bindings.json'),'/study/completed_timing_bindings.json',copy=False)
        app=modal.App.lookup('lfm-seven-domains-20261018',create_if_missing=False)
        volume=modal.Volume.from_name(VOLUME,create_if_missing=True,version=2);volume.hydrate()
        if volume._get_metadata().version!=2:raise ValueError('Volume must be verified v2')
        deadline=time.time()+LIFETIME
        sb=modal.Sandbox.create('/bin/bash','-c',command,app=app,image=image,name=f'lfm-rauf-timing-15-v{ATTEMPT_NUMBER}',
            timeout=LIFETIME,cpu=(4,4),memory=(65536,65536),gpu='A100-80GB',secrets=[],
            volumes={'/results':volume},workdir='/experiment',include_oidc_identity_token=False,
            env={'PYTHONPATH':'/experiment:/harness','HF_HOME':'/tmp/timing-hf',
                 'HF_HUB_DISABLE_IMPLICIT_TOKEN':'1','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1',
                 'TIMING_VOLUME':VOLUME,'TIMING_VOLUME_VERSION':'2','TIMING_DEADLINE':str(deadline),
                 'TIMING_COMPLETED_SHA256':completed_hash,
                 'LFM_TIMING_VARIANT':VARIANT,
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
