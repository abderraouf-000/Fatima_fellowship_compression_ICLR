"""Explicit single-attempt missing-only continuation; separate $120 authorization."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import launch_lfm_domains as base
from scripts.lfm_seven_skip_worker import schedule, continuation_schedule, verify_prepared
from scripts.lfm_domain_bundle import verify_scoring
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash
OLD=base.PREP/'seven_skip_160'
PREP=base.PREP/'missing_only_120'
HOURS={'coding':3,'math':7,'instruction_following':4,'science':7}
LOCK=threading.Lock()


def files():
    return sorted(n for n in subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines()
                  if n.split('/')[0] in ('scripts','src','tests','configs') and Path(n).suffix in ('.py','.json'))


def source():
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/mixed-domain-experiment'],cwd=ROOT,text=True).split()[0]
    if commit!=remote:raise ValueError('Source not pushed')
    hashes={}
    for n in files():
        raw=(ROOT/n).read_bytes()
        if raw!=subprocess.check_output(['git','show',f'HEAD:{n}'],cwd=ROOT):raise ValueError('Dirty source: '+n)
        hashes[n]=hashlib.sha256(raw).hexdigest()
    return {'source_commit':commit,'source_files':hashes}


def prepare():
    recovery,rh=read_checkpoint(OLD/'latest_status.json');phase,ph=read_checkpoint(OLD/'manifest.json')
    config=json.loads((ROOT/'configs/lfm_seven_domains_screen.json').read_text())
    snapshot=Path(recovery['directory']);domains={}
    for job in recovery['domains']:
        d=job['domain']
        if job['exit_code'] is None or job.get('recovery_error'):raise ValueError('Prior recovery not terminal/complete')
        saved=[]
        for name,h in job['files'].items():
            if not name.startswith('response_'):continue
            x,xh=read_checkpoint(snapshot/d/name)
            if h!=xh:raise ValueError('Changed saved answer')
            saved.append({'question_index':x['question_index'],'condition':x['condition'],'sha256':h,'file':name})
        if len(saved)!=job['state']['completed_responses']:raise ValueError('Saved count mismatch')
        if d not in HOURS:
            if len(saved)!=128:raise ValueError('Unexpected missing domain')
            continue
        prepared,pd=read_checkpoint(base.PREP/'prepared'/f'{d}.json')
        stats,sh=read_checkpoint(snapshot/d/'statistics.json');masks,mh=read_checkpoint(snapshot/d/'masks.json')
        model,md=read_checkpoint(snapshot/d/'model.json')
        verify_prepared(prepared,config,d);verify_scoring(model['config'],stats,masks,prepared,config)
        frozen=phase['domains'][d]
        if (pd,sh,mh)!=(frozen['prepared_sha256'],frozen['statistics_sha256'],frozen['masks_sha256']):raise ValueError('Reuse identity mismatch')
        identities={(x['question_index'],x['condition']) for x in saved}
        domains[d]={'saved':saved,'pending':[list(x) for x in schedule(config['conditions']) if x not in identities],
            'lifetime_seconds':HOURS[d]*3600,'prepared_sha256':pd,'statistics_sha256':sh,'masks_sha256':mh,'model_sha256':md}
    manifest={'study':'lfm_missing_only_120_v1','original_phase_manifest_sha256':ph,'recovery_sha256':rh,
        'snapshot':str(snapshot),'domains':domains,'conditions':config['conditions'],
        'cap_usd':'120','calibration_rerun':False,'settings_change':False,
        'grading_policy':'Thinking allowed. Completed correct final answer passes. Cutoffs fail; never attempted stays missing.',
        'no_retries':True,'no_children':True,'no_image_builds':True}
    if sum(len(continuation_schedule(config['conditions'],manifest,d)) for d in domains)!=278:raise ValueError('Expected exactly 278 missing answers')
    p=PREP/'manifest.json'
    if p.exists():
        if read_checkpoint(p)[0]!=manifest:raise ValueError('Continuation manifest changed')
    else:save_checkpoint(p,manifest)
    return manifest


def record(d,**fields):
    with LOCK:
        p=PREP/'ledger.json';ledger,h=read_checkpoint(p);ledger['reservations'][d].update(fields)
        save_checkpoint(p,ledger,expected_previous_sha256=h)


def launch():
    import modal
    if (PREP/'ledger.json').exists():raise ValueError('Attempt already reserved: recover, never repeat creates')
    manifest=prepare();src=source()
    rates=json.loads(subprocess.check_output([base.MODAL,'billing','rates','--json'],text=True))
    live=json.loads(subprocess.check_output([base.MODAL,'container','list','--json'],text=True))
    old=read_checkpoint(OLD/'ledger.json')[0]
    for r in old['reservations'].values():
        if modal.Sandbox.from_id(r['sandbox_id']).poll() is None:raise ValueError('Original phase still active')
    save_checkpoint(PREP/f'prelaunch_{time.time_ns()}.json',{'rates':rates,'containers':live})
    reservations={}
    for d,h in HOURS.items():
        q=replace(base.quote(rates,True),memory_gib=64,max_runtime_seconds=h*3600,fixed_cost_usd='0.50',buffer_fraction='0.03')
        reservations[d]={'reserved_usd':str(q.worst_case_usd()),'status':'reserved_before_create',
            'lifetime_seconds':h*3600,'cpu':[4,4],'memory_mib':[65536,65536],'volume':f'lfm-missing-120-{d}-20261018',
            'pending_answers':len(manifest['domains'][d]['pending'])}
    total=sum(Decimal(x['reserved_usd']) for x in reservations.values())+Decimal('15')
    if total>120:raise ValueError('Cap exceeded')
    ledger={'authorization':'User approved up to $120 additional, only missing answers, four domains in parallel, unchanged settings.',
        'cap_usd':'120','total_reserved_usd':str(total),'cpu_grading_ancillary_hold_usd':'15',
        'manifest_sha256':canonical_hash(manifest),'source':src,'reservations':reservations,
        'old_ledgers_unchanged':True,'no_refunds_retries_children_builds':True,'created_epoch':time.time()}
    save_checkpoint(PREP/'ledger.json',ledger)
    app=modal.App.lookup(base.APP,create_if_missing=False);image=modal.Image.from_id(base.IMAGE)
    for n in files():image=image.add_local_file(str(ROOT/n),f'/experiment/{n}',copy=False)
    image=image.add_local_file(str(OLD/'manifest.json'),'/reuse/phase_manifest.json',copy=False)
    image=image.add_local_file(str(PREP/'manifest.json'),'/reuse/continuation.json',copy=False)
    def dispatch(d):
        try:
            specific=image.add_local_file(str(base.PREP/'prepared'/f'{d}.json'),f'/reuse/{d}/prepared.json',copy=False)
            for n in ('model.json','statistics.json','masks.json'):
                specific=specific.add_local_file(str(Path(manifest['snapshot'])/d/n),f'/reuse/{d}/{n}',copy=False)
            volume=modal.Volume.from_name(reservations[d]['volume'],create_if_missing=True,version=2);volume.hydrate()
            deadline=time.time()+reservations[d]['lifetime_seconds']-120
            command=base.entry('generate',d,deadline).replace('scripts/lfm_domain_worker.py','scripts/lfm_seven_skip_worker.py').replace('--deadline-epoch', '--continuation /reuse/continuation.json --deadline-epoch')
            sb=modal.Sandbox.create('/bin/bash','-c',command,app=app,name=f'lfm-missing-120-{d}-v1',image=specific,
                gpu='A100-80GB',timeout=reservations[d]['lifetime_seconds'],cpu=(4,4),memory=(65536,65536),
                volumes={'/results':volume},secrets=[],include_oidc_identity_token=False,workdir='/experiment',
                env={'PYTHONPATH':'/experiment','HF_HOME':'/tmp/missing-hf','HF_HUB_DISABLE_IMPLICIT_TOKEN':'1','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1'})
            record(d,status='submitted',sandbox_id=sb.object_id,app_id=app.app_id,deadline_epoch=deadline,submitted_epoch=time.time())
            return {'domain':d,'sandbox_id':sb.object_id,'poll':sb.poll(),'reserved_usd':reservations[d]['reserved_usd']}
        except BaseException as e:
            record(d,status='create_failed_or_ambiguous',error=repr(e));return {'domain':d,'error':repr(e)}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for f in as_completed([pool.submit(dispatch,d) for d in HOURS]):print(json.dumps(f.result()),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:launch()
    else:
        m=prepare();print(json.dumps({d:len(x['pending']) for d,x in m['domains'].items()}))
