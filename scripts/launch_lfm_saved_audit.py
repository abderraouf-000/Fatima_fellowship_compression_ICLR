"""Explicit CPU-only saved-answer audit dispatch; immutable reservations, no retries."""
import argparse
from dataclasses import replace
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import launch_lfm_domains as base
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
PHASE=base.PREP/'seven_skip_160'

def audit_paths(kind, attempt, cohort='initial'):
    if cohort not in ('initial', 'final') or (kind == 'dependencies' and cohort != 'initial'):
        raise ValueError('Unsupported audit cohort')
    suffix='' if cohort == 'initial' else '_final'
    return ('saved_audit_'+kind+suffix+'_'+attempt,
            PHASE/f'audit_{kind}{suffix}_bundle.json',
            PHASE/f'audit_{kind}{suffix}_verified.json')

def update(key,**fields):
    p=PHASE/'ledger.json';v,h=read_checkpoint(p);v['grading_attempts'][key].update(fields);save_checkpoint(p,v,expected_previous_sha256=h)

def launch(kind,attempt='v1',cohort='initial'):
    import modal
    from scripts.lfm_pilot_code_grader import RUNTIME_MARKER
    source=base.verify_source();key,bundle_path,result_path=audit_paths(kind,attempt,cohort)
    seconds=900 if kind=='dependencies' else 3600
    rates=json.loads(subprocess.check_output([base.MODAL,'billing','rates','--json'],text=True))
    live=json.loads(subprocess.check_output([base.MODAL,'container','list','--json'],text=True))
    save_checkpoint(PHASE/f'{key}_preflight_{time.time_ns()}.json',{'rates':rates,'live':live})
    quote=replace(base.quote(rates,False),cpu_cores=1,memory_gib=4,max_runtime_seconds=seconds,storage_gib=0,fixed_cost_usd='0.50',buffer_fraction='0.1')
    amount=quote.worst_case_usd();p=PHASE/'ledger.json';v,h=read_checkpoint(p)
    attempts=v.setdefault('grading_attempts',{})
    if key in attempts:raise ValueError('Already reserved: recover; never repeat create')
    if sum(Decimal(x['reserved_usd']) for x in attempts.values())+amount>Decimal(v['grading_and_ancillary_allowance_usd']):raise ValueError('CPU allowance exceeded')
    if Decimal(v['total_reserved_usd'])>Decimal('160'):raise ValueError('Phase cap exceeded')
    if kind!='dependencies':
        from scripts.lfm_saved_audit_worker import validate
        bundle=read_checkpoint(bundle_path)[0];validate(bundle)
        dep=read_checkpoint(PHASE/'audit_dependencies_verified.json')[0]
        if hashlib.sha256((PHASE/'audit_dependencies.tar.gz').read_bytes()).hexdigest()!=dep['sha256']:raise ValueError('Changed dependencies')
    attempts[key]={'reserved_usd':str(amount),'status':'reserved_before_create',**source,'lifetime_seconds':seconds,'cpu':[1,1],'memory_mib':[4096,4096],'network':kind=='dependencies','gpu':False,'secrets':False,'volumes':False,'retries':False}
    if kind!='dependencies':attempts[key].update(bundle_sha256=bundle['bundle_sha256'],dependencies_sha256=dep['sha256'],cohort=cohort,bundle_path=str(bundle_path))
    save_checkpoint(p,v,expected_previous_sha256=h)
    image=modal.Image.from_id(base.IMAGE)
    for name in base.files():image=image.add_local_file(str(ROOT/name),f'/experiment/{name}',copy=False)
    entry='set -eu\nif [ -x /.uv/.venv/bin/python ]; then P=/.uv/.venv/bin/python; else P=$(command -v python); fi\n'
    if kind=='dependencies':entry+='exec "$P" -B /experiment/scripts/lfm_audit_dependencies.py\n'
    else:
        image=image.add_local_file(str(PHASE/'audit_dependencies.tar.gz'),'/inputs/deps.tar.gz',copy=False)
        image=image.add_local_file(str(bundle_path),'/inputs/bundle.json',copy=False)
        entry+='mkdir /tmp/audit_runtime\ntar -xzf /inputs/deps.tar.gz -C /tmp/audit_runtime\n'
        entry+=f'exec "$P" -B /experiment/scripts/lfm_saved_audit_worker.py --bundle /inputs/bundle.json --deadline {time.time()+seconds-30}\n'
    try:
        sb=modal.Sandbox.create('/bin/bash','-c',entry,app=modal.App.lookup(base.APP,create_if_missing=False),image=image,timeout=seconds,cpu=(1,1),memory=(4096,4096),gpu=None,block_network=kind!='dependencies',include_oidc_identity_token=False,secrets=[],volumes={},network_file_systems={},env={'PYTHONPATH':'/tmp/audit_runtime/deps:/experiment','NLTK_DATA':'/tmp/audit_runtime/deps/nltk_data','PYTHONDONTWRITEBYTECODE':'1','LFM_CODE_GRADER_ISOLATION':RUNTIME_MARKER},workdir='/experiment')
        update(key,status='submitted',sandbox_id=sb.object_id)
        print(json.dumps({'key':key,'sandbox_id':sb.object_id,'reserved_usd':str(amount)}))
    except BaseException as error:
        update(key,status='create_failed_or_ambiguous',error=repr(error));raise

def recover(kind,attempt='v1',cohort='initial'):
    import modal
    key,bundle_path,result_path=audit_paths(kind,attempt,cohort);v,_=read_checkpoint(PHASE/'ledger.json');sb=modal.Sandbox.from_id(v['grading_attempts'][key]['sandbox_id'])
    code=sb.poll()
    if code is None:print('Running');return
    out,err=sb.stdout.read(),sb.stderr.read();save_checkpoint(PHASE/f'{key}_logs_{time.time_ns()}.json',{'exit_code':code,'stdout':out,'stderr':err})
    if code!=0:
        update(key,status='failed_logs_preserved',exit_code=code)
        raise ValueError('CPU audit failed; preserved logs; no automatic retry')
    if kind=='dependencies':
        row=json.loads(out.strip().splitlines()[-1])
        if not 0<row['bytes']<=64*1024**2:raise ValueError('Unexpected dependency size')
        data=sb.filesystem.read_bytes(row['dependency_archive'])
        if len(data)!=row['bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('Dependency integrity failure')
        with (PHASE/'audit_dependencies.tar.gz').open('xb') as f:f.write(data)
        save_checkpoint(PHASE/'audit_dependencies_verified.json',row)
    else:
        from scripts.lfm_saved_audit_worker import verify_results
        bundle=read_checkpoint(bundle_path)[0]
        if bundle['bundle_sha256'] != v['grading_attempts'][key]['bundle_sha256']:
            raise ValueError('Bundle differs from launch reservation')
        report=verify_results(bundle,out)
        save_checkpoint(result_path,report)
        print(json.dumps(report['summary']))
    update(key,status='verified_complete',exit_code=code)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['dependencies','coding','math','instruction_following']);p.add_argument('action',choices=['launch','recover']);p.add_argument('--attempt',choices=['v1','v2','v3'],default='v1');p.add_argument('--cohort',choices=['initial','final'],default='initial');a=p.parse_args();globals()[a.action](a.kind,a.attempt,a.cohort)
