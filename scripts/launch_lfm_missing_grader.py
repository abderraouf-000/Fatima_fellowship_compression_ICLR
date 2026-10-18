"""Single-attempt isolated CPU grading within the continuation's $15 hold."""
import argparse
from dataclasses import replace
from decimal import Decimal
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.launch_lfm_missing import PREP, OLD, base, files, source
from scripts.lfm_saved_audit_worker import validate, verify_results
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint


def allowance(ledger, amount):
    used=sum((Decimal(r['reserved_usd']) for r in ledger.get('grading_attempts',{}).values()),Decimal(0))
    if amount<=0 or used+amount>Decimal(ledger['cpu_grading_ancillary_hold_usd']):
        raise ValueError('Grading hold exceeded')
    if Decimal(ledger['total_reserved_usd'])>Decimal(ledger['cap_usd']):
        raise ValueError('Phase cap exceeded')


def update(key,**fields):
    p=PREP/'ledger.json';v,h=read_checkpoint(p)
    v['grading_attempts'][key].update(fields);save_checkpoint(p,v,expected_previous_sha256=h)


def launch(domain):
    import modal
    from scripts.lfm_pilot_code_grader import RUNTIME_MARKER
    key='grading_'+domain+'_v1';path=PREP/f'grading_{domain}_bundle.json'
    src=source();b,_=read_checkpoint(path);validate(b)
    dep=read_checkpoint(OLD/'audit_dependencies_verified.json')[0]
    if hashlib.sha256((OLD/'audit_dependencies.tar.gz').read_bytes()).hexdigest()!=dep['sha256']:
        raise ValueError('Changed offline dependencies')
    rates=json.loads(subprocess.check_output([base.MODAL,'billing','rates','--json'],text=True))
    live=json.loads(subprocess.check_output([base.MODAL,'container','list','--json'],text=True))
    save_checkpoint(PREP/f'{key}_preflight_{time.time_ns()}.json',{'rates':rates,'live':live})
    seconds=3600
    quote=replace(base.quote(rates,False),cpu_cores=1,memory_gib=4,max_runtime_seconds=seconds,storage_gib=0,fixed_cost_usd='0.50',buffer_fraction='0.1')
    amount=quote.worst_case_usd();v,h=read_checkpoint(PREP/'ledger.json')
    if key in v.get('grading_attempts',{}):raise ValueError('Already reserved; recover, never repeat create')
    allowance(v,amount)
    v.setdefault('grading_attempts',{})[key]={'reserved_usd':str(amount),'status':'reserved_before_create',**src,
        'lifetime_seconds':seconds,'cpu':[1,1],'memory_mib':[4096,4096],'network':False,'gpu':False,
        'secrets':False,'volumes':False,'retries':False,'bundle_sha256':b['bundle_sha256'],'dependencies_sha256':dep['sha256']}
    save_checkpoint(PREP/'ledger.json',v,expected_previous_sha256=h)
    image=modal.Image.from_id(base.IMAGE)
    for name in files():image=image.add_local_file(str(ROOT/name),f'/experiment/{name}',copy=False)
    image=image.add_local_file(str(OLD/'audit_dependencies.tar.gz'),'/inputs/deps.tar.gz',copy=False)
    image=image.add_local_file(str(path),'/inputs/bundle.json',copy=False)
    entry='set -eu\nif [ -x /.uv/.venv/bin/python ]; then P=/.uv/.venv/bin/python; else P=$(command -v python); fi\nmkdir /tmp/audit_runtime\ntar -xzf /inputs/deps.tar.gz -C /tmp/audit_runtime\n'
    entry+=f'exec "$P" -B /experiment/scripts/lfm_saved_audit_worker.py --bundle /inputs/bundle.json --deadline {time.time()+seconds-30}\n'
    try:
        sb=modal.Sandbox.create('/bin/bash','-c',entry,app=modal.App.lookup(base.APP,create_if_missing=False),image=image,
            timeout=seconds,cpu=(1,1),memory=(4096,4096),gpu=None,block_network=True,include_oidc_identity_token=False,
            secrets=[],volumes={},network_file_systems={},env={'PYTHONPATH':'/tmp/audit_runtime/deps:/experiment',
            'NLTK_DATA':'/tmp/audit_runtime/deps/nltk_data','PYTHONDONTWRITEBYTECODE':'1','LFM_CODE_GRADER_ISOLATION':RUNTIME_MARKER},workdir='/experiment')
        update(key,status='submitted',sandbox_id=sb.object_id)
        print(json.dumps({'domain':domain,'sandbox_id':sb.object_id,'reserved_usd':str(amount)}))
    except BaseException as error:
        update(key,status='create_failed_or_ambiguous',error=repr(error));raise


def recover(domain):
    import modal
    key='grading_'+domain+'_v1';ledger,_=read_checkpoint(PREP/'ledger.json')
    attempt=ledger['grading_attempts'][key];sb=modal.Sandbox.from_id(attempt['sandbox_id'])
    code=sb.poll()
    if code is None:print('Running');return
    out,err=sb.stdout.read(),sb.stderr.read()
    save_checkpoint(PREP/f'{key}_logs_{time.time_ns()}.json',{'exit_code':code,'stdout':out,'stderr':err})
    if code!=0:
        update(key,status='failed_logs_preserved',exit_code=code)
        raise ValueError('Grading failed; no automatic retry')
    bundle,_=read_checkpoint(PREP/f'grading_{domain}_bundle.json')
    if bundle['bundle_sha256']!=attempt['bundle_sha256']:raise ValueError('Changed reserved bundle')
    result=verify_results(bundle,out)
    save_checkpoint(PREP/f'grading_{domain}_verified.json',result)
    update(key,status='verified_complete',exit_code=code)
    print(json.dumps(result['summary']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('domain',choices=['coding','math','instruction_following','science']);p.add_argument('action',choices=['launch','recover'])
    a=p.parse_args();globals()[a.action](a.domain)
