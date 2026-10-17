"""Seven parallel saved-calibration evaluations; separate authorized $160 phase."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import launch_lfm_domains as base
from scripts.lfm_domain_bundle import verify_scoring
from scripts.lfm_domain_worker import verify_prepared
from src.mixed_domain_pruning.calibration import canonical_hash
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
PREP=base.PREP/'seven_skip_160'
SNAPSHOT=base.PREP/'recovered/1792267243913676000'
LOCK=threading.Lock()
LIFETIME=14400

def prepare():
    config=json.loads((ROOT/'configs/lfm_seven_domains_screen.json').read_text());domains={}
    for spec in config['domains']:
        domain=spec['id'];prepared,ph=read_checkpoint(base.PREP/'prepared'/f'{domain}.json')
        stats,sh=read_checkpoint(SNAPSHOT/domain/'statistics.json');masks,mh=read_checkpoint(SNAPSHOT/domain/'masks.json')
        model=read_checkpoint(SNAPSHOT/domain/'model.json')[0]
        verify_prepared(prepared,config,domain);verify_scoring(model['config'],stats,masks,prepared,config)
        domains[domain]={'prepared_sha256':ph,'statistics_sha256':sh,'masks_sha256':mh,
            'evaluation':[{k:x[k] for k in ('id','content_sha256')} for x in prepared['evaluation']]}
    manifest={'study':'seven_skip_160_v1','domains':domains,'original_protocol_sha256':canonical_hash(config),
        'conditions':config['conditions'],'prompt_change':'Append </think> newline; input-prefilled reasoning end',
        'generation':config['generation'],'generation_prompt_override':'skip_thinking_input_prefill',
        'questions_per_domain':32,'total_outputs':896,'seed':'1234 + question index','order':'question-major rotating conditions',
        'calibration_rerun':False,'lifetime_seconds':LIFETIME,'per_response_seconds':900,'cap_additional_usd':'160',
        'grading':{'coding':'single-code-block extraction, original whole HumanEval tests, CPU10s/wall15s/256MiB per answer',
            'tool_calling':'wrapper-only extraction plus pinned BFCL AST; retain strict-format score separately',
            'math':'math_verify 0.8.0','commonsense':'strict final choice','science':'strict final choice',
            'instruction_following':'official strict prompt/instruction accuracy','entity_extraction':'exact span/type micro P/R/F1 and exact response accuracy'},
        'limitations':['32 frozen questions/domain, not full benchmarks','New prompt protocol, do not pool with native-thinking outputs','Incomplete output counts and coverage reported; no automatic retries','No guaranteed completion within spending bound']}
    p=PREP/'manifest.json'
    if p.exists():
        if read_checkpoint(p)[0]!=manifest:raise ValueError('Manifest changed')
    else:save_checkpoint(p,manifest)
    return manifest

def record(domain,**fields):
    with LOCK:
        p=PREP/'ledger.json';ledger,h=read_checkpoint(p)
        ledger['reservations'][domain].update(fields);save_checkpoint(p,ledger,expected_previous_sha256=h)

def launch():
    import modal
    manifest=prepare();source=base.verify_source()
    old=read_checkpoint(base.PREP/'new_study_ledger.json')[0]
    for r in old['reservations'].values():
        if r.get('sandbox_id') and modal.Sandbox.from_id(r['sandbox_id']).poll() is None:raise ValueError('Existing study sandbox active; reconcile')
    rates=json.loads(subprocess.check_output([base.MODAL,'billing','rates','--json'],text=True))
    live=json.loads(subprocess.check_output([base.MODAL,'container','list','--json'],text=True))
    save_checkpoint(PREP/f'prelaunch_{time.time_ns()}.json',{'rates':rates,'containers':live})
    q=replace(base.quote(rates,True),cpu_cores=4,memory_gib=64,max_runtime_seconds=LIFETIME,
        fixed_cost_usd='0.50',buffer_fraction='0.03')
    per=q.worst_case_usd();total=per*7+Decimal('20')
    if total>Decimal('160'):raise ValueError('Exceeds authorized $160 cap')
    ledger={'authorization':'User authorized all seven domains in parallel, skipped thinking, saved calibration, additional spending <=$160.',
        'cap_usd':'160','old_ledgers_unchanged':True,'manifest_sha256':canonical_hash(manifest),'source':source,
        'total_reserved_usd':str(total),'grading_and_ancillary_allowance_usd':'20',
        'reservations':{d:{'reserved_usd':str(per),'status':'reserved_before_create','cpu':[4,4],'memory_mib':[65536,65536],
            'lifetime_seconds':LIFETIME,'no_retries':True,'no_builds':True,'volume':f'lfm-seven-skip-{d}-20261018'} for d in manifest['domains']}}
    save_checkpoint(PREP/'ledger.json',ledger) # Existing attempt always refuses; never retry create.
    app=modal.App.lookup(base.APP,create_if_missing=False)
    image=modal.Image.from_id(base.IMAGE)
    for name in base.files():image=image.add_local_file(str(ROOT/name),f'/experiment/{name}',copy=False)
    image=image.add_local_file(str(PREP/'manifest.json'),'/reuse/phase_manifest.json',copy=False)
    def dispatch(domain):
        specific=image.add_local_file(str(base.PREP/'prepared'/f'{domain}.json'),f'/reuse/{domain}/prepared.json',copy=False)
        for name in ('model.json','statistics.json','masks.json'):
            specific=specific.add_local_file(str(SNAPSHOT/domain/name),f'/reuse/{domain}/{name}',copy=False)
        try:
            volume=modal.Volume.from_name(ledger['reservations'][domain]['volume'],create_if_missing=True,version=2);volume.hydrate()
            deadline=time.time()+LIFETIME-120
            command=base.entry('generate',domain,deadline).replace('scripts/lfm_domain_worker.py','scripts/lfm_seven_skip_worker.py')
            sandbox=modal.Sandbox.create('/bin/bash','-c',command,app=app,name=f'seven-skip-{domain}-v1',image=specific,
                gpu='A100-80GB',timeout=LIFETIME,cpu=(4,4),memory=(65536,65536),volumes={'/results':volume},
                secrets=[],include_oidc_identity_token=False,
                env={'PYTHONPATH':'/experiment','HF_HOME':'/tmp/skip-hf','HF_HUB_DISABLE_IMPLICIT_TOKEN':'1','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1'},workdir='/experiment')
            record(domain,status='submitted',sandbox_id=sandbox.object_id,app_id=app.app_id,deadline_epoch=deadline)
            return {'domain':domain,'sandbox_id':sandbox.object_id,'poll':sandbox.poll()}
        except BaseException as e:
            record(domain,status='create_failed_or_ambiguous',error=repr(e));return {'domain':domain,'error':repr(e)}
    with ThreadPoolExecutor(max_workers=7) as pool:
        for f in as_completed([pool.submit(dispatch,d) for d in manifest['domains']]):print(json.dumps(f.result()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:launch()
    else:print(json.dumps(prepare()))
