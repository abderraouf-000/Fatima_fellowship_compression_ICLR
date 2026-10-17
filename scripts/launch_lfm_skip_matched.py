"""User-authorized eight-output skip-thinking diagnostic; no calibration/retries."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import launch_lfm_domains as base
from scripts.lfm_domain_bundle import verify_scoring
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash

PREP=base.PREP
SNAPSHOT=PREP/'recovered/1792267243913676000'
KEY='skip_matched:coding_tool_v1'


def prepare():
    config=json.loads((ROOT/'configs/lfm_seven_domains_screen.json').read_text())
    domains={}
    for domain in ('coding','tool_calling'):
        prepared,ph=read_checkpoint(PREP/'prepared'/f'{domain}.json')
        statistics,sh=read_checkpoint(SNAPSHOT/domain/'statistics.json')
        masks,mh=read_checkpoint(SNAPSHOT/domain/'masks.json')
        model=read_checkpoint(SNAPSHOT/domain/'model.json')[0]
        verify_scoring(model['config'],statistics,masks,prepared,config)
        example=prepared['evaluation'][0]['example']
        domains[domain]={'item_id':example['id'],'example_sha256':canonical_hash(example),'prepared_sha256':ph,'statistics_sha256':sh,'masks_sha256':mh}
    result={'study':'skip_thinking_matched_v1','domains':domains,'protocol_sha256':canonical_hash(config),
            'selection':'First already-frozen coding and tool-calling questions; observed replaceability failures. Diagnostic selected after observing failures; not unbiased benchmark.',
            'only_generation_change':'Append </think> newline to native prompt; boundary originates from input',
            'conditions':config['conditions'],'max_new_tokens':8192,'per_response_seconds':900,
            'outputs':8,'calibration_rerun':False,'automatic_scaleup':False}
    path=PREP/'skip_matched_manifest.json'
    if path.exists():
        if read_checkpoint(path)[0]!=result:raise ValueError('Frozen manifest differs')
    else:save_checkpoint(path,result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    manifest=prepare()
    if not a.launch:print(json.dumps(manifest));return
    import modal
    ledger=read_checkpoint(PREP/'new_study_ledger.json')[0]
    for key,r in ledger['reservations'].items():
        if key.startswith('generate:') and modal.Sandbox.from_id(r['sandbox_id']).poll() is None:
            raise ValueError('Original domain worker still active')
    source=base.verify_source()
    rates=json.loads(subprocess.check_output([base.MODAL,'billing','rates','--json'],text=True))
    live=json.loads(subprocess.check_output([base.MODAL,'container','list','--json'],text=True))
    save_checkpoint(PREP/f'skip_live_{int(time.time())}.json',{'rates':rates,'containers':live})
    quote=replace(base.quote(rates,True),max_runtime_seconds=9000)
    config={'stage':'skip_matched','manifest_sha256':canonical_hash(manifest),**source,
            'lifetime_seconds':9000,'cpu':[4,4],'memory_mib':[65536,98304],'image_id':base.IMAGE,
            'no_retries':True,'no_build':True,'calibration_rerun':False}
    base.reserve(KEY,config,quote.worst_case_usd())
    image=modal.Image.from_id(base.IMAGE)
    for name in base.files():image=image.add_local_file(str(ROOT/name),f'/experiment/{name}',copy=False)
    image=image.add_local_file(str(PREP/'skip_matched_manifest.json'),'/reuse/manifest.json',copy=False)
    for domain in manifest['domains']:
        image=image.add_local_file(str(PREP/'prepared'/f'{domain}.json'),f'/reuse/{domain}/prepared.json',copy=False)
        for name in ('model.json','statistics.json','masks.json'):
            image=image.add_local_file(str(SNAPSHOT/domain/name),f'/reuse/{domain}/{name}',copy=False)
    app=modal.App.lookup(base.APP,create_if_missing=False)
    volume=modal.Volume.from_name('lfm-skip-matched-20261018',create_if_missing=True,version=2);volume.hydrate()
    deadline=time.time()+8880
    command=base.entry('generate','unused',deadline)
    command=command.replace(f'scripts/lfm_domain_worker.py --domain unused --deadline-epoch {deadline}',f'scripts/lfm_skip_matched.py --deadline-epoch {deadline}')
    try:
        sandbox=modal.Sandbox.create('/bin/bash','-c',command,app=app,name='lfm-skip-matched-v1',image=image,
            gpu='A100-80GB',timeout=9000,cpu=(4,4),memory=(65536,98304),volumes={'/results':volume},
            env={'PYTHONPATH':'/experiment','HF_HOME':'/tmp/skip-hf','HF_HUB_DISABLE_IMPLICIT_TOKEN':'1','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1'},workdir='/experiment')
        base.record(KEY,status='submitted',sandbox_id=sandbox.object_id,app_id=app.app_id,deadline_epoch=deadline)
        print(json.dumps({'sandbox_id':sandbox.object_id,'app_id':app.app_id,'reserved_usd':str(quote.worst_case_usd()),'poll':sandbox.poll()}),flush=True)
    except BaseException as error:
        base.record(KEY,status='create_failed_or_ambiguous',error=repr(error));raise


if __name__=='__main__':main()
