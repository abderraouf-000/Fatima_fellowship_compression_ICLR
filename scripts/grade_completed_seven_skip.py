"""Admit and grade completed dependency-free domains; no GPU or automatic retries."""
import argparse
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import launch_lfm_domains as base
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash
PHASE=base.PREP/'seven_skip_160'
SUPPORTED={'tool_calling','commonsense','science','entity_extraction'}

def recover_completed(domain):
    """Reuse immutable verified artifacts; fetch only missing files and final status."""
    import modal
    from concurrent.futures import ThreadPoolExecutor
    ledger=read_checkpoint(PHASE/'ledger.json')[0];r=ledger['reservations'][domain]
    if modal.Sandbox.from_id(r['sandbox_id']).poll()!=0:
        raise ValueError('Domain has not exited successfully')
    volume=modal.Volume.from_name(r['volume'],version=2)
    target=PHASE/'completed_recovery'/domain/str(time.time_ns())
    names=['status.json','phase_manifest.json','protocol.json','data_identity.json','runtime.json','model.json','statistics.json','masks.json','generation.json']
    names += [f'prompt_{i:02d}.json' for i in range(32)]
    names += [f'response_{i:02d}_{c}.json' for i in range(32) for c in ('unpruned','replaceability','reap','least_frequency')]
    snapshots=sorted((PHASE/'recovered').iterdir(),reverse=True)
    def fetch(name):
        value=None
        if name!='status.json':
            for snapshot in snapshots:
                path=snapshot/domain/name
                if path.exists():
                    value=read_checkpoint(path)[0];break
        if value is None:
            raw=bytearray()
            for chunk in volume.read_file('/run/'+name):
                raw.extend(chunk)
                if len(raw)>16*1024**2:raise ValueError('Oversized file')
            e=json.loads(raw)
            if e['schema_version']!=1 or canonical_hash(e['payload'])!=e['payload_sha256']:raise ValueError('Corrupt provider artifact')
            value=e['payload']
        save_checkpoint(target/domain/name,value)
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,names))
    result={'directory':str(target),'domains':[{'domain':domain,'exit_code':0}], 'immutable_snapshot_reuse':True}
    path=PHASE/f'completed_{domain}_recovery.json';old=read_checkpoint(path)[1] if path.exists() else None
    save_checkpoint(path,result,expected_previous_sha256=old)
    print(json.dumps({'recovered':domain,'directory':str(target),'files':len(names)}))

def prepare(domain):
    from transformers import AutoTokenizer
    from scripts.lfm_domain_bundle import build_bundle
    from scripts.lfm_domain_cpu_grader import validate_bundle
    ledger=read_checkpoint(PHASE/'ledger.json')[0]
    dedicated=PHASE/f'completed_{domain}_recovery.json'
    recovery=read_checkpoint(dedicated if dedicated.exists() else PHASE/'latest_status.json')[0]
    record=next(x for x in recovery['domains'] if x['domain']==domain)
    if record.get('exit_code')!=0 or record.get('recovery_error'):raise ValueError('Completed successful recovery required')
    config=json.loads((ROOT/'configs/lfm_seven_domains_screen.json').read_text())
    manifest=read_checkpoint(PHASE/'manifest.json')[0]
    prepared=read_checkpoint(base.PREP/'prepared'/f'{domain}.json')[0]
    tokenizer=AutoTokenizer.from_pretrained(config['model_id'],revision=config['model_revision'],local_files_only=True,trust_remote_code=False)
    launch={'sandbox_id':ledger['reservations'][domain]['sandbox_id'],'config':dict(ledger['source'],domain=domain,protocol_sha256=manifest['original_protocol_sha256'])}
    bundle=build_bundle(Path(recovery['directory'])/domain,prepared,config,launch,tokenizer,skip_manifest=manifest)
    validate_bundle(bundle)
    path=PHASE/f'grading_{domain}_bundle.json'
    if path.exists():
        if read_checkpoint(path)[0]!=bundle:raise ValueError('Existing bundle differs')
    else:save_checkpoint(path,bundle)
    print(json.dumps({'admitted':domain,'cases':len(bundle['cases']),'sha256':bundle['bundle_sha256']}))

def update(domain,**fields):
    p=PHASE/'ledger.json';v,h=read_checkpoint(p);v['grading_attempts'][domain].update(fields);save_checkpoint(p,v,expected_previous_sha256=h)

def launch(domain):
    import modal
    from scripts.lfm_domain_cpu_grader import validate_bundle
    from scripts.lfm_pilot_code_grader import RUNTIME_MARKER
    source=base.verify_source();bundle=read_checkpoint(PHASE/f'grading_{domain}_bundle.json')[0];validate_bundle(bundle)
    rates=json.loads(subprocess.check_output([base.MODAL,'billing','rates','--json'],text=True))
    live=json.loads(subprocess.check_output([base.MODAL,'container','list','--json'],text=True))
    save_checkpoint(PHASE/f'grading_preflight_{domain}_{time.time_ns()}.json',{'rates':rates,'live':live})
    quote=replace(base.quote(rates,False),cpu_cores=1,memory_gib=4,max_runtime_seconds=900,storage_gib=0,fixed_cost_usd='0.25',buffer_fraction='0.1')
    amount=quote.worst_case_usd();path=PHASE/'ledger.json';ledger,h=read_checkpoint(path)
    if modal.Sandbox.from_id(ledger['reservations'][domain]['sandbox_id']).poll()!=0:raise ValueError('GPU run not complete')
    attempts=ledger.setdefault('grading_attempts',{})
    if domain in attempts:raise ValueError('Attempt already reserved; never repeat ambiguous create')
    spent=sum(Decimal(x['reserved_usd']) for x in attempts.values())
    if spent+amount>Decimal(ledger['grading_and_ancillary_allowance_usd']) or Decimal(ledger['total_reserved_usd'])>Decimal('160'):raise ValueError('Phase allowance exceeded')
    attempts[domain]={'reserved_usd':str(amount),'status':'reserved_before_create','bundle_sha256':bundle['bundle_sha256'],**source,'lifetime_seconds':900,'cpu':[1,1],'memory_mib':[4096,4096],'network':False,'gpu':False,'volumes':False,'secrets':False,'retries':False}
    save_checkpoint(path,ledger,expected_previous_sha256=h)
    image=modal.Image.from_id(base.IMAGE)
    for name in base.files():image=image.add_local_file(str(ROOT/name),f'/experiment/{name}',copy=False)
    image=image.add_local_file(str(PHASE/f'grading_{domain}_bundle.json'),'/inputs/bundle.json',copy=False)
    deadline=time.time()+870
    entry='set -eu\nif [ -x /.uv/.venv/bin/python ]; then P=/.uv/.venv/bin/python; else P=$(command -v python); fi\n'
    entry+='"$P" -c \'import json; from pathlib import Path; Path("/tmp/bundle.json").write_text(json.dumps(json.loads(Path("/inputs/bundle.json").read_text())["payload"]))\'\n'
    entry+=f'exec "$P" -B /experiment/scripts/lfm_domain_cpu_grader.py --bundle /tmp/bundle.json --deadline-epoch {deadline} --isolated-modal-sandbox\n'
    try:
        app=modal.App.lookup(base.APP,create_if_missing=False)
        sandbox=modal.Sandbox.create('/bin/bash','-c',entry,app=app,image=image,timeout=900,cpu=(1,1),memory=(4096,4096),gpu=None,block_network=True,include_oidc_identity_token=False,secrets=[],volumes={},network_file_systems={},env={'PYTHONPATH':'/experiment','PYTHONDONTWRITEBYTECODE':'1','LFM_CODE_GRADER_ISOLATION':RUNTIME_MARKER},workdir='/experiment')
        update(domain,status='submitted',sandbox_id=sandbox.object_id)
        print(json.dumps({'launched':domain,'sandbox_id':sandbox.object_id,'reserved_usd':str(amount)}))
    except BaseException as e:
        update(domain,status='create_failed_or_ambiguous',error=repr(e));raise

def recover(domain):
    import modal
    b=read_checkpoint(PHASE/f'grading_{domain}_bundle.json')[0]
    l=read_checkpoint(PHASE/'ledger.json')[0];s=modal.Sandbox.from_id(l['grading_attempts'][domain]['sandbox_id']);code=s.poll()
    if code is None:print('Grading running');return
    out,err=s.stdout.read(),s.stderr.read();dest=PHASE/'grading_recovered'/domain/str(time.time_ns())
    save_checkpoint(dest/'logs.json',{'stdout':out,'stderr':err,'exit_code':code})
    rows=[];final=None
    for line in out.splitlines():
        if not line.startswith('{'):continue
        row=json.loads(line)
        if row.get('bundle_sha256')!=b['bundle_sha256'] or final is not None:raise ValueError('Wrong grading log identity/order')
        if row['kind']=='grading_result':rows.append({k:v for k,v in row.items() if k not in ('kind','bundle_sha256')})
        elif row['kind']=='grading_complete':final=row
        elif row['kind']!='grading_start':raise ValueError('Incomplete grading')
    if final is None or len(rows)!=128 or final['results_sha256']!=canonical_hash(rows):raise ValueError('Incomplete grading; logs preserved')
    expected={x['response_sha256']:x for x in b['cases']}
    if len({r['response_sha256'] for r in rows})!=128:raise ValueError('Duplicate grade')
    summary={}
    for row in rows:
        case=expected[row['response_sha256']]
        if row['example_sha256']!=case['example_sha256']:raise ValueError('Wrong original test')
        c=case['response']['condition'];v=summary.setdefault(c,{'correct':0,'total':0,'errors':0,'strict_correct':0,'tp':0,'fp':0,'fn':0});o=row['outcome']
        v['total']+=1;v['correct']+=o['passed'] is True;v['errors']+=o['passed'] is None
        v['strict_correct']+=o.get('strict_format_outcome',o)['passed'] is True
        for k in ('tp','fp','fn'):v[k]+=o.get(k,0)
    report={'domain':domain,'exit_code':code,'bundle_sha256':b['bundle_sha256'],'rows':rows,'summary':summary,'logs':str(dest/'logs.json')}
    p=PHASE/f'grading_{domain}_verified.json';old=read_checkpoint(p)[1] if p.exists() else None;save_checkpoint(p,report,expected_previous_sha256=old)
    update(domain,status='grading_finished',exit_code=code,verified_results=str(p))
    print(json.dumps({'domain':domain,'exit_code':code,'summary':summary}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('domain',choices=sorted(SUPPORTED));p.add_argument('--action',choices=['prepare','launch','recover','recover_completed'],default='prepare');a=p.parse_args();globals()[a.action](a.domain)
