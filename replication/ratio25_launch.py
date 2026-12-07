"""Prepare or explicitly launch exactly one approved $300 phase; never retries."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
from replication.protocol import atomic_json
from replication.ratio25_modal import SPEC, pricing, validate_manifest, build_deployment

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT/'replication_evidence/ratio25_20261207'


def source_hashes():
    paths = [p for directory in ('src','replication') for p in (ROOT/directory).rglob('*.py')]
    paths.append(ROOT/'replication/ratio25_calibration_refs.json')
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def prepare():
    from replication.ratio25_protocol import inventory, PHASE
    rows=inventory()
    manifest={'phase':PHASE,'status':'frozen','spec':SPEC,'inventory':rows,'source':source_hashes(),
              'groups':{}}
    for row in rows:
        key=f"{row['calibration']}_{row['seed']}"
        manifest['groups'].setdefault(key,[]).append(row['identity'])
    validate_manifest(manifest)
    return manifest


def reserve(path, record):
    with Path(path).open('x') as f:
        json.dump(record,f,indent=2)
        f.flush()
        __import__('os').fsync(f.fileno())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--launch',action='store_true')
    args=parser.parse_args()
    EVIDENCE.mkdir(parents=True,exist_ok=True)
    ledger=EVIDENCE/'launch.json'
    if ledger.exists():
        raise ValueError('Phase already reserved/submitted; reconcile without repeating create')
    manifest=prepare()
    rates=json.loads(subprocess.check_output(['/Users/tausifiqbal/Library/Python/3.13/bin/modal','billing','rates','--json'],text=True))
    budget=pricing(rates)
    if not args.launch:
        atomic_json(EVIDENCE/'manifest.json',manifest)
        atomic_json(EVIDENCE/'quote.json',dict(budget,rates=rates,checked_at=time.time()))
        print(json.dumps({'evaluations':90,'groups':6,'pricing':budget,'launch':False}))
        return
    frozen_raw=(EVIDENCE/'manifest.json').read_bytes()
    if json.loads(frozen_raw)!=manifest:
        raise ValueError('Frozen manifest differs from tested source/inventory')
    preflight_raw=(EVIDENCE/'preflight.json').read_bytes()
    preflight=json.loads(preflight_raw)
    if preflight.get('status')!='passed' or preflight.get('source')!=manifest['source']:
        raise ValueError('Preflight missing or source changed after tests')
    metadata=json.loads((EVIDENCE/'preflight_metadata.json').read_text())
    if metadata.get('status')!='passed_read_only_availability_checks':
        raise ValueError('Cloud metadata preflight failed')
    # No deployment of uncommitted or unpushed code.
    tracked=subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT,text=True)
    if tracked.strip():raise ValueError('Tracked files are dirty')
    tracked_source=set(subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines())
    if not set(manifest['source']).issubset(tracked_source):
        raise ValueError('Deployment contains uncommitted source files')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    upstream=subprocess.check_output(['git','rev-parse','@{upstream}'],cwd=ROOT,text=True).strip()
    if head!=upstream:raise ValueError('Source must be pushed before launch')
    record={'phase':manifest['phase'],'status':'reserved_before_submit','approved_cap_usd':'300',
        'reserved_usd':budget['reserved_usd'],'grading_hold_usd':'9.36','ancillary_hold_usd':'5',
        'pricing':budget,'rates':rates,'reserved_at':time.time(),'pushed_commit':head,'source':manifest['source'],
        'manifest_sha256':hashlib.sha256(frozen_raw).hexdigest(),'preflight_sha256':hashlib.sha256(preflight_raw).hexdigest(),
        'spec':SPEC,'submissions':{},'authorization':'User explicitly requested implementation of the finalized $300 25% plan',
        'storage_limit_bytes':20*1024**3,'egress_limit_bytes':20*1024**3,'old_ledgers_unchanged':True}
    reserve(ledger,record)
    try:
        app,function=build_deployment(ROOT,EVIDENCE/'manifest.json',manifest['source'])
        with app.run(detach=True):
            record['app_id']=app.app_id;atomic_json(ledger,record)
            for key in manifest['groups']:
                record['submissions'][key]={'status':'submitting','submitted_at':time.time()}
                atomic_json(ledger,record)
                auth={'status':'reserved_before_submit','group':key,'source':manifest['source'],
                      'manifest_sha256':record['manifest_sha256']}
                call=function.spawn(key,auth)
                record['submissions'][key].update(status='submitted',call_id=call.object_id)
                atomic_json(ledger,record)
                print(json.dumps({'group':key,'call_id':call.object_id}),flush=True)
        record['status']='submitted';atomic_json(ledger,record)
    except BaseException as error:
        record.update(status='failed_or_ambiguous_do_not_repeat',error=repr(error));atomic_json(ledger,record)
        raise


if __name__=='__main__':
    main()
