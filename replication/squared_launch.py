"""Explicit single submission of the approved codealpaca squared-REAP comparison."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys
import time

from replication.ratio25_launch import source_hashes, reserve
from replication.ratio25_results import sha,write_once,json_bytes
from replication.squared_reap import ROOT, PHASE, CAP, proposal, inventory
from replication.squared_preflight import preflight, require
from replication.squared_modal import SPEC, IMAGE_ID, VOLUMES, build_deployment, validate_manifest
from replication.protocol import atomic_json

EVIDENCE=ROOT/'replication_evidence/squared_reap_codealpaca_v1'


def prepare():
    rows=inventory()
    groups={f'codealpaca_{s}':[r['identity'] for r in rows if r['seed']==s] for s in (1005,1006)}
    manifest=dict(phase=PHASE,spec=SPEC,source=source_hashes(),image=IMAGE_ID,
                  volumes=VOLUMES,groups=groups,inventory=rows)
    validate_manifest(manifest)
    return manifest


def check_cloud():
    import modal
    import asyncio
    from modal.client import _Client
    from modal_proto import api_pb2
    async def image():
        c=await _Client.from_env()
        info=await c.stub.ImageFromId(api_pb2.ImageFromIdRequest(image_id=IMAGE_ID))
        require(info.image_id==IMAGE_ID, 'Missing execution image')
    asyncio.run(image())
    apps=json.loads(subprocess.check_output([sys.executable,'-m','modal','app','list','--json']))
    require(not any(a['description']==PHASE for a in apps),'Existing app for this phase')
    out=modal.Volume.from_name(VOLUMES['/outputs'],create_if_missing=False)
    require(not any(e.path.strip('/')==PHASE for e in out.listdir('/')),'Existing output directory')
    from replication.ratio25_protocol import calibration_refs
    from replication.protocol import MODEL_REVISION
    from concurrent.futures import ThreadPoolExecutor
    def check(ref):
        expected={a['path'].removeprefix('/outputs/'):a['bytes'] for a in ref['artifacts']}
        paths={str(Path(p).parent) for p in expected}
        found={x.path.lstrip('/'):x.size for d in paths for x in out.listdir(d)}
        require(len(expected)==144 and all(found.get(p)==v for p,v in expected.items()),'Missing tensors')
    with ThreadPoolExecutor(2) as executor:
        list(executor.map(check,[r for k,r in calibration_refs().items() if k.startswith('codealpaca_')]))
    hub=modal.Volume.from_name(VOLUMES['/model-cache'],create_if_missing=False)
    names=[Path(x.path).name for x in hub.listdir('hub/models--Qwen--Qwen3-30B-A3B/snapshots/'+MODEL_REVISION)]
    require(sum(s.endswith('.safetensors') for s in names)==16 and 'tokenizer.json' in names,'Model incomplete')
    prepared=modal.Volume.from_name(VOLUMES['/prepared'],create_if_missing=False)
    require({'antlr411','runtime_v2','hf'}<={e.path.strip('/') for e in prepared.listdir('/')},'Missing dependencies')
    return dict(checked_at=time.time(), calibration_files=288, model_shards=16, image=IMAGE_ID,
                phase_absent=True, full_tensor_hashes='verified by each worker before inference')


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--launch',action='store_true')
    args=parser.parse_args()
    ledger=EVIDENCE/'launch.json'
    if ledger.exists():
        raise ValueError('Prior reservation exists. Do not repeat submission.')
    plan=prepare()
    snapshot=json.loads((EVIDENCE/'offline_preflight.json').read_bytes())
    checked=preflight()
    require(all(snapshot[k]==v for k,v in checked.items()), 'Offline evidence drift')
    require(checked['inventory']==plan['inventory'], 'Inventory drift')
    rates=json.loads(subprocess.check_output([sys.executable,'-m','modal','billing','rates','--json']))
    budget=proposal(rates)
    cloud=check_cloud()
    print(json.dumps(dict(scope=len(plan['inventory']),cloud=cloud,proposal=budget)),flush=True)
    if not args.launch:
        return
    require(CAP==25 and Decimal(budget['total'])<=CAP, 'Over budget')
    require(not git('status','--porcelain','--untracked-files=no'), 'Tracked edits pending')
    require(set(plan['source'])<=set(git('ls-files').splitlines()), 'Uncommitted source')
    head=git('rev-parse','HEAD')
    require(head==git('rev-parse','@{upstream}'), 'Unpushed changes')
    tests=json.loads((EVIDENCE/'tested.json').read_bytes())
    require(tests['source']==plan['source'] and tests['status']=='passed' and tests['pushed_commit']==head,'Testing identity mismatch')
    frozen=json_bytes(plan)
    write_once(EVIDENCE/'manifest.json',frozen)
    write_once(EVIDENCE/'preflight_metadata.json',json_bytes(cloud))
    record=dict(phase=PHASE,status='reserved_before_submit',approved_cap_usd=str(CAP),
        reserved_usd=budget['total'],grading_hold_usd='3.12',pricing=budget,rates=rates,reserved_at=time.time(),
        source=plan['source'],pushed_commit=head,manifest_sha256=sha(frozen),spec=SPEC,submissions={},
        storage_limit_bytes=6*1024**3,egress_limit_bytes=20*1024**3,automatic_retries=0)
    reserve(ledger,record)
    try:
        app,fn=build_deployment(ROOT,EVIDENCE/'manifest.json',plan['source'])
        with app.run(detach=True):
            record['app_id']=app.app_id
            atomic_json(ledger,record)
            for key in plan['groups']:
                record['submissions'][key]=dict(status='submitting',submitted_at=time.time())
                atomic_json(ledger,record)
                call=fn.spawn(key,dict(status='reserved_before_submit',group=key,
                        source=plan['source'],manifest_sha256=sha(frozen)))
                record['submissions'][key].update(status='submitted',call_id=call.object_id)
                atomic_json(ledger,record)
                print(key,app.app_id,call.object_id,flush=True)
        record['status']='submitted'
        atomic_json(ledger,record)
    except BaseException as exc:
        record.update(status='failed_or_ambiguous_do_not_repeat',error=repr(exc))
        atomic_json(ledger,record)
        raise


if __name__=='__main__':
    main()
