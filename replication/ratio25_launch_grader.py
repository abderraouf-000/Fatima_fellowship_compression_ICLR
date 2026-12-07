"""One isolated CPU attempt per25% coding bundle; never retry or create GPU work."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

from replication.protocol import atomic_json
from replication.ratio25_protocol import PHASE
from replication.ratio25_results import (ROOT,EVIDENCE,BoundedReader,phase_lock,write_once,
    json_bytes,sha,build_coding_bundle)

CACHE_SHA='5bfbb9446c4b7a90b580f54dcc7a02e1d0edea43bba9365e6014f39ab5c6d516'
CACHE=ROOT/'replication_evidence/grader/coding_grader_cache.tar.gz'
GRADER_SECONDS=3600
RESERVATION=Decimal('.26')
GRADING_HOLD=Decimal('9.36')
MAX_CONCURRENT=6
MAX_ATTEMPTS=36
MAX_LOG_BYTES=32*1024**2
GRADER_SOURCES=('replication/grade_saved.py','replication/frozen_tasks.py',
                'replication/coding_bundle.py','replication/ratio25_results.py',
                'replication/ratio25_launch_grader.py','replication/ratio25_protocol.py',
                'replication/protocol.py','replication/consolidate_results.py',
                'replication/ratio25_calibration_refs.json')


def attempts(evidence):
    folder=Path(evidence)/'graders'
    return [(p,json.loads(p.read_bytes())) for p in sorted(folder.glob('*.json'))
            if not p.name.endswith('.results.json')]


def validate_phase(evidence=EVIDENCE):
    evidence=Path(evidence);ledger=json.loads((evidence/'launch.json').read_bytes())
    if ledger.get('phase')!=PHASE or Decimal(str(ledger.get('approved_cap_usd',0)))!=Decimal('300'):
        raise ValueError('Missing approved25% phase budget')
    if Decimal(str(ledger.get('grading_hold_usd',0)))!=GRADING_HOLD:raise ValueError('Missing36-attempt grading hold')
    commit=ledger.get('pushed_commit')
    if not isinstance(commit,str) or len(commit)!=40:raise ValueError('Missing tested/pushed source identity')
    preflight=evidence/'preflight.json'
    if sha(preflight.read_bytes())!=ledger.get('preflight_sha256'):raise ValueError('Preflight changed')
    ready=json.loads(preflight.read_bytes())
    if ready.get('status')!='passed':raise ValueError('Preflight has not passed')
    for name in GRADER_SOURCES:
        if sha((ROOT/name).read_bytes())!=ledger.get('source',{}).get(name):raise ValueError('Grader source differs from approved launch: '+name)
    return ledger


def reservation_check(prior,bundle_hash,identity):
    if any(r.get('phase')!=PHASE for _,r in prior):raise ValueError('Foreign grading attempt')
    if any(Decimal(r['reserved_usd'])!=RESERVATION for _,r in prior):raise ValueError('Grading reservation was changed or refunded')
    if any(r.get('identity')==identity or r.get('bundle_sha256')==bundle_hash for _,r in prior):return 'already_attempted'
    if len(prior)>=MAX_ATTEMPTS:raise ValueError('All36 grading attempts already reserved')
    total=sum((Decimal(r['reserved_usd']) for _,r in prior),Decimal(0))
    if total+RESERVATION>GRADING_HOLD:raise ValueError('Grading reservation exceeds$9.36 hold')
    active=[r for _,r in prior if r.get('status') not in ('completed','failed')]
    if len(active)>=MAX_CONCURRENT:return 'capacity_full'
    return 'ready'


def sandbox_kwargs(image,app,bundle_hash):
    # Capture output into bounded regular files, then emit at most8MiB per stream.
    # Generated programs still run only inside the unchanged official CPU grader.
    unpack='import tarfile; tarfile.open("/inputs/cache.tar.gz").extractall("/prepared",filter="data")'
    command=('set -eu; P=/.uv/.venv/bin/python; "$P" -c '+shlex.quote(unpack)+'; '
             'ulimit -f 16384; set +e; "$P" /inputs/grade_saved.py --bundle /inputs/bundle.json --sha256 '+bundle_hash+
             ' > /tmp/grade.stdout 2> /tmp/grade.stderr; result=$?; '
             'head -c 8388608 /tmp/grade.stdout; head -c 8388608 /tmp/grade.stderr >&2; exit "$result"')
    kwargs=dict(app=app,image=image,timeout=GRADER_SECONDS,cpu=(1,1),memory=(4096,4096),gpu=None,
                block_network=True,include_oidc_identity_token=False,secrets=[],volumes={},network_file_systems={},
                env={'HF_HOME':'/prepared/hf','HF_HUB_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','HF_ALLOW_CODE_EVAL':'1',
                     'QWEN_ISOLATED_CPU_GRADER':'no-network-no-secrets-no-volumes','PYTHONDONTWRITEBYTECODE':'1'})
    return ('/bin/bash','-c',command),kwargs


def submit(identity,evidence=EVIDENCE,cache=CACHE):
    evidence=Path(evidence);cache=Path(cache)
    ledger=validate_phase(evidence)
    bundle=build_coding_bundle(identity,evidence);bundle_hash=sha(bundle.read_bytes())
    if sha(cache.read_bytes())!=CACHE_SHA:raise ValueError('Frozen grading cache changed')
    with phase_lock(evidence,'grading'):
        prior=attempts(evidence);decision=reservation_check(prior,bundle_hash,identity)
        if decision!='ready':return {'identity':identity,'status':decision}
        rates=json.loads(subprocess.check_output(['/Users/tausifiqbal/Library/Python/3.13/bin/modal','billing','rates','--json'],text=True))
        ceiling=(Decimal(rates['cpu_hour_cost_sandbox'])+4*Decimal(rates['mem_gib_hour_cost_sandbox']))*Decimal(GRADER_SECONDS)/3600
        if ceiling>RESERVATION:raise ValueError('Current grading rate exceeds$0.26 attempt reservation')
        record={'phase':PHASE,'identity':identity,'status':'reserved_before_create','reserved_at':time.time(),
                'reserved_usd':str(RESERVATION),'compute_ceiling_usd':str(ceiling),'seconds':GRADER_SECONDS,
                'cpu':[1,1],'memory_mib':[4096,4096],'bundle_sha256':bundle_hash,'cache_sha256':CACHE_SHA,
                'grader_source_sha256':sha((ROOT/'replication/grade_saved.py').read_bytes()),
                'phase_launch_sha256':sha((evidence/'launch.json').read_bytes()),'pushed_commit':ledger['pushed_commit'],
                'network':False,'secrets':False,'volumes':False,'gpu':False,'automatic_retries':0}
        path=evidence/'graders'/(identity+'.json');write_once(path,json_bytes(record))
        import modal
        try:
            image=modal.Image.from_id('im-kkPBL08aPkFveTcQeaBiHv')
            image=image.add_local_file(str(bundle.resolve()),'/inputs/bundle.json',copy=False).add_local_file(str(cache.resolve()),'/inputs/cache.tar.gz',copy=False)
            image=image.add_local_file(str(ROOT/'replication/grade_saved.py'),'/inputs/grade_saved.py',copy=False)
            args,kwargs=sandbox_kwargs(image,modal.App.lookup('qwen3-score-variation',create_if_missing=False),bundle_hash)
            sb=modal.Sandbox.create(*args,**kwargs)
            record.update(status='submitted',sandbox_id=sb.object_id);atomic_json(path,record)
        except BaseException as error:
            record.update(status='failed_or_ambiguous',error=repr(error));atomic_json(path,record);raise
        return {'identity':identity,'status':'submitted','sandbox_id':record['sandbox_id'],'reserved_usd':str(RESERVATION)}


def bounded_log(stream,reader,label):
    reader.reserve(label,MAX_LOG_BYTES)
    chunks=[];received=0
    try:
        for chunk in stream:
            data=chunk.encode() if isinstance(chunk,str) else chunk
            received+=len(data)
            if received>MAX_LOG_BYTES:raise ValueError('Grader log exceeded read bound')
            chunks.append(data)
    finally:
        if hasattr(stream,'close'):stream.close()
    return b''.join(chunks)


def validate_grade(result,bundle_raw):
    bundle=json.loads(bundle_raw)
    if result.get('identity')!=bundle['identity'] or result.get('bundle_sha256')!=sha(bundle_raw):raise ValueError('CPU grade identity mismatch')
    samples=result.get('samples',[]);expected=bundle['samples']
    if len(samples)!=len(expected) or {s['doc_id'] for s in samples}!={s['doc_id'] for s in expected}:raise ValueError('CPU grade coverage mismatch')


def collect(evidence=EVIDENCE):
    import modal
    evidence=Path(evidence);results=[]
    # No volume is mounted or read by grading. The reader is used only to book
    # bounded stdout/stderr transfer in the same phase-wide egress ledger.
    reader=BoundedReader(None,evidence)
    with phase_lock(evidence,'grading'):
        for path,record in attempts(evidence):
            identity=record['identity'];result_path=path.with_name(identity+'.results.json')
            if result_path.exists():continue
            if record.get('status')=='failed':continue
            if 'sandbox_id' not in record:
                results.append({'identity':identity,'status':'requires_reconciliation'});continue
            sb=modal.Sandbox.from_id(record['sandbox_id']);code=sb.poll()
            if code is None:continue
            out_path=path.with_name(identity+'.stdout.txt');err_path=path.with_name(identity+'.stderr.txt')
            stdout=out_path.read_bytes() if out_path.exists() else bounded_log(sb.stdout,reader,identity+':stdout')
            stderr=err_path.read_bytes() if err_path.exists() else bounded_log(sb.stderr,reader,identity+':stderr')
            write_once(out_path,stdout);write_once(err_path,stderr)
            record.update(status='completed' if code==0 else 'failed',exit_code=code,finished_at=time.time());atomic_json(path,record)
            if code:
                results.append({'identity':identity,'status':'failed','exit_code':code});continue
            values=[json.loads(line.split('=',1)[1]) for line in stdout.decode().splitlines() if line.startswith('QWEN_GRADES_JSON=')]
            if len(values)!=1:raise ValueError('Missing or duplicate CPU grading result')
            bundle=build_coding_bundle(identity,evidence);validate_grade(values[0],bundle.read_bytes())
            write_once(result_path,json_bytes(values[0]));results.append({'identity':identity,'status':'graded','metrics':values[0]['metrics']})
    return results


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--identity');parser.add_argument('--collect',action='store_true');args=parser.parse_args()
    if args.collect:print(json.dumps(collect()))
    if args.identity:print(json.dumps(submit(args.identity)))


if __name__=='__main__':main()
