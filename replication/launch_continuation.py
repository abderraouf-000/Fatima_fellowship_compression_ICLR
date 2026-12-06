"""Explicit approval gate for continuation; default is a local/read-only check."""
import argparse,hashlib,json,subprocess,tarfile,time
from decimal import Decimal
from pathlib import Path
from replication.protocol import atomic_json
from replication.continuation_admission import quote, recorded_supervisor_timeout

ROOT=Path(__file__).resolve().parents[1];E=ROOT/'replication_evidence'


def restore_source(original, expected_archive_sha):
    archive=E/'launched_execution_source.tar.gz'
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=expected_archive_sha:
        raise ValueError('Original source archive changed')
    destination=E/'continuation_original_source'
    with tarfile.open(archive) as tar:
        for name,digest in original['source'].items():
            if name.startswith('/') or '..' in Path(name).parts:raise ValueError('Invalid source path')
            data=tar.extractfile(name).read()
            if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Original source mismatch')
            target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if target.read_bytes()!=data:raise ValueError('Restored source changed')
            else:
                with target.open('xb') as handle:handle.write(data)
    return destination


def main():
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true')
    p.add_argument('--approved-total-cap-usd',type=Decimal);p.add_argument('--approve-interrupted',action='store_true')
    a=p.parse_args();manifest_path=E/'continuation_02_manifest.json'
    manifest_raw=manifest_path.read_bytes();manifest=json.loads(manifest_raw)
    original_raw=(E/'gpu_launch_01.json').read_bytes();original=json.loads(original_raw)
    if hashlib.sha256(original_raw).hexdigest()!=manifest['original_ledger_sha256']:
        raise ValueError('Original launch evidence changed')
    if manifest['status']!='frozen_pending_approval':raise ValueError('No frozen terminal-state admission')
    expected_limits={key:(5400 if key in ('codealpaca_1005','codealpaca_1006','tulu_math_1005') else 9000)
                     for key in original['submissions']}
    if manifest['group_runtime_seconds']!=expected_limits or set(manifest['groups'])!=set(expected_limits):
        raise ValueError('Worker scope or lifetime changed from the priced proposal')
    pending=sum(len(group['missing']) for group in manifest['groups'].values())
    if pending!=manifest['pending_evaluations']:raise ValueError('Pending count mismatch')
    if not pending:
        print('All evaluations are complete; no continuation is needed.')
        return
    interrupted=any(g['interrupted'] for g in manifest['groups'].values())
    if a.launch and interrupted and not a.approve_interrupted:
        raise ValueError('Explicit interrupted-operation approval required')
    rates=json.loads(subprocess.check_output(['/Users/tausifiqbal/Library/Python/3.13/bin/modal','billing','rates','--json'],text=True))
    attempts=[]
    for path in E.glob('*.json'):
        try:v=json.loads(path.read_text())
        except (ValueError,OSError):continue
        if isinstance(v,dict) and v.get('bundle_sha256') and v.get('cache_sha256') and 'reserved_usd' in v:attempts.append(v)
    if len(attempts)>39:raise ValueError('Unexpected grading attempt count')
    pricing=quote(rates,original,sum((Decimal(x['reserved_usd']) for x in attempts),Decimal(0)),39-len(attempts))
    restored=restore_source(original,manifest['source_archive_sha256'])
    source=dict(original['source'])
    for name in ('continuation_admission.py','continuation_runtime.py','modal_continuation.py'):
        path='replication/'+name;source[path]=hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
    print(json.dumps({'pricing':pricing,'pending_evaluations':manifest['pending_evaluations'],
                      'interrupted_requires_approval':interrupted,'launch':a.launch},indent=2),flush=True)
    if not a.launch:return
    preflight_raw=(E/'continuation_preflight.json').read_bytes();preflight=json.loads(preflight_raw)
    if preflight.get('status')!='passed':raise ValueError('Continuation preflight did not pass')
    for name,digest in preflight['source'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Continuation source changed since tests: '+name)
    if a.approved_total_cap_usd is None or a.approved_total_cap_usd<Decimal(pricing['total_envelope_usd']):
        raise ValueError('Approved cap does not cover the entire continuation and remaining grading/storage')
    import modal
    for key,attempt in original['submissions'].items():
        try:modal.FunctionCall.from_id(attempt['call_id']).get(timeout=0)
        except TimeoutError:raise ValueError('Original worker still active: '+key)
        except Exception as error:
            if type(error).__name__ not in ('FunctionTimeoutError','CalledProcessError') and not recorded_supervisor_timeout(error):raise
    record={'status':'reserved_before_submit','reserved_at':time.time(),
            'approved_total_cap_usd':str(a.approved_total_cap_usd),'pricing':pricing,
            'reserved_usd':pricing['new_gpu_reservation_usd'],'manifest_sha256':hashlib.sha256(manifest_raw).hexdigest(),
            'source':source,'approve_interrupted':a.approve_interrupted,'submissions':{},
            'preflight_sha256':hashlib.sha256(preflight_raw).hexdigest(),
            'prior_permanent_reservations_unchanged':True,
            'ancillary_hold_reallocation':'Only unspent contingency is reassigned; all prior submitted reservations and storage/grading needs remain counted.'}
    ledger=E/'gpu_continuation_02.json'
    with ledger.open('x') as handle:json.dump(record,handle,indent=2)
    try:
        from replication.modal_continuation import build_deployment
        app,functions=build_deployment(restored,manifest_path,source)
        with app.run(detach=True):
            record['app_id']=app.app_id;atomic_json(ledger,record)
            for key,group in manifest['groups'].items():
                if not group['missing']:continue
                seconds=manifest['group_runtime_seconds'][key]
                authorization=dict(status='reserved_before_submit',group=key,max_seconds=seconds,source=source,
                                   manifest_sha256=record['manifest_sha256'],approve_interrupted=a.approve_interrupted,
                                   absolute_stop_at=record['reserved_at']+60+seconds)
                record['submissions'][key]={'status':'submitting'};atomic_json(ledger,record)
                call=functions[seconds].spawn(key,authorization)
                record['submissions'][key]={'status':'submitted','call_id':call.object_id,'submitted_at':time.time()}
                atomic_json(ledger,record);print(json.dumps({'group':key,'call_id':call.object_id}),flush=True)
        record['status']='submitted';atomic_json(ledger,record)
    except BaseException as error:
        record.update(status='failed_or_ambiguous_do_not_repeat',error=repr(error));atomic_json(ledger,record);raise


if __name__=='__main__':main()
