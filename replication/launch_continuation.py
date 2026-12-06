"""Explicit approval gate for continuation; default is a local/read-only check."""
import argparse,hashlib,json,subprocess,tarfile,time
from decimal import Decimal
from pathlib import Path
from replication.protocol import atomic_json
from replication.continuation_admission import quote, recorded_supervisor_timeout
from replication.execution_spec import (EXECUTION_SPEC, EXECUTION_SECONDS, OVERLAY_PATHS,
    validate_execution_spec, validate_frozen_scope, pending_identities)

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


def validate_authorization(value, manifest_sha256, manifest):
    if value.get('mode')!='uncapped_scoped' or value.get('scope')!='finish_remaining_24_frequency_evaluations':
        raise ValueError('Missing scoped user authorization')
    if value.get('manifest_sha256')!=manifest_sha256:
        raise ValueError('Authorization belongs to another manifest')
    if value.get('pending_identities')!=pending_identities(manifest):
        raise ValueError('Authorization scope differs from exact pending identities')
    if value.get('approve_interrupted') is not True:
        raise ValueError('Interrupted benchmarks are not authorized')
    if 'total_cap_usd' in value and value['total_cap_usd'] is not None:
        raise ValueError('Do not represent uncapped authorization as a fabricated monetary cap')
    return value


def validate_revision(manifest):
    parent_raw=Path(manifest['parent_manifest_path']).read_bytes()
    if hashlib.sha256(parent_raw).hexdigest()!=manifest['parent_manifest_sha256']:
        raise ValueError('Original frozen frontier changed')
    parent=json.loads(parent_raw)
    if manifest.get('recovery_parent_ledger_sha256'):
        previous_raw=Path(manifest['recovery_parent_ledger_path']).read_bytes()
        if hashlib.sha256(previous_raw).hexdigest()!=manifest['recovery_parent_ledger_sha256']:
            raise ValueError('Recovery parent launch record changed')
        previous=json.loads(previous_raw)
        if previous['manifest_sha256']!=manifest['parent_manifest_sha256']:
            raise ValueError('Recovery parent launch and manifest disagree')
        for field in ('pending_evaluations','original_ledger_sha256','source_archive_sha256'):
            if manifest[field]!=parent[field]:raise ValueError('Recovery changes original scope: '+field)
        if set(manifest['groups'])!=set(parent['groups']):raise ValueError('Recovery changes groups')
        for key,group in manifest['groups'].items():
            for field in ('completed','missing'):
                if group[field]!=parent['groups'][key][field]:
                    raise ValueError('Recovery changes completed evidence or missing identities')
        if not manifest.get('prior_archive_verification'):
            raise ValueError('Recovery did not verify previously preserved evidence')
        return
    for field in ('groups','provider_states','pending_evaluations','original_ledger_sha256','source_archive_sha256'):
        if manifest[field]!=parent[field]:
            raise ValueError('Continuation revision changed scientific frontier: '+field)


def reserve_attempt(path, record):
    """An ambiguous or completed submission is never silently repeated."""
    with Path(path).open('x') as handle:
        json.dump(record, handle, indent=2)


def main():
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true')
    p.add_argument('--manifest',type=Path,default=E/'continuation_02_manifest_v2.json')
    p.add_argument('--authorization-file',type=Path,default=E/'continuation_authorization_02.json')
    p.add_argument('--authorization-mode',choices=['uncapped_scoped'])
    p.add_argument('--approve-interrupted',action='store_true')
    p.add_argument('--ledger',type=Path,default=E/'gpu_continuation_02.json')
    p.add_argument('--preflight',type=Path,default=E/'continuation_preflight.json')
    a=p.parse_args();manifest_path=a.manifest.resolve()
    ledger=a.ledger.resolve()
    if ledger.parent!=E.resolve() or not ledger.name.startswith('gpu_continuation_') or ledger.suffix!='.json':
        raise ValueError('Invalid dedicated continuation ledger')
    if a.launch and ledger.exists():
        raise ValueError('Continuation already has a launch record; reconcile instead of repeating')
    manifest_raw=manifest_path.read_bytes();manifest=json.loads(manifest_raw)
    manifest_sha256=hashlib.sha256(manifest_raw).hexdigest()
    original_raw=(E/'gpu_launch_01.json').read_bytes();original=json.loads(original_raw)
    if hashlib.sha256(original_raw).hexdigest()!=manifest['original_ledger_sha256']:
        raise ValueError('Original launch evidence changed')
    if manifest['status']!='frozen_pending_approval':raise ValueError('No frozen terminal-state admission')
    validate_revision(manifest)
    validate_frozen_scope(manifest)
    validate_execution_spec(manifest.get('execution_spec'))
    expected_limits={key:EXECUTION_SECONDS for key in original['submissions']}
    if manifest['group_runtime_seconds']!=expected_limits or set(manifest['groups'])!=set(expected_limits):
        raise ValueError('Worker scope or lifetime changed from the tested specification')
    interrupted=any(g['interrupted'] for g in manifest['groups'].values())
    if a.launch and interrupted and not a.approve_interrupted:
        raise ValueError('Explicit interrupted-operation authorization flag required')
    rates=json.loads(subprocess.check_output(['/Users/tausifiqbal/Library/Python/3.13/bin/modal','billing','rates','--json'],text=True))
    attempts=[]
    for path in E.glob('*.json'):
        try:v=json.loads(path.read_text())
        except (ValueError,OSError):continue
        if isinstance(v,dict) and v.get('bundle_sha256') and v.get('cache_sha256') and 'reserved_usd' in v:attempts.append(v)
    if len(attempts)>39:raise ValueError('Unexpected grading attempt count')
    pricing=quote(rates,original,sum((Decimal(x['reserved_usd']) for x in attempts),Decimal(0)),39-len(attempts),groups=len(manifest['groups']))
    prior_continuations=Decimal(0)
    for path in sorted(E.glob('gpu_continuation_*.json')):
        if path.resolve()==ledger:continue
        prior_record=json.loads(path.read_text())
        prior_continuations+=Decimal(prior_record['reserved_usd'])
    pricing['prior_continuation_reservations_usd']=str(prior_continuations)
    for field in ('prior_permanent_reservations_usd','total_envelope_usd'):
        pricing[field]=str(Decimal(pricing[field])+prior_continuations)
    pricing['within_original_cap']=Decimal(pricing['total_envelope_usd'])<=Decimal(original['approved_cap_usd'])
    restored=restore_source(original,manifest['source_archive_sha256'])
    source=dict(original['source'])
    for path in OVERLAY_PATHS:
        source[path]=hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
    print(json.dumps({'pricing':pricing,'pending_evaluations':manifest['pending_evaluations'],
                      'authorization_mode':a.authorization_mode,'launch':a.launch},indent=2),flush=True)
    if not a.launch:return
    if a.authorization_mode!='uncapped_scoped':raise ValueError('Explicit scoped authorization mode required')
    authorization_raw=a.authorization_file.read_bytes()
    user_authorization=validate_authorization(json.loads(authorization_raw),manifest_sha256,manifest)
    preflight_raw=a.preflight.read_bytes();preflight=json.loads(preflight_raw)
    if preflight.get('status')!='passed':raise ValueError('Continuation preflight did not pass')
    validate_execution_spec(preflight.get('execution_spec'))
    required=set(OVERLAY_PATHS)|{'replication/launch_continuation.py','replication/prepare_continuation.py'}
    if not required.issubset(preflight['source']):raise ValueError('Preflight does not cover all execution source')
    for name,digest in preflight['source'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Continuation source changed since tests: '+name)
    import modal
    if manifest.get('recovery_parent_ledger_sha256'):
        from replication.prepare_continuation import verify_recovery_terminal_states
        verify_recovery_terminal_states(manifest)
    for key,attempt in original['submissions'].items():
        try:modal.FunctionCall.from_id(attempt['call_id']).get(timeout=0)
        except TimeoutError:raise ValueError('Original worker still active: '+key)
        except Exception as error:
            if type(error).__name__ not in ('FunctionTimeoutError','CalledProcessError') and not recorded_supervisor_timeout(error):raise
    record={'status':'reserved_before_submit','reserved_at':time.time(),
            'authorization_mode':'uncapped_scoped','authorization':user_authorization,
            'authorization_sha256':hashlib.sha256(authorization_raw).hexdigest(),
            'pricing':pricing,'execution_spec':dict(EXECUTION_SPEC),
            'reserved_usd':pricing['new_gpu_reservation_usd'],'manifest_sha256':manifest_sha256,
            'attempt_label':manifest.get('attempt_label','continuation_02'),
            'manifest_path':str(manifest_path),'source':source,'approve_interrupted':a.approve_interrupted,'submissions':{},
            'preflight_sha256':hashlib.sha256(preflight_raw).hexdigest(),
            'prior_permanent_reservations_unchanged':True,
            'accounting_policy':'All prior submitted reservations remain counted; reported charges are separate from reservations.'}
    reserve_attempt(ledger,record)
    try:
        from replication.modal_continuation import build_deployment
        app,functions=build_deployment(restored,manifest_path,source)
        with app.run(detach=True):
            record['app_id']=app.app_id;atomic_json(ledger,record)
            for key,group in manifest['groups'].items():
                seconds=manifest['group_runtime_seconds'][key]
                authorization=dict(status='reserved_before_submit',group=key,max_seconds=seconds,source=source,
                                   execution_spec=dict(EXECUTION_SPEC),manifest_sha256=manifest_sha256,
                                   approve_interrupted=a.approve_interrupted)
                record['submissions'][key]={'status':'submitting','submitting_at':time.time()};atomic_json(ledger,record)
                call=functions[seconds].spawn(key,authorization)
                record['submissions'][key]={'status':'submitted','call_id':call.object_id,'submitted_at':time.time()}
                atomic_json(ledger,record);print(json.dumps({'group':key,'call_id':call.object_id}),flush=True)
        record['status']='submitted';atomic_json(ledger,record)
    except BaseException as error:
        record.update(status='failed_or_ambiguous_do_not_repeat',error=repr(error));atomic_json(ledger,record);raise


if __name__=='__main__':main()
