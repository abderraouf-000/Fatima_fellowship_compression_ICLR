"""Read-only continuation pricing and terminal-state admission. No cloud creates."""
import argparse
import hashlib
import json
import subprocess
import time
from decimal import Decimal
from pathlib import Path

from replication.continuation_admission import (classify, quote, recorded_supervisor_timeout,
    reconcile_recovery_group, verified_terminal_error)
from replication.protocol import atomic_json, inventory
from replication.execution_spec import EXECUTION_SPEC, EXECUTION_SECONDS

ROOT = Path(__file__).resolve().parents[1]
E = ROOT/'replication_evidence'


def revise_manifest(parent_raw, proposal, parent_path):
    """Revise operational limits only; the original terminal snapshot is immutable."""
    parent=json.loads(parent_raw)
    if parent.get('status')!='frozen_pending_approval':
        raise ValueError('Parent is not a frozen terminal-state manifest')
    for field in ('original_ledger_sha256','source_archive_sha256'):
        if proposal[field]!=parent[field]:
            raise ValueError('Revision changes original evidence: '+field)
    from replication.execution_spec import validate_frozen_scope
    revised=dict(proposal, status='frozen_pending_approval',
                 provider_states=parent['provider_states'], groups=parent['groups'],
                 pending_evaluations=parent['pending_evaluations'],
                 parent_manifest_sha256=hashlib.sha256(parent_raw).hexdigest(),
                 parent_manifest_path=str(parent_path))
    validate_frozen_scope(revised)
    return revised


def verify_recovery_terminal_states(manifest):
    """At launch, recheck the exact failed calls and cancellation evidence."""
    import modal
    ledger_raw = Path(manifest['recovery_parent_ledger_path']).read_bytes()
    if hashlib.sha256(ledger_raw).hexdigest() != manifest['recovery_parent_ledger_sha256']:
        raise ValueError('Previous continuation ledger changed')
    cancellation_raw = Path(manifest['cancellation_record_path']).read_bytes()
    if hashlib.sha256(cancellation_raw).hexdigest() != manifest['cancellation_record_sha256']:
        raise ValueError('Cancellation evidence changed')
    ledger = json.loads(ledger_raw); cancellation = json.loads(cancellation_raw)
    if set(ledger['submissions']) != set(manifest['provider_states']):
        raise ValueError('Recovery provider scope mismatch')
    for key, submission in ledger['submissions'].items():
        call_id = submission.get('call_id')
        if not call_id or manifest['provider_states'][key]['call_id'] != call_id:
            raise ValueError('Recovery provider call identity mismatch')
        try:
            modal.FunctionCall.from_id(call_id).get(timeout=0)
        except BaseException as error:
            if not verified_terminal_error(error, call_id, cancellation):
                raise ValueError('Previous worker not verifiably terminal: '+key+' '+repr(error)) from error
    return True


def direct_volume_file_names(volume, prefix):
    """Never flatten preserved subdirectories into the live receipt namespace."""
    directory = Path(prefix.strip('/'))
    return {Path(entry.path).name for entry in volume.iterdir(prefix, recursive=False)
            if int(entry.type) == 1 and Path(entry.path.strip('/')).parent == directory}


def read_volume_files(volume, paths, max_workers=6):
    """Read independent frozen files concurrently; inspect every result before use."""
    from concurrent.futures import ThreadPoolExecutor
    paths = list(paths)
    if len(paths) != len(set(paths)):
        raise ValueError('Duplicate snapshot read path')
    if type(max_workers) is not int or not 1 <= max_workers <= 6:
        raise ValueError('Snapshot read concurrency must be between one and six')
    def read(path):
        return b''.join(volume.read_file(path))
    results = {}; failures = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [(path, pool.submit(read, path)) for path in paths]
        for path, future in futures:
            try:
                results[path] = future.result()
            except Exception as error:
                failures.append((path, error))
    if failures:
        raise RuntimeError('Snapshot read failed: '+', '.join(path for path,_ in failures)) from failures[0][1]
    return results


def prepare_recovery(args):
    """Read-only cloud admission of a failed continuation; never creates jobs."""
    import modal
    from replication.execution_spec import validate_frozen_scope
    attempt = args.attempt_label
    if not attempt.replace('_', '').isalnum() or attempt == 'continuation_02':
        raise ValueError('A recovery needs a fresh attempt label')
    destination = args.manifest_output.resolve()
    if destination.exists():
        raise ValueError('Recovery manifest already exists; never overwrite frozen evidence')
    ledger_path = args.recover_from_ledger.resolve()
    parent_path = args.parent_manifest.resolve()
    ledger_raw = ledger_path.read_bytes(); ledger = json.loads(ledger_raw)
    parent_raw = parent_path.read_bytes(); parent = json.loads(parent_raw)
    if ledger['manifest_sha256'] != hashlib.sha256(parent_raw).hexdigest():
        raise ValueError('Recovery parent differs from the failed launch manifest')
    if parent['status'] != 'frozen_pending_approval':
        raise ValueError('Parent manifest is not frozen')
    if set(ledger['submissions']) != set(parent['groups']):
        raise ValueError('Prior submission scope differs from frozen groups')
    original_raw = (E/'gpu_launch_01.json').read_bytes(); original = json.loads(original_raw)
    if hashlib.sha256(original_raw).hexdigest() != parent['original_ledger_sha256']:
        raise ValueError('Original launch ledger changed')
    cancellation_raw = args.cancellation_record.read_bytes()
    cancellation = json.loads(cancellation_raw)
    states = {}
    for key, submission in ledger['submissions'].items():
        call_id = submission.get('call_id')
        if not call_id:
            raise ValueError('Ambiguous previous submission cannot be repeated: '+key)
        try:
            modal.FunctionCall.from_id(call_id).get(timeout=0)
            states[key] = {'state':'complete', 'call_id':call_id}
        except BaseException as error:
            if not verified_terminal_error(error, call_id, cancellation):
                raise ValueError('Previous worker not verifiably terminal: '+key+' '+repr(error)) from error
            states[key] = {'state':'failed', 'call_id':call_id, 'error':repr(error)}
    volume = modal.Volume.from_name('qwen-two-seed-results-20261206', create_if_missing=False)
    prefix = 'qwen-two-seed-20261206/receipts/'
    names = direct_volume_file_names(volume, prefix)
    previous_attempt = parent.get('attempt_label', 'continuation_02')
    archive_prefix = 'preserved_attempts/'+previous_attempt
    snapshot = E/(attempt+'_receipt_snapshot')
    snapshot.mkdir(exist_ok=True)
    groups = {}; archive_verification = {}
    def retain(relative, data):
        path = snapshot/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError('Recovery snapshot changed; reconcile before continuing')
        else:
            with path.open('xb') as handle: handle.write(data)
    for key, parent_group in parent['groups'].items():
        calibration, seed = key.rsplit('_', 1)
        rows = [r for r in inventory() if r['calibration']==calibration and r['seed']==int(seed)]
        selected_names = []
        for row in rows:
            identity = row['identity']; complete = identity+'.complete.json'
            selected_names.extend([complete] if complete in names else sorted(n for n in names if n.startswith(identity+'.')))
        fetched = read_volume_files(volume, [prefix+name for name in selected_names])
        files = {}
        for name in selected_names:
            data = fetched[prefix+name]; retain(name, data); files[name] = data
        archive_reads = {}
        for item in parent_group['interrupted']:
            identity = item['identity']
            folder = prefix+archive_prefix+'/'+identity
            try:
                archive_names = sorted(direct_volume_file_names(volume, folder))
            except (modal.exception.NotFoundError, FileNotFoundError):
                archive_names = []
            for name in archive_names:
                archive_reads[identity+'/'+name] = folder+'/'+name
        fetched_archives = read_volume_files(volume, archive_reads.values())
        archived = {}
        for relative, remote_path in archive_reads.items():
            data = fetched_archives[remote_path]
            retain(archive_prefix+'/'+relative, data); archived[relative] = data
        group, checked_archives = reconcile_recovery_group(rows, files, parent_group, archived, states[key]['state'])
        groups[key] = group
        archive_verification[key] = {'prefix':archive_prefix, 'files':checked_archives}
    rates = json.loads(subprocess.check_output([
        '/Users/tausifiqbal/Library/Python/3.13/bin/modal', 'billing', 'rates', '--json'], text=True))
    grading = []
    for path in E.glob('*.json'):
        try: value = json.loads(path.read_text())
        except (ValueError, OSError): continue
        if isinstance(value, dict) and value.get('bundle_sha256') and value.get('cache_sha256') and 'reserved_usd' in value:
            grading.append(value)
    if len(grading)>39: raise ValueError('Unexpected extra grading attempts')
    pricing = quote(rates, original, sum((Decimal(x['reserved_usd']) for x in grading), Decimal(0)), 39-len(grading))
    # This reservation was already submitted: retain its full amount regardless
    # of short actual runtime. It is separate from the new attempt reservation.
    previous_reserved = Decimal(ledger['reserved_usd'])
    pricing['prior_continuation_reservations_usd'] = str(previous_reserved)
    pricing['prior_permanent_reservations_usd'] = str(Decimal(pricing['prior_permanent_reservations_usd'])+previous_reserved)
    pricing['total_envelope_usd'] = str(Decimal(pricing['total_envelope_usd'])+previous_reserved)
    pricing['within_original_cap'] = Decimal(pricing['total_envelope_usd']) <= Decimal(original['approved_cap_usd'])
    result = dict(pricing, status='frozen_pending_approval', attempt_label=attempt,
        prepared_at=time.time(), rates=rates,
        original_ledger_sha256=parent['original_ledger_sha256'], source_archive_sha256=parent['source_archive_sha256'],
        original_app_id=parent['original_app_id'], execution_spec=dict(EXECUTION_SPEC),
        group_runtime_seconds={key:EXECUTION_SECONDS for key in groups}, provider_states=states, groups=groups,
        pending_evaluations=sum(len(group['missing']) for group in groups.values()),
        parent_manifest_path=str(parent_path), parent_manifest_sha256=hashlib.sha256(parent_raw).hexdigest(),
        recovery_parent_ledger_path=str(ledger_path), recovery_parent_ledger_sha256=hashlib.sha256(ledger_raw).hexdigest(),
        cancellation_record_path=str(args.cancellation_record.resolve()), cancellation_record_sha256=hashlib.sha256(cancellation_raw).hexdigest(),
        prior_archive_verification=archive_verification,
        recovery_reason='Infrastructure-only failure before any new answers; preserve all prior artifacts and reservations.',
        calibration_rerun=False, image_build=False, retries=0, max_containers=6,
        cpu=[4,4], memory_mib=[131072,131072], gpu='A100-80GB', startup_seconds=EXECUTION_SPEC['startup_seconds'],
        prior_permanent_reservations_unchanged=True, new_paid_launch=False)
    validate_frozen_scope(result)
    with destination.open('x') as handle: json.dump(result, handle, indent=2)
    print(json.dumps({'manifest':str(destination),'pending_evaluations':result['pending_evaluations'],
                      'prior_archive_file_count':sum(len(x['files']) for x in archive_verification.values()),
                      'new_gpu_reservation_usd':result['new_gpu_reservation_usd'], 'new_paid_launch':False}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze-after-stop', action='store_true')
    parser.add_argument('--recover-from-ledger', type=Path)
    parser.add_argument('--parent-manifest', type=Path)
    parser.add_argument('--attempt-label', default='continuation_03')
    parser.add_argument('--cancellation-record', type=Path, default=E/'continuation_02_failure_stop.json')
    parser.add_argument('--revise-frozen-manifest', type=Path)
    parser.add_argument('--manifest-output', type=Path, default=E/'continuation_02_manifest_v2.json')
    args = parser.parse_args()
    if args.recover_from_ledger:
        if args.freeze_after_stop or args.revise_frozen_manifest or not args.parent_manifest:
            raise ValueError('Recovery requires only a prior ledger and parent manifest')
        prepare_recovery(args)
        return
    original_bytes = (E/'gpu_launch_01.json').read_bytes()
    original = json.loads(original_bytes)
    rates = json.loads(subprocess.check_output([
        '/Users/tausifiqbal/Library/Python/3.13/bin/modal', 'billing', 'rates', '--json'], text=True))
    attempts = []
    for path in E.glob('*.json'):
        try:
            value = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        if isinstance(value, dict) and value.get('bundle_sha256') and value.get('cache_sha256') and 'reserved_usd' in value:
            attempts.append(value)
    if len(attempts) > 39:
        raise ValueError('Unexpected extra grading attempts need reconciliation')
    prior = sum((Decimal(x['reserved_usd']) for x in attempts), Decimal(0))
    proposal = quote(rates, original, prior, 39-len(attempts))
    proposal.update(prepared_at=time.time(), rates=rates, original_ledger_sha256=hashlib.sha256(original_bytes).hexdigest(),
                    original_app_id=original['app_id'], source_archive_sha256='a5676c28aa193f976aeb39a4cbda7577a9f014c4df073729b24ac9d4c2332c81',
                    execution_spec=dict(EXECUTION_SPEC), startup_seconds=EXECUTION_SPEC['startup_seconds'], cpu=[4,4], memory_mib=[131072,131072], gpu='A100-80GB',
                    retries=0, calibration_rerun=False, image_build=False, max_containers=6,
                    group_runtime_seconds={key: EXECUTION_SECONDS for key in original['submissions']},
                    status='proposal_only_not_launchable',
                    runtime_uncertainty='Measured first-method times inform bounds; completion is not guaranteed.',
                    approval_needed='Scoped user authorization and hash-bound preflight required; no new paid action taken.')
    atomic_json(E/'continuation_02_proposal_v2.json', proposal)
    print(json.dumps(proposal, indent=2), flush=True)
    if args.revise_frozen_manifest:
        if args.freeze_after_stop:
            raise ValueError('Choose revision or a new terminal snapshot, not both')
        parent_path=args.revise_frozen_manifest.resolve()
        revised=revise_manifest(parent_path.read_bytes(), proposal, parent_path)
        with args.manifest_output.open('x') as handle:
            json.dump(revised, handle, indent=2)
        print('Frozen continuation revision: '+str(args.manifest_output), flush=True)
        return
    if not args.freeze_after_stop:
        return
    import modal
    states = {}
    for key, attempt in original['submissions'].items():
        try:
            modal.FunctionCall.from_id(attempt['call_id']).get(timeout=0)
            states[key] = {'state':'complete', 'call_id':attempt['call_id']}
        except TimeoutError:
            raise ValueError('Original worker still active: '+key)
        except Exception as error:
            # A transport/auth error is not proof of termination. Only accept
            # a provider-recorded execution failure, not arbitrary exceptions.
            allowed = ('FunctionTimeoutError','CalledProcessError')
            if type(error).__name__ not in allowed and not recorded_supervisor_timeout(error):
                raise ValueError('Unverified terminal state: '+repr(error)) from error
            states[key] = {'state':'failed', 'call_id':attempt['call_id'], 'error':repr(error)}
    volume = modal.Volume.from_name('qwen-two-seed-results-20261206', create_if_missing=False)
    prefix = 'qwen-two-seed-20261206/receipts/'
    names = direct_volume_file_names(volume, prefix)
    groups = {}
    snapshot = E/'continuation_02_receipt_snapshot'
    snapshot.mkdir(exist_ok=True)
    for key in original['submissions']:
        calibration, seed = key.rsplit('_',1)
        rows = [r for r in inventory() if r['calibration']==calibration and r['seed']==int(seed)]
        files = {}
        for row in rows:
            identity = row['identity']
            complete = identity+'.complete.json'
            selected = [complete] if complete in names else sorted(n for n in names if n.startswith(identity+'.'))
            for name in selected:
                data = b''.join(volume.read_file(prefix+name))
                target = snapshot/name
                if target.exists() and target.read_bytes()!=data:
                    raise ValueError('Terminal snapshot changed; reconcile before preparing another attempt')
                if not target.exists():
                    with target.open('xb') as handle:
                        handle.write(data)
                files[name] = data
        groups[key] = classify(rows, files, states[key]['state'])
    proposal.update(status='frozen_pending_approval', provider_states=states, groups=groups,
                    pending_evaluations=sum(len(x['missing']) for x in groups.values()))
    with args.manifest_output.open('x') as handle:
        json.dump(proposal, handle, indent=2)


if __name__ == '__main__':
    main()
