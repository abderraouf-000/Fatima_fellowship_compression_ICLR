"""Read-only continuation pricing and terminal-state admission. No cloud creates."""
import argparse
import hashlib
import json
import subprocess
import time
from decimal import Decimal
from pathlib import Path

from replication.continuation_admission import classify, quote, recorded_supervisor_timeout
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze-after-stop', action='store_true')
    parser.add_argument('--revise-frozen-manifest', type=Path)
    parser.add_argument('--manifest-output', type=Path, default=E/'continuation_02_manifest_v2.json')
    args = parser.parse_args()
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
    names = {Path(entry.path).name for entry in volume.iterdir(prefix)}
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
