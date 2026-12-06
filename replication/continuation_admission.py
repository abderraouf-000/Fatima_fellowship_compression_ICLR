"""Offline admission rules for a separately approved, missing-only continuation.

This module creates no resources and never changes an existing result.
"""
import hashlib
import json
import subprocess
from decimal import Decimal
from pathlib import Path


def recorded_supervisor_timeout(error):
    """Recognize the remote supervisor deadline, not a local polling timeout."""
    return (isinstance(error, subprocess.TimeoutExpired)
            and isinstance(error.cmd, list) and len(error.cmd) == 4
            and error.cmd[:3] == ['/.uv/.venv/bin/python', '-u', '-c']
            and error.cmd[3].startswith('from replication.supervisor import run_group; run_group(')
            and 21400 <= error.timeout <= 21600)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validate_identity(identity):
    if len(identity) != 64 or any(c not in '0123456789abcdef' for c in identity):
        raise ValueError('Invalid operation identity')


def classify(rows, files, provider_state):
    """Classify immutable receipt snapshots after the original call terminates."""
    if provider_state not in ('complete', 'failed'):
        raise ValueError('Original worker must be terminal before continuation admission')
    completed, missing, interrupted = [], [], []
    partial_bytes = 0
    for row in rows:
        identity = row['identity']
        validate_identity(identity)
        complete = files.get(identity + '.complete.json')
        if complete is not None:
            receipt = json.loads(complete)
            if receipt.get('identity') != identity or receipt.get('status') != 'complete':
                raise ValueError('Invalid completion receipt')
            completed.append({'identity': identity, 'receipt_sha256': sha(complete)})
            continue
        if row['kind'] == 'calibration':
            raise ValueError('Calibration must already be complete; rerun forbidden')
        if identity + '.samples.json' in files:
            raise ValueError('Saved answers require separate admission, not regeneration')
        missing.append(identity)
        partial = {name: sha(data) for name, data in files.items()
                   if name.startswith(identity + '.')}
        if partial:
            partial_bytes += sum(len(files[name]) for name in partial)
            if partial_bytes > 64*1024**2:
                raise ValueError('Partial archive exceeds per-group storage allowance')
            allowed = {identity + suffix for suffix in
                       ('.started.json', '.status.json', '.masks.json', '.log')}
            if set(partial) - allowed:
                raise ValueError('Unrecognized partial artifact')
            interrupted.append({'identity': identity, 'files': partial})
    return {'completed': completed, 'missing': missing, 'interrupted': interrupted,
            'requires_explicit_interrupted_approval': bool(interrupted)}


def quote(rates, old_ledger, past_grading, remaining_graders, groups=6):
    """Keep submitted reservations and price the exact execution specification."""
    from replication.execution_spec import (compute_gpu_reservation,
        GRADER_TIMEOUT_SECONDS, GRADER_RESERVATION_USD, EXECUTION_SPEC)
    d = Decimal
    if not isinstance(remaining_graders, int) or not 0 <= remaining_graders <= 39:
        raise ValueError('Invalid remaining grader count')
    grade_cost = (d(rates['cpu_hour_cost_sandbox'])+4*d(rates['mem_gib_hour_cost_sandbox']))*d(GRADER_TIMEOUT_SECONDS)/3600
    if grade_cost > d(GRADER_RESERVATION_USD):
        raise ValueError('Future grading allowance does not cover current rates')
    gpu = compute_gpu_reservation(rates, groups)
    storage = d(350)*d(rates['volume_storage_gib_month_cost'])*d(31)/d(30) + d(5)*d(rates['egress_gib_cost'])
    prior = d(old_ledger['preparation_reserved_usd']) + d(old_ledger['pricing']['compute_ceiling_usd']) + d(past_grading)
    future = d(remaining_graders)*d(GRADER_RESERVATION_USD)
    total = prior + future + storage + gpu
    return {'prior_permanent_reservations_usd': str(prior), 'future_grading_hold_usd': str(future),
            'storage_egress_hold_usd': str(storage), 'new_gpu_reservation_usd': str(gpu),
            'total_envelope_usd': str(total), 'original_cap_usd': old_ledger['approved_cap_usd'],
            'within_original_cap': total <= d(old_ledger['approved_cap_usd']),
            'execution_spec': dict(EXECUTION_SPEC),
            'original_ledger_modified': False, 'new_paid_launch': False}


def archive_interrupted(root, group_plan, attempt, approved):
    """Preserve reconciled partials before a deliberate retry; never automatic."""
    root = Path(root)
    partials = group_plan['interrupted']
    if partials and not approved:
        raise ValueError('Explicit approval required for interrupted operations')
    if not attempt.replace('_', '').isalnum():
        raise ValueError('Invalid attempt label')
    # Validate every file before the first move. A new completion/sample fails
    # closed; original live workers must already have terminated.
    for item in partials:
        identity = item['identity']
        validate_identity(identity)
        if set(item['files']) - {identity + suffix for suffix in
                                 ('.started.json', '.status.json', '.masks.json', '.log')}:
            raise ValueError('Invalid archive filename')
        if (root/(identity+'.samples.json')).exists() or (root/(identity+'.complete.json')).exists():
            raise ValueError('Answers appeared after admission; do not rerun')
        actual = {p.name: sha(p.read_bytes()) for p in root.glob(identity+'.*') if p.is_file()}
        if actual != item['files']:
            raise ValueError('Partial evidence changed after admission')
    for item in partials:
        destination = root/'preserved_attempts'/attempt/item['identity']
        destination.mkdir(parents=True, exist_ok=False)
        (destination/'archive_manifest.json').write_text(json.dumps(item, indent=2))
        for name in item['files']:
            (root/name).rename(destination/name)
        if any(sha((destination/name).read_bytes()) != digest for name,digest in item['files'].items()):
            raise ValueError('Archived evidence mismatch')
