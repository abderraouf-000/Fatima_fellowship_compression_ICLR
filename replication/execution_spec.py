"""Single operational specification; scientific task settings remain frozen."""
from decimal import Decimal
import re

EXECUTION_SECONDS = 14400
STARTUP_SECONDS = 600
SCALEDOWN_SECONDS = 2
CLEANUP_SECONDS = 120
OUTER_CLEANUP_SECONDS = 60
GRADER_TIMEOUT_SECONDS = 3600
GRADER_RESERVATION_USD = '0.26'
OVERLAY_PATHS = (
    'replication/execution_spec.py',
    'replication/continuation_admission.py',
    'replication/continuation_runtime.py',
    'replication/modal_continuation.py',
    'replication/worker.py',
    'replication/batch_checkpoint.py',
    'replication/volume_commit.py',
)
EXECUTION_SPEC = {
    'version': 2, 'gpu': 'A100-80GB', 'cpu': [4, 4],
    'memory_mib': [131072, 131072], 'execution_seconds': EXECUTION_SECONDS,
    'startup_seconds': STARTUP_SECONDS, 'scaledown_seconds': SCALEDOWN_SECONDS,
    'cleanup_seconds': CLEANUP_SECONDS, 'outer_cleanup_seconds': OUTER_CLEANUP_SECONDS, 'retries': 0,
    'max_containers': 6, 'min_containers': 0,
    'deadline_origin': 'worker_entry',
    'grader_seconds': GRADER_TIMEOUT_SECONDS,
    'grader_reservation_usd': GRADER_RESERVATION_USD,
}


def validate_execution_spec(spec):
    if spec != EXECUTION_SPEC:
        raise ValueError('Execution specification differs from tested limits')


def validate_attempt_label(value):
    if not isinstance(value,str) or not re.fullmatch(r'continuation_[0-9]{2}',value):
        raise ValueError('Invalid continuation attempt label')


def remaining_execution_seconds(started_monotonic, now_monotonic):
    elapsed = now_monotonic - started_monotonic
    if elapsed < 0:
        raise ValueError('Execution clock moved backwards')
    return EXECUTION_SECONDS - CLEANUP_SECONDS - elapsed


def remaining_outer_seconds(started_monotonic, now_monotonic):
    return remaining_execution_seconds(started_monotonic, now_monotonic) + CLEANUP_SECONDS - OUTER_CLEANUP_SECONDS


def compute_gpu_reservation(rates, groups):
    if not isinstance(groups, int) or not 1 <= groups <= EXECUTION_SPEC['max_containers']:
        raise ValueError('Invalid worker count')
    hourly = (Decimal(rates['gpu_hour_cost_a100_80gb'])
              + 4*Decimal(rates['cpu_hour_cost'])
              + 128*Decimal(rates['mem_gib_hour_cost']))
    return hourly*Decimal(groups*(EXECUTION_SECONDS+STARTUP_SECONDS+SCALEDOWN_SECONDS))/3600


def pending_identities(manifest):
    return sorted(identity for group in manifest['groups'].values() for identity in group['missing'])


def validate_frozen_scope(manifest):
    """The authorization covers only this exact stopped six-group study."""
    from replication.protocol import inventory
    expected = {'codealpaca_1005': 3, 'codealpaca_1006': 3, 'tulu_math_1005': 3,
                'tulu_math_1006': 5, 'mixture_1005': 5, 'mixture_1006': 5}
    if set(manifest['groups']) != set(expected) or manifest['pending_evaluations'] != 24:
        raise ValueError('Continuation scope changed')
    all_rows = inventory()
    for key, count in expected.items():
        calibration, seed = key.rsplit('_', 1)
        rows = {r['identity']: r for r in all_rows if r['calibration']==calibration and r['seed']==int(seed)}
        group = manifest['groups'][key]
        missing = group['missing']; completed = [r['identity'] for r in group['completed']]
        if (len(missing) != count or len(set(missing)) != len(missing)
                or len(set(completed)) != len(completed)
                or set(missing) & set(completed) or set(missing+completed) != set(rows)):
            raise ValueError('Continuation is not the exact group complement')
        for identity in missing:
            row = rows[identity]
            if row['kind'] != 'evaluation' or row['config']['pruning_strategy'] != 'least_frequency':
                raise ValueError('Continuation would repeat calibration or another method')
        allowed_counts=(0,1) if manifest.get('recovery_parent_ledger_sha256') else (1,)
        if (len(group['interrupted']) not in allowed_counts
                or any(item['identity'] not in missing for item in group['interrupted'])):
            raise ValueError('Interrupted attempt frontier changed')
    if len(pending_identities(manifest)) != 24:
        raise ValueError('Invalid pending identity count')
