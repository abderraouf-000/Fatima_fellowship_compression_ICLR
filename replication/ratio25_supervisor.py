"""Fifteen evaluations per reused calibration, with no automatic retry."""
import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

from replication.protocol import atomic_json
from replication.ratio25_protocol import (GROUP_STORAGE_BYTES, PHASE, PRUNING_RATIO,
    calibration_refs, group_key, group_root, inventory, receipt_root)
from replication.ratio25_worker import (_hash, prepare_calibration_verification,
    verification_path, verify_calibration_snapshot)


def verify_completed(row, root):
    root = Path(root)
    identity = row['identity']
    path = root/(identity+'.complete.json')
    if not path.exists():
        return False
    receipt = json.loads(path.read_bytes())
    for key, value in dict(identity=identity, status='complete', phase=PHASE,
                           pruning_ratio=PRUNING_RATIO,
                           calibration_identity=row['calibration_identity'],
                           calibration_receipt_sha256=row['calibration_receipt_sha256'],
                           calibration_artifacts_sha256=row['calibration_artifacts_sha256']).items():
        if receipt.get(key) != value:
            raise ValueError('Invalid saved 25% completion binding: '+key)
    expected = {str(root/(identity+'.samples.json')), str(root/(identity+'.masks.json'))}
    if (len(receipt.get('artifacts', [])) != 2
            or {a['path'] for a in receipt['artifacts']} != expected):
        raise ValueError('Unexpected completed evaluation artifacts')
    for artifact in receipt['artifacts']:
        path = Path(artifact['path'])
        if path.stat().st_size != artifact['bytes'] or _hash(path) != artifact['sha256']:
            raise ValueError('Saved completed evaluation changed')
    return True


def _storage_used(root):
    total = 0
    for path in Path(root).rglob('*'):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            # Atomic checkpoint publication can rename a temporary file while
            # this defensive scan runs. The pre-write quota remains primary.
            continue
    return total


def run_operation(command, log_path, deadline, storage_root):
    """Pump stdout through quota-aware Python IO; never give the child a log FD."""
    from replication.modal_continuation import terminate_process_tree
    errors = queue.Queue()
    with Path(log_path).open('xb') as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        def consume():
            try:
                read = getattr(process.stdout, 'read1', process.stdout.read)
                while True:
                    # read1 returns currently available progress instead of
                    # waiting for a full 64KiB or benchmark completion.
                    data = read(65536)
                    if not data:
                        break
                    log.write(data)
                    log.flush()
                log.flush()
            except BaseException as error:
                errors.put(error)
        reader = threading.Thread(target=consume, daemon=True)
        reader.start()
        try:
            while process.poll() is None:
                if not errors.empty():
                    raise errors.get()
                if time.time() >= deadline:
                    raise TimeoutError('Whole-worker deadline exhausted; partial output retained')
                if _storage_used(storage_root) > GROUP_STORAGE_BYTES:
                    raise RuntimeError('Group storage allowance reached; preserving partial outputs')
                try:
                    process.wait(timeout=min(2, max(0.01, deadline-time.time())))
                except subprocess.TimeoutExpired:
                    pass
            reader.join(timeout=15)
            if reader.is_alive():
                raise RuntimeError('Worker log reader failed to finish')
            if not errors.empty():
                raise errors.get()
            if process.returncode:
                raise RuntimeError(f'Operation failed with exit {process.returncode}; no retry')
        except BaseException:
            terminate_process_tree(process)
            reader.join(timeout=15)
            raise
        finally:
            if process.stdout is not None:
                process.stdout.close()


def run_group(calibration, seed, deadline, root=None):
    if os.environ.get('QWEN_REPLICATION_GPU_WORKER') != 'authorized-cloud-worker':
        raise RuntimeError('Only execute inside the configured cloud worker')
    rows = [r for r in inventory() if r['calibration'] == calibration and r['seed'] == seed]
    if len(rows) != 15 or any(r['kind'] != 'evaluation' for r in rows):
        raise ValueError('Expected exactly fifteen new evaluations')
    expected = receipt_root(calibration, seed)
    root = expected if root is None else Path(root)
    if root != expected:
        raise ValueError('Unexpected 25% receipt directory')
    from replication.ratio25_quota import install
    install(group_root(calibration, seed), GROUP_STORAGE_BYTES)
    root.mkdir(parents=True, exist_ok=True)
    ref = calibration_refs()[group_key(calibration, seed)]
    verification = verification_path(calibration, seed)
    print('QWEN_CALIBRATION_REUSE='+json.dumps(dict(group=group_key(calibration, seed),
          status='verifying_saved_artifacts', calibration_identity=ref['identity'])), flush=True)
    prepare_calibration_verification(ref, verification, deadline)
    from replication.volume_commit import commit_volume
    commit_volume()
    print('QWEN_CALIBRATION_REUSE='+json.dumps(dict(group=group_key(calibration, seed),
          status='verified', calibration_identity=ref['identity'], calibration_rerun=False)), flush=True)
    for row in rows:
        identity = row['identity']
        if verify_completed(row, root):
            continue
        if (root/(identity+'.started.json')).exists() or (root/(identity+'.log')).exists():
            raise RuntimeError('Interrupted attempt requires reconciliation; no automatic retry')
        if deadline-time.time() < 120:
            raise TimeoutError('Whole-worker deadline exhausted')
        verify_calibration_snapshot(ref, verification)
        command = [sys.executable, '-u', '-m', 'replication.ratio25_worker',
                   '--identity', identity, '--receipts', str(root), '--deadline', str(deadline)]
        run_operation(command, root/(identity+'.log'), deadline, group_root(calibration, seed))
        if not verify_completed(row, root):
            raise RuntimeError('Worker exited without a verified completion receipt')
        commit_volume()
    atomic_json(root/(group_key(calibration, seed)+'.complete.json'),
                dict(status='generation_complete', phase=PHASE, pruning_ratio=PRUNING_RATIO,
                     identities=[r['identity'] for r in rows], grading='coding_pending'))
    commit_volume()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--calibration', required=True)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--deadline', required=True, type=float)
    parser.add_argument('--receipts')
    args = parser.parse_args()
    run_group(args.calibration, args.seed, args.deadline, args.receipts)
