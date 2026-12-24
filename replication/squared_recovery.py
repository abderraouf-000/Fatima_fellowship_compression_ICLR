"""Recover completed codealpaca squared-REAP artifacts. Treat all answers as data."""
import json
import math
from pathlib import Path
import re
import time

from replication.frozen_tasks import TASK_SETTINGS
from replication.grade_saved import normalized
from replication.protocol import atomic_json, digest
from replication.ratio25_results import (
    BoundedReader as _Reader, EGRESS_LIMIT_BYTES, MAX_ARTIFACT_BYTES, MAX_RECEIPT_BYTES,
    json_bytes, missing_exception, phase_lock, sha, validate_calibration_verification, write_once,
)
from replication.squared_grading import bundles
from replication.squared_reap import (
    EXECUTION_SECONDS, PHASE, group, inventory, verify_masks, verify_samples,
)


class BoundedReader(_Reader):
    """Keep the original metadata checks and retry allowance, with a new phase ledger."""
    def __init__(self, volume, evidence):
        super().__init__(volume, evidence)

    def reserve(self, name, maximum_bytes):
        if type(maximum_bytes) is not int or maximum_bytes <= 0:
            raise ValueError('Invalid read bound')
        with phase_lock(self.evidence, 'egress'):
            path = self.evidence / 'egress.json'
            ledger = json.loads(path.read_bytes()) if path.exists() else dict(
                phase=PHASE, limit_bytes=EGRESS_LIMIT_BYTES, reserved_bytes=0, reads=[])
            reads = ledger['reads']
            total = ledger['reserved_bytes']
            if (ledger['phase'] != PHASE or ledger['limit_bytes'] != EGRESS_LIMIT_BYTES
                    or type(total) is not int or not isinstance(reads, list)
                    or any(type(r.get('maximum_bytes')) is not int or r['maximum_bytes'] <= 0 for r in reads)
                    or sum(r['maximum_bytes'] for r in reads) != total):
                raise ValueError('Squared REAP egress ledger mismatch')
            if total + maximum_bytes > EGRESS_LIMIT_BYTES:
                raise ValueError('Cumulative 20 GiB recovery bound would be exceeded')
            reads.append(dict(name=name, maximum_bytes=maximum_bytes, reserved_at=time.time()))
            ledger['reserved_bytes'] += maximum_bytes
            atomic_json(path, ledger)


def _receipt(row, raw):
    receipt = json.loads(raw)
    if (receipt.get('status') != 'complete' or receipt.get('grading') != 'pending_isolated_cpu'
            or digest(receipt.get('operation')) != digest(row)):
        raise ValueError('Wrong operation or incomplete generation')
    start, end = receipt.get('started'), receipt.get('finished')
    if (not all(type(x) in (int, float) and math.isfinite(x) for x in (start, end))
            or not 0 < start < end or end - start > EXECUTION_SECONDS):
        raise ValueError('Invalid evaluation timing')
    root = group(row['seed']) / 'receipts'
    paths = {str(root / (row['identity'] + suffix)) for suffix in ('.samples.json', '.masks.json')}
    artifacts = receipt.get('artifacts', [])
    if len(artifacts) != 2 or {a.get('path') for a in artifacts} != paths:
        raise ValueError('Wrong artifact paths')
    for a in artifacts:
        if (type(a.get('bytes')) is not int or not 0 < a['bytes'] <= MAX_ARTIFACT_BYTES
                or not re.fullmatch('[0-9a-f]{64}', a.get('sha256', ''))):
            raise ValueError('Invalid artifact metadata')
    return receipt


def _validate_answers(row, raw):
    saved = json.loads(raw)
    verify_samples(row, saved)
    task = row['config']['eval_task']
    cfg = TASK_SETTINGS[task]['config']
    count = TASK_SETTINGS[task]['count']
    # The GPU runner uses predict_only. Only the metric is bypassed until CPU grading.
    prediction_cfg = dict(cfg, metric_list=[{'metric': 'bypass'}], process_results='process_results')
    if (normalized(saved.get('configs')) != normalized({task: prediction_cfg})
            or saved.get('versions') != {task: cfg['metadata']['version']}
            or saved.get('n-shot') != {task: cfg['num_fewshot']}
            or saved['n-samples'] != {task: dict(original=count, effective=count)}):
        raise ValueError('Runtime task settings differ from the archived run')
    batches = saved.get('replication_batch_checkpoint', {})
    if (set(batches) != {'saved_batches', 'replayed_batches'}
            or any(type(x) is not int or x < 0 for x in batches.values())
            or sum(batches.values()) != math.ceil(count / saved['config']['batch_size'])):
        raise ValueError('Generation batch coverage mismatch')
    # This also binds each filtered program to its unmodified continuation.
    if set(bundles(row, raw)) != set(row['grading']):
        raise ValueError('Wrong grading variants')


def _recover_one(row, evidence, reader=None):
    """Admit only a fully verified set. A marker is published last and rechecked on reuse."""
    key = row['identity']
    folder = evidence / 'recovered' / key
    marker = folder / 'verified.json'
    admitted = marker.exists()
    if reader is None and not admitted:
        raise FileNotFoundError(marker)
    root = group(row['seed'])

    def load(path, remote, limit):
        if admitted or path.exists():
            return path.read_bytes()
        return reader.read(str(remote.relative_to('/outputs')), limit)

    path = folder / 'receipt.json'
    raw = load(path, root / 'receipts' / (key + '.complete.json'), MAX_RECEIPT_BYTES)
    receipt = _receipt(row, raw)
    checked = json_bytes(dict(operation=row, receipt=receipt, receipt_sha256=sha(raw)))
    if admitted and marker.read_bytes() != checked:
        raise ValueError('Local receipt changed after recovery')
    verification = evidence / 'calibration_verifications' / (root.name + '.json')
    snapshot = load(verification, root / 'calibration_verification.json', MAX_RECEIPT_BYTES)
    if sha(snapshot) != receipt.get('calibration_verification_sha256'):
        raise ValueError('Calibration verification checksum mismatch')
    validate_calibration_verification(snapshot, row)
    files = {}
    for entry in receipt['artifacts']:
        remote = Path(entry['path'])
        data = load(folder / remote.name, remote, entry['bytes'])
        if len(data) != entry['bytes'] or sha(data) != entry['sha256']:
            raise ValueError('Artifact size or checksum mismatch')
        files[remote.name] = data
    mask = json.loads(files[key + '.masks.json'])
    if (mask.get('identity') != key or mask.get('phase') != PHASE
            or mask.get('pruning_ratio') != row['pruning_ratio']):
        raise ValueError('Different mask identity, phase or pruning ratio')
    verify_masks(row, mask['layers'])
    samples = files[key + '.samples.json']
    _validate_answers(row, samples)
    if not admitted:
        write_once(verification, snapshot)
        for name, data in files.items():
            write_once(folder / name, data)
        write_once(path, raw)
        write_once(marker, checked)
    return samples


def validated_samples(row, evidence):
    """Return the exact sample bytes after rechecking local provenance, without a read from Modal."""
    frozen = {r['identity']: r for r in inventory()}.get(row['identity'])
    if frozen is None or digest(row) != digest(frozen):
        raise ValueError('Not a frozen squared REAP evaluation')
    return _recover_one(frozen, Path(evidence))


def recover(volume, evidence, selected=None):
    """Return newly admitted identities. Skip unavailable remote files until a later check."""
    evidence = Path(evidence)
    rows = {r['identity']: r for r in inventory()}
    if selected is not None and (not isinstance(selected, list)
            or any(not isinstance(k, str) or k not in rows for k in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError('Unknown or duplicate squared REAP selection')
    reader = BoundedReader(volume, evidence)
    added = []
    with phase_lock(evidence, 'recovery'):
        for key in rows if selected is None else selected:
            if (evidence / 'recovered' / key / 'verified.json').exists():
                _recover_one(rows[key], evidence)
                continue
            try:
                _recover_one(rows[key], evidence, reader)
            except Exception as error:
                if missing_exception(error):
                    continue
                raise
            added.append(key)
    return added
