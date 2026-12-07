"""Evaluate new 25% masks with unmodified upstream scientific code.

Calibration inputs are read from the original six completed groups. Outputs,
receipts and generation checkpoints belong exclusively to the new phase.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from replication.protocol import MODEL_REVISION, atomic_json, claim, digest
from replication.ratio25_protocol import (DROP_COUNT, EXPERT_COUNT, GROUP_STORAGE_BYTES,
    LAYER_COUNT, PHASE, PRUNING_RATIO, calibration_refs, checkpoint_root, group_key,
    group_root, inventory, receipt_root)
from replication.worker import generation_checkpoint, install_evaluation_capture


def verification_path(calibration, seed):
    return group_root(calibration, seed) / 'calibration_verification.json'


def _state(path):
    stat = Path(path).stat()
    return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                ctime_ns=stat.st_ctime_ns, device=stat.st_dev, inode=stat.st_ino)


def _hash(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b''):
            value.update(chunk)
    return value.hexdigest()


def _original_receipt(ref):
    raw = Path(ref['receipt_path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref['receipt_sha256']:
        raise ValueError('Original calibration receipt changed')
    receipt = json.loads(raw)
    if (receipt.get('identity') != ref['identity'] or receipt.get('status') != 'complete'
            or receipt.get('artifacts') != ref['artifacts']
            or digest(receipt['artifacts']) != ref['artifacts_sha256']):
        raise ValueError('Original calibration receipt/artifact binding mismatch')
    return receipt


def verify_calibration_snapshot(ref, path):
    """Reuse a full hash verification only while every original file stays unchanged."""
    _original_receipt(ref)
    raw = Path(path).read_bytes()
    saved = json.loads(raw)
    if (saved.get('status') != 'complete_verified'
            or saved.get('calibration_identity') != ref['identity']
            or saved.get('calibration_receipt_sha256') != ref['receipt_sha256']
            or saved.get('calibration_artifacts_sha256') != ref['artifacts_sha256']):
        raise ValueError('Calibration verification binding mismatch')
    expected = [(a['path'], a['bytes']) for a in ref['artifacts']]
    actual = [(a['path'], a['bytes']) for a in saved['file_states']]
    if actual != expected or any(_state(s['path']) != s for s in saved['file_states']):
        raise ValueError('Original calibration artifact state changed')
    return hashlib.sha256(raw).hexdigest()


def prepare_calibration_verification(ref, path, deadline=None):
    """Hash each saved artifact once per group; no tensors are loaded or copied."""
    path = Path(path)
    if path.exists():
        return verify_calibration_snapshot(ref, path)
    _original_receipt(ref)
    states = []
    for artifact in ref['artifacts']:
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError('Deadline reached while verifying saved calibration')
        before = _state(artifact['path'])
        if before['bytes'] != artifact['bytes'] or _hash(artifact['path']) != artifact['sha256']:
            raise ValueError('Original calibration artifact checksum mismatch')
        if _state(artifact['path']) != before:
            raise ValueError('Calibration changed while its checksum was checked')
        states.append(before)
    atomic_json(path, dict(status='complete_verified', calibration_identity=ref['identity'],
                          calibration_receipt_sha256=ref['receipt_sha256'],
                          calibration_artifacts_sha256=ref['artifacts_sha256'],
                          verified_at=time.time(), file_states=states))
    return verify_calibration_snapshot(ref, path)


def calibration_input_directories(ref):
    result = {}
    for name, prefix in (('gate_logits', 'layer_'), ('reap_statistics', 'expert_reap_statistics_')):
        paths = [Path(a['path']) for a in ref['artifacts']
                 if Path(a['path']).name.startswith(prefix)
                 and (name != 'gate_logits' or a['path'].endswith('_gate_logits.pt'))]
        parents = {p.parent for p in paths}
        if len(paths) != LAYER_COUNT or len(parents) != 1:
            raise ValueError('Ambiguous calibration input directories')
        result[name] = parents.pop()
    return result


def directory_mapper(original, ref, config):
    inputs = calibration_input_directories(ref)
    def mapped(*args, **kwargs):
        if args or kwargs.get('output_root') != config['output_dir']:
            raise ValueError('Unexpected upstream output root')
        directories = original(**kwargs)
        output = Path(config['output_dir']).resolve()
        if any(not Path(value).resolve().is_relative_to(output) for value in directories.values()):
            raise ValueError('Upstream output directory escaped the new phase')
        # No symlinks or old output writes: only these two read inputs are remapped.
        directories.update(inputs)
        return directories
    return mapped


def validate_masks(masks):
    if set(masks) != {str(i) for i in range(LAYER_COUNT)}:
        raise ValueError('Expected all 48 layer masks')
    for values in masks.values():
        if (len(values) != DROP_COUNT or len(set(values)) != DROP_COUNT
                or any(type(v) is not int or not 0 <= v < EXPERT_COUNT for v in values)):
            raise ValueError('Expected 32 unique dropped experts from 128 per layer')


def apply_pristine_mask(adapter, experts, layer, original_replace):
    router = adapter.model.model.layers[layer].mlp.gate
    if getattr(router, 'experts_to_drop', None) or getattr(router, '_drop_mask', None) is not None:
        raise ValueError('Router is already masked; pristine model required')
    if len(set(experts)) != DROP_COUNT:
        raise ValueError('Expected 32 expert selections from upstream')
    result = original_replace(adapter, experts, layer)
    actual = result._drop_mask.nonzero().flatten().tolist()
    if set(actual) != set(experts) or len(actual) != DROP_COUNT:
        raise ValueError('Applied 25% mask differs from upstream selection')
    return result, sorted(actual)


def run(identity, root, deadline):
    if os.environ.get('QWEN_REPLICATION_GPU_WORKER') != 'authorized-cloud-worker':
        raise RuntimeError('Only execute inside the configured cloud worker')
    if deadline <= time.time():
        raise RuntimeError('Attempt deadline already expired')
    matches = [r for r in inventory() if r['identity'] == identity]
    if len(matches) != 1:
        raise ValueError('Unknown 25% evaluation identity')
    record = matches[0]
    calibration, seed = record['calibration'], record['seed']
    root = Path(root)
    if root != receipt_root(calibration, seed):
        raise ValueError('Unexpected 25% receipt directory')
    from replication.ratio25_quota import install
    install(group_root(calibration, seed), GROUP_STORAGE_BYTES)
    ref = calibration_refs()[group_key(calibration, seed)]
    verification_sha = verify_calibration_snapshot(ref, verification_path(calibration, seed))
    claim(root, record)
    started = time.time()
    atomic_json(root/(identity+'.status.json'), dict(status='loading', phase=PHASE,
                identity=identity, pruning_ratio=PRUNING_RATIO, started=started))
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        for cls in (AutoTokenizer, AutoModelForCausalLM):
            original = cls.from_pretrained
            def pinned(*args, _original=original, **kwargs):
                if args and args[0] == 'Qwen/Qwen3-30B-A3B':
                    snapshot = Path('/model-cache/hub/models--Qwen--Qwen3-30B-A3B/snapshots')/MODEL_REVISION
                    if not snapshot.is_dir():
                        raise FileNotFoundError(snapshot)
                    args = (str(snapshot),)+args[1:]
                kwargs['local_files_only'] = True
                return _original(*args, **kwargs)
            cls.from_pretrained = pinned
        masks = {}
        from replication.volume_commit import commit_volume
        def checkpoints(names, originals, model):
            return generation_checkpoint(checkpoint_root(calibration, seed), identity, masks,
                                         names, originals, model, commit_volume,
                                         expected_drop_count=DROP_COUNT)
        install_evaluation_capture(root, identity, before_eval=lambda: validate_masks(masks),
                                   checkpoint_factory=checkpoints)
        from src.adapters.QwenMoEAdapter import QwenMoEAdapter
        original_replace = QwenMoEAdapter.replace_router
        def recorded_replace(adapter, experts, layer):
            result, actual = apply_pristine_mask(adapter, experts, layer, original_replace)
            masks[str(layer)] = actual
            atomic_json(root/(identity+'.masks.json'), dict(identity=identity,
                        pruning_ratio=PRUNING_RATIO, layers=masks))
            return result
        QwenMoEAdapter.replace_router = recorded_replace
        from src.adapters.CompressionConfig import CompressionConfig
        import src.RL_experiment_runner as runner
        def no_calibration(*args, **kwargs):
            raise RuntimeError('Calibration rerun forbidden in the 25% phase')
        runner.load_calibs = no_calibration
        runner.create_experiment_directories = directory_mapper(
            runner.create_experiment_directories, ref, record['config'])
        runner.main(config=CompressionConfig(**record['config']))
        validate_masks(masks)
        verify_calibration_snapshot(ref, verification_path(calibration, seed))
        files = [root/(identity+'.samples.json'), root/(identity+'.masks.json')]
        if any(not p.exists() for p in files):
            raise ValueError('Missing evaluation artifacts')
        artifacts = [dict(path=str(p), sha256=_hash(p), bytes=p.stat().st_size) for p in files]
        receipt = dict(identity=identity, phase=PHASE, pruning_ratio=PRUNING_RATIO,
                       status='complete', started=started, finished=time.time(), artifacts=artifacts,
                       calibration_identity=ref['identity'],
                       calibration_receipt_sha256=ref['receipt_sha256'],
                       calibration_artifacts_sha256=ref['artifacts_sha256'],
                       calibration_verification_sha256=verification_sha,
                       grading='pending_isolated_cpu' if record['config']['eval_task'] in ('humaneval','mbpp') else 'upstream')
        atomic_json(root/(identity+'.complete.json'), receipt)
        atomic_json(root/(identity+'.status.json'), receipt)
        commit_volume()
    except BaseException as error:
        atomic_json(root/(identity+'.status.json'), dict(identity=identity, phase=PHASE,
                    status='failed', error=repr(error), finished=time.time()))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--identity', required=True)
    parser.add_argument('--receipts', required=True)
    parser.add_argument('--deadline', type=float, required=True)
    args = parser.parse_args()
    run(args.identity, args.receipts, args.deadline)
