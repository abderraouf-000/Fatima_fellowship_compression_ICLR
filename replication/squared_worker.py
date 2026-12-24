"""One fresh process per codealpaca squared-REAP evaluation. No deployment or submission."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

from replication.protocol import MODEL_REVISION, atomic_json, claim
from replication.ratio25_protocol import GROUP_STORAGE_BYTES, calibration_refs, group_key
from replication.ratio25_supervisor import run_operation
from replication.ratio25_worker import (directory_mapper, prepare_calibration_verification,
    verify_calibration_snapshot, _hash)
from replication.squared_reap import (EXECUTION_SECONDS, PHASE, SOURCE_TREE, ROOT, digest,
    inventory, group, verify_masks, verify_samples)
from replication.worker import generation_checkpoint, install_evaluation_capture


def check_worker(seed, deadline):
    if os.environ.get('QWEN_SQUARED_WORKER') != PHASE or os.environ.get('QWEN_REPLICATION_GPU_WORKER') != 'authorized-cloud-worker':
        raise RuntimeError('Only the dedicated authorized cloud worker may execute')
    if not math.isfinite(deadline) or not 0 < deadline-time.time() <= EXECUTION_SECONDS:
        raise ValueError('Invalid worker deadline')
    rows = [r for r in inventory() if r['seed']==seed]
    if len(rows)!=4 or any(r['kind']!='evaluation' for r in rows):
        raise ValueError('Unexpected group')
    if digest({str(p.relative_to(ROOT)):_hash(p) for p in (ROOT/'src').rglob('*.py')}) != SOURCE_TREE:
        raise ValueError('Scientific implementation changed')
    return rows


def check_applied(adapter, experts, layer, replace, count):
    router = adapter.model.model.layers[layer].mlp.gate
    if getattr(router,'experts_to_drop', None) or getattr(router,'_drop_mask', None) is not None:
        raise ValueError('Router already masked')
    if len(experts)!=count or len(set(experts))!=count:
        raise ValueError('Incorrect drop count')
    result = replace(adapter, experts, layer)
    actual = result._drop_mask.nonzero().flatten().tolist()
    if set(actual)!=set(experts) or len(actual)!=count:
        raise ValueError('Router does not implement the selected mask')
    return result, sorted(actual)


def evaluate(row, ref, verification, output):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from replication.volume_commit import commit_volume
    from src.adapters.CompressionConfig import CompressionConfig
    from src.adapters.QwenMoEAdapter import QwenMoEAdapter
    cfg, identity = row['config'], row['identity']
    root = output/'receipts'
    for cls in (AutoTokenizer, AutoModelForCausalLM):
        original = cls.from_pretrained
        def pinned(name, *args, _original=original, **kwargs):
            if name != cfg['model']:
                raise ValueError('Unpinned model')
            snapshot = Path('/model-cache/hub/models--Qwen--Qwen3-30B-A3B/snapshots')/MODEL_REVISION
            if not snapshot.is_dir():
                raise FileNotFoundError(snapshot)
            kwargs['local_files_only'] = True
            return _original(str(snapshot), *args, **kwargs)
        cls.from_pretrained = pinned

    masks = {}
    def checkpoints(names, originals, model):
        if names != [cfg['eval_task']]:
            raise ValueError('Task substitution')
        return generation_checkpoint(output/'batch_checkpoints', identity, masks, names,
            originals, model, commit_volume, expected_drop_count=row['drop_count'])

    install_evaluation_capture(root, identity, before_eval=lambda: verify_masks(row,masks),
                               checkpoint_factory=checkpoints)
    original_replace = QwenMoEAdapter.replace_router
    def recorded_replace(adapter, experts, layer):
        if str(layer) in masks:
            raise ValueError('Repeated mask application')
        result, masks[str(layer)] = check_applied(adapter,experts,layer,original_replace,row['drop_count'])
        atomic_json(root/(identity+'.masks.json'),dict(identity=identity, phase=PHASE,
                    pruning_ratio=row['pruning_ratio'],layers=masks))
        return result
    QwenMoEAdapter.replace_router = recorded_replace
    import src.RL_experiment_runner as runner
    def no_calibration(*args, **kwargs):
        raise RuntimeError('Calibration forbidden')
    runner.load_calibs = no_calibration
    runner.create_experiment_directories = directory_mapper(runner.create_experiment_directories,ref,cfg)
    runner.main(config=CompressionConfig(**cfg))
    verify_masks(row,masks)
    samples = root/(identity+'.samples.json')
    verify_samples(row,json.loads(samples.read_bytes()))
    return [samples,root/(identity+'.masks.json')]


def run(seed, deadline, identity=None):
    rows = check_worker(seed,deadline)
    output = group(seed)
    root = output/'receipts'
    from replication.ratio25_quota import install
    from replication.volume_commit import commit_volume
    install(output,GROUP_STORAGE_BYTES)
    root.mkdir(parents=True,exist_ok=True)
    ref = calibration_refs()[group_key('codealpaca',seed)]
    verification = output/'calibration_verification.json'
    if identity is None:
        prepare_calibration_verification(ref,verification,deadline)
        commit_volume()
        for row in rows:
            key = row['identity']
            if list(root.glob(key+'.*')):
                raise RuntimeError('Existing attempt requires reconciliation')
            if deadline-time.time() < 120:
                raise TimeoutError('No time left for another evaluation')
            run_operation([sys.executable,'-u','-m','replication.squared_worker','--seed',str(seed),
                          '--deadline',str(deadline),'--identity',key], root/(key+'.log'), deadline,output)
            receipt = json.loads((root/(key+'.complete.json')).read_bytes())
            if receipt['operation']!=row or receipt['status']!='complete':
                raise ValueError('Invalid completion record')
        return
    row, = [item for item in rows if item['identity']==identity]
    verified = verify_calibration_snapshot(ref,verification)
    claim(root,row)
    started = time.time()
    try:
        files = evaluate(row,ref,verification,output)
        if verify_calibration_snapshot(ref,verification)!=verified:
            raise ValueError('Calibration snapshot changed')
        artifacts = [dict(path=str(f),sha256=_hash(f),bytes=f.stat().st_size) for f in files]
        atomic_json(root/(identity+'.complete.json'),dict(operation=row, status='complete',
            started=started,finished=time.time(),artifacts=artifacts,
            calibration_verification_sha256=verified,grading='pending_isolated_cpu'))
        commit_volume()
    except BaseException as exc:
        atomic_json(root/(identity+'.failed.json'),dict(identity=identity,error=repr(exc),finished=time.time()))
        raise


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--identity')
    run(**vars(parser.parse_args()))
