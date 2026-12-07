"""Run one frozen upstream operation inside an explicitly authorized GPU job.

Scientific code is unchanged. Coding metrics are deferred to isolated CPU grading.
This module never creates cloud resources or invokes generated programs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from replication.protocol import MODEL_REVISION, atomic_json, claim, inventory


def install_evaluation_capture(root, identity, config_loader=None, before_eval=None, checkpoint_factory=None):
    from lm_eval import evaluator
    original=evaluator.simple_evaluate
    def capture(*args, **kwargs):
        if before_eval is not None:before_eval()
        tasks=kwargs.get('tasks')
        names=[tasks] if isinstance(tasks,str) else tasks
        if not names or any(t not in ('humaneval','mbpp','gsm8k','minerva_math500','mathqa') for t in names):
            raise ValueError('Unfrozen task')
        if config_loader is None:
            from lm_eval.tasks import TaskManager,get_task_dict
            task_objects=get_task_dict(names,task_manager=TaskManager())
            originals={name:task_objects[name].dump_config() for name in names}
            from replication.frozen_tasks import TASK_SETTINGS
            from replication.grade_saved import normalized
            for name in names:
                if normalized(originals[name])!=normalized(TASK_SETTINGS[name]['config']):
                    raise ValueError('Resolved task settings changed: '+name)
        else:
            originals=config_loader(names)
        kwargs['log_samples']=True
        if any(t in ('humaneval','mbpp') for t in names):
            kwargs['predict_only']=True
        checkpoint=checkpoint_factory(names, originals, kwargs.get('model')) if checkpoint_factory else None
        try:
            result=original(*args,**kwargs)
        finally:
            if checkpoint is not None:checkpoint.restore()
        if checkpoint is not None:
            result['replication_batch_checkpoint']={'saved_batches':checkpoint.misses,'replayed_batches':checkpoint.hits}
        result['replication_original_configs']=originals
        atomic_json(root/(identity+'.samples.json'),result)
        return result
    evaluator.simple_evaluate=capture


def generation_checkpoint(root, identity, masks, names, originals, model, commit, expected_drop_count=64):
    """Wrap only the pinned causal greedy boundary; do not regroup requests."""
    if names == ['mathqa']:return None
    if len(names)!=1:raise ValueError('Checkpoint requires one frozen task')
    import inspect
    import importlib.metadata
    import platform
    from lm_eval.models.huggingface import HFLM
    from replication.batch_checkpoint import install_batch_checkpoint
    from replication.protocol import digest
    from replication.grade_saved import normalized
    if not isinstance(model,HFLM) or model.batch_size != 8:
        raise ValueError('Checkpoint requires the original HFLM batch-eight path')
    if expected_drop_count not in (32,64):
        raise ValueError('Unsupported checkpoint pruning count')
    if len(masks)!=48 or any(len(v)!=expected_drop_count for v in masks.values()):
        raise ValueError('Incomplete checkpoint mask binding')
    runtime={name:importlib.metadata.version(name) for name in ('torch','transformers','lm_eval')}
    runtime.update(python=platform.python_version(),dtype=str(model.model.dtype),
                   pad_token_id=model.tokenizer.pad_token_id,eot_token_id=model.eot_token_id,
                   generation_config=model.model.generation_config.to_dict(),
                   source={str(Path(path).name):hashlib.sha256(Path(path).read_bytes()).hexdigest()
                           for path in (inspect.getfile(HFLM),__file__,inspect.getfile(install_batch_checkpoint))})
    binding={'identity':identity,'model_revision':MODEL_REVISION,
             'mask_sha256':digest(masks),'protocol_sha256':digest(normalized(originals)),
             'runtime_sha256':digest(runtime)}
    return install_batch_checkpoint(HFLM,root,lambda:binding,commit)


def run(identity, receipt_root, deadline):
    if os.environ.get('QWEN_REPLICATION_GPU_WORKER')!='authorized-cloud-worker':
        raise RuntimeError('Only execute inside the configured cloud worker')
    if deadline <= time.time():
        raise RuntimeError('Attempt deadline already expired')
    matches=[r for r in inventory() if r['identity']==identity]
    if len(matches)!=1: raise ValueError('Unknown identity')
    record=matches[0]; root=Path(receipt_root)
    if record['kind']=='evaluation':
        parent=next(r for r in inventory() if r['kind']=='calibration' and r['seed']==record['seed'] and r['calibration']==record['calibration'])
        receipt=json.loads((root/(parent['identity']+'.complete.json')).read_text())
        if receipt['identity']!=parent['identity'] or receipt['status']!='complete':
            raise ValueError('Calibration receipt mismatch')
        for entry in receipt['artifacts']:
            path=Path(entry['path'])
            if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
                raise ValueError('Calibration artifact changed')
    claim(root,record)
    started=time.time()
    atomic_json(root/(identity+'.status.json'),{'status':'loading','identity':identity,'started':started})
    try:
        # Preserve upstream precision and loading, but bind to the verified cache revision.
        from transformers import AutoTokenizer, AutoModelForCausalLM
        for cls in (AutoTokenizer,AutoModelForCausalLM):
            original=cls.from_pretrained
            def pinned(*args,_original=original,**kwargs):
                if args and args[0]=='Qwen/Qwen3-30B-A3B':
                    snapshot=Path('/model-cache/hub/models--Qwen--Qwen3-30B-A3B/snapshots')/MODEL_REVISION
                    if not snapshot.is_dir():raise FileNotFoundError(snapshot)
                    args=(str(snapshot),)+args[1:]
                kwargs['local_files_only']=True
                return _original(*args,**kwargs)
            cls.from_pretrained=pinned
        masks={}
        def verify_masks():
            if record['kind']=='evaluation' and (len(masks)!=48 or any(len(v)!=64 for v in masks.values())):
                raise ValueError('Expected 48 layers each with 64 masked experts before evaluation')
        checkpoint_factory=None
        checkpoint_root=os.environ.get('QWEN_BATCH_CHECKPOINT_ROOT')
        if checkpoint_root:
            from replication.volume_commit import commit_volume
            checkpoint_factory=lambda names,originals,model:generation_checkpoint(
                checkpoint_root,identity,masks,names,originals,model,commit_volume)
        install_evaluation_capture(root,identity,before_eval=verify_masks,checkpoint_factory=checkpoint_factory)
        from src.adapters.QwenMoEAdapter import QwenMoEAdapter
        original_replace=QwenMoEAdapter.replace_router
        def recorded_replace(adapter,experts,layer):
            result=original_replace(adapter,experts,layer)
            actual=result._drop_mask.nonzero().flatten().tolist()
            if set(actual)!=set(experts):raise ValueError('Applied mask differs from requested mask')
            masks[str(layer)]=sorted(actual)
            atomic_json(root/(identity+'.masks.json'),{'identity':identity,'layers':masks})
            return result
        QwenMoEAdapter.replace_router=recorded_replace
        from src.adapters.CompressionConfig import CompressionConfig
        import src.RL_experiment_runner as runner
        from replication.stream_calibration import load_calibs
        runner.load_calibs=load_calibs
        main=runner.main
        config=CompressionConfig(**record['config'])
        from src.eval import calibration_mixture_name
        from replication.storage_budget import install
        group=Path(config.output_dir)/(calibration_mixture_name(config.calibration_mixture) if config.calibration_mixture else config.dataset)/config.experiment_name
        # 348 GiB for six GPU groups, leaving 2 GiB for prepared datasets/cache.
        budget=install(group,58*1024**3)
        main(config=config)
        if budget.used()>budget.limit_bytes:raise RuntimeError('Storage allowance exceeded; no further operations')
        experiment_paths=list(Path(config.output_dir).glob('**/'+config.experiment_name))
        if len(experiment_paths)!=1: raise ValueError('Ambiguous output directory')
        files=sorted(p for p in experiment_paths[0].rglob('*') if p.is_file())
        if record['kind']=='calibration':
            stats=[p for p in files if p.name.startswith('expert_reap_statistics_')]
            if len(stats)!=48: raise ValueError(f'Expected 48 layer statistics, found {len(stats)}')
            gates=[p for p in files if p.name.endswith('_gate_logits.pt')]
            if len(gates)!=48:raise ValueError('Missing layer routing evidence')
            # Bind scores and routing artifacts; full activations remain preserved.
            files=[p for p in files if p.name.startswith(('expert_reap_statistics_','expert_score_terms_','layer_')) and ('gate_logits' in str(p) or 'reap_statistics' in str(p))]
        else:
            sample=root/(identity+'.samples.json')
            if not sample.exists(): raise ValueError('No saved evaluation samples')
            files=[sample,root/(identity+'.masks.json')]
        artifacts=[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in files]
        receipt=dict(identity=identity,status='complete',started=started,finished=time.time(),artifacts=artifacts,
            grading='pending_isolated_cpu' if config.eval_task in ('humaneval','mbpp') and record['kind']=='evaluation' else 'upstream')
        atomic_json(root/(identity+'.complete.json'),receipt)
        atomic_json(root/(identity+'.status.json'),receipt)
    except BaseException as error:
        atomic_json(root/(identity+'.status.json'),dict(identity=identity,status='failed',error=repr(error),finished=time.time()))
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--identity',required=True);p.add_argument('--receipts',required=True);p.add_argument('--deadline',type=float,required=True)
    a=p.parse_args();run(a.identity,a.receipts,a.deadline)
