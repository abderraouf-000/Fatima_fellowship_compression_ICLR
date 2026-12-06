"""Frozen code-based Qwen replication; no cloud operations on import."""
import hashlib
import json
from replication.frozen_tasks import TASK_SETTINGS
from pathlib import Path
COMMIT = '9e9d9dfd496cf85fd82f56bc2e256e3feec99681'
SEEDS = (1005, 1006)
DATASETS = {'codealpaca': 'CodeAlpaca', 'tulu_math': 'allenai/tulu-3-sft-personas-math', 'mixture': 'mixture_0'}
MIXTURE = 'alpaca:30,GSM8K:35,CodeAlpaca:35'
METHODS = ('replaceablity_only_score', 'reap_score', 'least_frequency')
TASKS = ('humaneval', 'mbpp', 'gsm8k', 'minerva_math500', 'mathqa')
MODEL = 'Qwen/Qwen3-30B-A3B'
MODEL_REVISION = 'ad44e777bcd18fa416d9da3bd8f70d33ebb85d39'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def configuration(calibration, seed, method=None, task=None, output_root='/outputs/qwen-two-seed-20261206'):
    if calibration not in DATASETS or seed not in SEEDS:
        raise ValueError('Unknown calibration/seed')
    if (method is None) != (task is None) or method is not None and (method not in METHODS or task not in TASKS):
        raise ValueError('Unknown evaluation configuration')
    return dict(model=MODEL, seed=seed, dataset=DATASETS[calibration],
        calibration_mixture=MIXTURE if calibration == 'mixture' else '',
        calib_size=512, calibs_batch_size=1, include_answers=True, include_question=True,
        compression_ratio=0.5, layer_idx_to_prune=0, experts_per_iteration=1,
        explainability_calculation_method='subspace_explainability', explainability_type='selected',
        normalize_explainability_scores=False, exclude_hitters=False, iterative_pruning=False,
        output_dir=output_root, experiment_name=f'{calibration}_seed_{seed}',
        pruning_strategy=method or 'reap_score', eval_task=task or 'minerva_math500',
        calibrate=method is None, subspace_explainability_calculation=method is None,
        prune_experts=method is not None, extrinsic_eval=method is not None,
        note='Qwen3-30B-A3B')


def inventory():
    records=[]
    for calibration in DATASETS:
        for seed in SEEDS:
            for method, task in [(None, None)]+[(m,t) for m in METHODS for t in TASKS]:
                config=configuration(calibration,seed,method,task)
                identity=digest({'source':COMMIT,'model_revision':MODEL_REVISION,'config':config,'capture_policy':'router_logits_and_all_upstream_score_arrays_v1','runtime_transformers':'5.12.1','lm_eval':'0.4.13','resolved_task':TASK_SETTINGS[task] if task else None})
                records.append(dict(identity=identity, calibration=calibration, seed=seed,
                    kind='calibration' if method is None else 'evaluation', config=config))
    return records


def atomic_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,default=str)+'\n')
    temporary.replace(path)


def claim(root, record):
    """An interrupted attempt is never silently rerun. No destructive cleanup."""
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    path=root/(record['identity']+'.started.json')
    with path.open('x') as handle:
        json.dump(record,handle,indent=2)
    return path
