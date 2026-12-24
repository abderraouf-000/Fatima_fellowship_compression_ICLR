"""Offline inventory for Rauf's codealpaca coding ablation. No launch or recalibration."""
from decimal import Decimal
import json
from pathlib import Path

from replication.protocol import COMMIT, MODEL_REVISION, SEEDS, configuration, digest
from replication.ratio25_protocol import calibration_refs, group_key
from replication.ratio25_results import sha, validate_saved
from replication.frozen_tasks import TASK_SETTINGS

ROOT = Path(__file__).resolve().parents[1]
PHASE = 'qwen-codealpaca-reap-squared-v1'
TASKS = ('humaneval', 'mbpp')
RATIOS = (50, 25)
STRATEGY = 'reap_squared'
SOURCE_TREE = '99d8d3caaf38c45ae1af654f74946cf79e1cf82c8ffd10d5f35ab63c3699dd12'
RUNTIME = '37be20def74aa11fc921154efc850179cca08c6bd9cafc70e2eeb966e80ed090'
INPUTS = {
    'humaneval': 'aea74ffeddcda9a6abf707f70de99dd267433e145a2d12d66ef5b0064ea713b8',
    'mbpp': 'ce9a1a15565efb30b751723fccb06c3b25ee3ebd5f0e4920b99bdc855bf282ec',
}
# Digest of the sorted per-layer removed sets in the original score summaries.
MASKS = {
    (1005, 50): '5c8bebc61b212583ee3968c6ca49cd8822c86bf799358df3613cd077699f7b9a',
    (1005, 25): 'fcaf1a3689b4c73445bccd17b70105285509e4ef341a515759188996baaeddc9',
    (1006, 50): '06cd6e7fdfccb3adf017bd6573b6a2aff88833784e0fc9121c52ef12059e7af8',
    (1006, 25): '1e515c7f80cf85bb77d83ff2e1839ea2e489c2c0d7994d4d557534df6ff6224d',
}
GRADER = 'ceb8647065139a2dabf24884649a0c73aa2d7efe81672d7874edb3c907a2a4fc'
CACHE = '5bfbb9446c4b7a90b580f54dcc7a02e1d0edea43bba9365e6014f39ab5c6d516'
EXECUTION_SECONDS = 140 * 60
STARTUP_SECONDS = 600
EXTRA_SECONDS = 122
CAP = Decimal('25')


def group(seed):
    return Path('/outputs') / PHASE / group_key('codealpaca', seed)


def inventory():
    refs = calibration_refs()
    if sha((ROOT/'replication/ratio25_calibration_refs.json').read_bytes()) != 'cda06540fe8fac3f5cb471204fb5c0614200a269469d1d187b437b767e085e59':
        raise ValueError('Original calibration references changed')
    if digest(TASK_SETTINGS) != 'd36b5d94c12b7a9af1622130b64b559e7497bdce88e18734c1b6921932c7df7d':
        raise ValueError('Frozen task settings changed')
    records = []
    for seed in SEEDS:
        ref = refs[group_key('codealpaca', seed)]
        for pct in RATIOS:
            for task in TASKS:
                # Use the old approved configuration without extending its inventory.
                out = group(seed) / str(pct) / task
                cfg = configuration('codealpaca', seed, 'reap_score', task, output_root=str(out))
                cfg.update(pruning_strategy=STRATEGY, compression_ratio=pct / 100)
                binding = dict(phase=PHASE, source=COMMIT, source_sha256=SOURCE_TREE,
                    model_revision=MODEL_REVISION, kind='evaluation', calibration='codealpaca',
                    seed=seed, pruning_ratio=pct/100, config=cfg, drop_count=128*pct//100,
                    calibration_identity=ref['identity'], calibration_receipt_sha256=ref['receipt_sha256'],
                    calibration_artifacts_sha256=ref['artifacts_sha256'], mask_sha256=MASKS[seed,pct],
                    task_input_sha256=INPUTS[task], runtime_sha256=RUNTIME,
                    resolved_task_sha256=digest(TASK_SETTINGS[task]),
                    grading=['raw', 'he-first-fence-v1'] if task == 'humaneval' else ['raw'],
                    grader_sha256=GRADER, cache_sha256=CACHE)
                records.append(dict(identity=digest(binding), **binding))
    return records


def verify_masks(row, layers):
    if set(layers) != set(map(str, range(48))):
        raise ValueError('Missing or extra layers')
    for experts in layers.values():
        if (len(experts) != row['drop_count'] or len(set(experts)) != len(experts)
                or any(type(i) is not int or not 0 <= i < 128 for i in experts)):
            raise ValueError('Invalid expert selection')
    if digest({k: sorted(v) for k,v in layers.items()}) != row['mask_sha256']:
        raise ValueError('Different experts from archived squared REAP ranking')


def verify_samples(row, saved):
    task = row['config']['eval_task']
    validate_saved(saved, task)
    if (digest(saved['config']) != RUNTIME or saved['transformers_version'] != '5.12.1'
            or saved['lm_eval_version'] != '0.4.13'):
        raise ValueError('Runtime differs from historical Qwen runs')
    fields = ('doc_id','doc','target','arguments','filter','doc_hash','prompt_hash','target_hash')
    items = sorted(saved['samples'][task], key=lambda x: x['doc_id'])
    if digest([{k:s[k] for k in fields} for s in items]) != row['task_input_sha256']:
        raise ValueError('Frozen documents, prompts, tests or decoding changed')


def proposal(rates):
    rate = lambda k: Decimal(str(rates[k]))
    worker = rate('gpu_hour_cost_a100_80gb') + 4*rate('cpu_hour_cost') + 128*rate('mem_gib_hour_cost')
    cpu = rate('cpu_hour_cost_sandbox') + 4*rate('mem_gib_hour_cost_sandbox')
    if cpu > Decimal('.26'):
        raise ValueError('Isolated grader exceeds proposal')
    gpu = worker * 2 * (EXECUTION_SECONDS + STARTUP_SECONDS + EXTRA_SECONDS) / 3600
    grading = sum(len(x['grading']) for x in inventory()) * Decimal('.26')
    storage = 6 * rate('volume_storage_gib_month_cost') * 31 / 30
    transfer = 20 * rate('egress_gib_cost')
    total = gpu + grading + storage + transfer
    if total > CAP:
        raise ValueError('Proposed attempt exceeds $25')
    return {key: str(cost) for key, cost in dict(worker_hourly=worker, gpu_workers=gpu,
            isolated_cpu=grading, storage=storage, retrieval=transfer, total=total, cap=CAP).items()}
