"""New 25% evaluations tied to the original six completed calibrations.

The historical 50% protocol and identities remain unchanged. No cloud calls or
calibration operations are performed by this module.
"""
import json
from pathlib import Path

from replication.frozen_tasks import TASK_SETTINGS
from replication.protocol import (COMMIT, DATASETS, METHODS, MODEL, MODEL_REVISION,
                                  SEEDS, TASKS, configuration, digest)

PHASE = 'qwen-two-seed-25-20261207'
OUTPUT_ROOT = '/outputs/' + PHASE
EVIDENCE_SUBDIR = 'ratio25_20261207'
PRUNING_RATIO = 0.25
DROP_COUNT = 32
LAYER_COUNT = 48
EXPERT_COUNT = 128
GROUP_STORAGE_BYTES = 3 * 1024**3
REFS_PATH = Path(__file__).with_name('ratio25_calibration_refs.json')
ORIGINAL_ROOT = '/outputs/qwen-two-seed-20261206'


def group_key(calibration, seed):
    if calibration not in DATASETS or type(seed) is not int or seed not in SEEDS:
        raise ValueError('Unknown calibration/seed')
    return f'{calibration}_{seed}'


def group_root(calibration, seed):
    return Path(OUTPUT_ROOT) / 'groups' / group_key(calibration, seed)


def receipt_root(calibration, seed):
    return group_root(calibration, seed) / 'receipts'


def checkpoint_root(calibration, seed):
    return group_root(calibration, seed) / 'batch_checkpoints'


def calibration_refs():
    from replication.protocol import inventory as original_inventory
    saved = json.loads(REFS_PATH.read_bytes())
    if saved.get('schema_version') != 1:
        raise ValueError('Unknown calibration reference schema')
    refs = saved['calibrations']
    originals = {group_key(r['calibration'], r['seed']): r for r in original_inventory()
                 if r['kind'] == 'calibration'}
    if set(refs) != set(originals):
        raise ValueError('Expected exactly six original calibration references')
    for key, original in originals.items():
        ref = refs[key]
        if any(ref.get(name) != original[name] for name in ('identity', 'calibration', 'seed', 'config')):
            raise ValueError('Original calibration identity/configuration changed')
        if ref['receipt_path'] != f"{ORIGINAL_ROOT}/receipts/{original['identity']}.complete.json":
            raise ValueError('Unexpected original calibration receipt path')
        if (len(ref['receipt_sha256']) != 64
                or digest(ref['artifacts']) != ref['artifacts_sha256']):
            raise ValueError('Calibration artifact binding changed')
        names = [Path(a['path']).name for a in ref['artifacts']]
        expected = {f'{stem}{i}{ending}' for i in range(LAYER_COUNT)
                    for stem, ending in (('layer_', '_gate_logits.pt'),
                                         ('expert_reap_statistics_', '.pt'),
                                         ('expert_score_terms_', '.pt'))}
        if len(names) != 144 or set(names) != expected:
            raise ValueError('Incomplete original calibration artifact set')
        if any(not Path(a['path']).is_relative_to(ORIGINAL_ROOT)
               or type(a['bytes']) is not int or a['bytes'] <= 0
               or len(a['sha256']) != 64 for a in ref['artifacts']):
            raise ValueError('Invalid calibration artifact reference')
    return refs


def inventory():
    refs = calibration_refs()
    records = []
    for calibration in DATASETS:
        for seed in SEEDS:
            ref = refs[group_key(calibration, seed)]
            for method in METHODS:
                for task in TASKS:
                    config = configuration(calibration, seed, method, task,
                                           output_root=str(group_root(calibration, seed) / 'experiments'))
                    config['compression_ratio'] = PRUNING_RATIO
                    binding = {'phase': PHASE, 'source': COMMIT, 'model_revision': MODEL_REVISION,
                               'config': config, 'calibration_identity': ref['identity'],
                               'calibration_receipt_sha256': ref['receipt_sha256'],
                               'calibration_artifacts_sha256': ref['artifacts_sha256'],
                               'runtime_transformers': '5.12.1', 'lm_eval': '0.4.13',
                               'resolved_task': TASK_SETTINGS[task],
                               'capture_policy': 'original_calibration_reuse_ratio25_v1'}
                    records.append(dict(identity=digest(binding), calibration=calibration, seed=seed,
                                        kind='evaluation', pruning_ratio=PRUNING_RATIO,
                                        calibration_identity=ref['identity'],
                                        calibration_receipt_sha256=ref['receipt_sha256'],
                                        calibration_artifacts_sha256=ref['artifacts_sha256'], config=config))
    return records
