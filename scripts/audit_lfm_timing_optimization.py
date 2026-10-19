"""Compare saved same-batch likelihood records before/after task-index change.

Read/checksum artifacts only. No model, provider, or generated-program execution.
"""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.launch_lfm_timing import STUDY
from src.mixed_domain_pruning.artifacts import read_checkpoint, save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash


def compare_blocks(before, after):
    if before['binding'] != after['binding']:
        raise ValueError('Different condition identities')
    if before['batch_size'] != after['batch_size'] or before['request_ids'] != after['request_ids']:
        raise ValueError('Different batch or prompt identities')
    if len(before['results']) != 8 or len(after['results']) != 8:
        raise ValueError('Incomplete timing block')
    if before.get('timing_variant', 'standard') != 'standard' or after.get('timing_variant') != 'prepared_task_index':
        raise ValueError('Wrong optimization variants')
    samples = [(a['harness_sample'], b['harness_sample'])
               for a, b in zip(before['results'], after['results'])]
    return dict(answers=8, exact_sample_matches=sum(a == b for a, b in samples),
                batch_size=before['batch_size'], binding=before['binding'],
                before_seconds=before['wall_seconds'], after_seconds=after['wall_seconds'])


def audit():
    blocks = {}
    protocol_hash = read_checkpoint(STUDY / 'protocol.json')[1]
    for folder in sorted(STUDY.glob('timing_15_v*/recovered')):
        for path in sorted(folder.glob('*.json')):
            value, digest = read_checkpoint(path)
            if 'wall_seconds' not in value or 'batch_size' not in value:
                continue
            if value['binding']['mode'] != 'likelihood':
                continue
            if value['binding']['protocol_sha256'] != protocol_hash:
                raise ValueError('Wrong protocol')
            key = (canonical_hash(value['binding']), value['batch_size'])
            variant = value.get('timing_variant', 'standard')
            slot = blocks.setdefault(key, {})
            if variant in slot:
                raise ValueError('Ambiguous duplicate block')
            slot[variant] = (value, str(path), digest)
    comparisons = []
    for variants in blocks.values():
        if not {'standard', 'prepared_task_index'} <= variants.keys():
            continue
        old, new = variants['standard'], variants['prepared_task_index']
        row = compare_blocks(old[0], new[0])
        row.update(before_path=old[1], before_sha256=old[2], after_path=new[1], after_sha256=new[2])
        comparisons.append(row)
    result = dict(protocol_sha256=protocol_hash, observed_epoch=time.time(),
                  same_batch_blocks=len(comparisons),
                  answers=sum(r['answers'] for r in comparisons),
                  exact_sample_matches=sum(r['exact_sample_matches'] for r in comparisons),
                  comparisons=comparisons,
                  limitation='Only conditions with both saved variants. This is not batch-1 versus batch-8 equivalence or full benchmark accuracy.')
    if '--save' in sys.argv:
        save_checkpoint(STUDY / f'timing_optimization_audit_{time.time_ns()}.json', result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    audit()
