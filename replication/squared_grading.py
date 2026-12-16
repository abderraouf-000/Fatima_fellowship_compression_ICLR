"""Prepare squared-REAP inputs for the unchanged isolated CPU grader. Data only."""
from copy import deepcopy
from hashlib import sha256
import json
import re

from replication.protocol import digest
from replication.ratio25_results import validate_saved

FENCE = 'he-first-fence-v1'
INPUT_FIELDS = ('doc_id', 'doc', 'target', 'arguments', 'filter',
                'doc_hash', 'prompt_hash', 'target_hash')


def bundles(row: dict, raw: bytes) -> dict[str, dict]:
    """Call after verifying the sample artifact against its evaluation receipt."""
    task = row['config']['eval_task']
    if task not in ('humaneval', 'mbpp'):
        raise ValueError('Expected a coding task')
    saved = json.loads(raw)
    if set(saved['samples']) != {task}:
        raise ValueError('Unexpected task in coding artifact')
    validate_saved(saved, task)
    samples = saved['samples'][task]
    inputs = [{k: s[k] for k in INPUT_FIELDS}
              for s in sorted(samples, key=lambda s: s['doc_id'])]
    if digest(inputs) != row['task_input_sha256']:
        raise ValueError('Frozen task documents, prompts, tests or arguments changed')

    for sample in samples:
        responses = sample.get('resps')
        if not (isinstance(responses, list) and len(responses) == 1
                and isinstance(responses[0], list) and len(responses[0]) == 1
                and isinstance(responses[0][0], str)):
            raise ValueError('Expected exactly one raw completion per sample')
        text = responses[0][0]
        expected = [[sample['doc']['prompt'] + text]] if task == 'humaneval' else [text]
        if sample.get('filtered_resps') != expected:
            raise ValueError('Filtered program differs from the raw continuation')

    original = dict(identity=row['identity'], task=task, filter=samples[0]['filter'],
                    task_config=saved['replication_original_configs'][task],
                    source_sha256=sha256(raw).hexdigest(), samples=samples)
    result = {'raw': original}
    if task == 'humaneval':
        trimmed = deepcopy(original)
        trimmed['identity'] = digest([FENCE, row['identity'], digest(original)])
        for sample in trimmed['samples']:
            text = sample['resps'][0][0]
            prefix = re.split(r'(?m)^[ \t]*```', text, maxsplit=1)[0]
            sample['filtered_resps'] = [[sample['doc']['prompt'] + prefix]]
        result[FENCE] = trimmed
    return result
