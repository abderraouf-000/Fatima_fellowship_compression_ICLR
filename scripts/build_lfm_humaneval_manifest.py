"""Freeze all 164 HumanEval questions before any comparative scoring."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.mixed_domain_pruning.calibration import canonical_hash
from src.mixed_domain_pruning.pilot_protocol import MODEL_ID, MODEL_REVISION

REVISION = '6d43fb980f9fee3c892a914eda09951f772ad10d'
URL = f'https://raw.githubusercontent.com/openai/human-eval/{REVISION}/data/HumanEval.jsonl.gz'
PREFIX = 'Complete the Python function below. Return the complete Python function/module, preserving the supplied signature and docstring. Return only Python code, optionally inside one enclosing Python code fence. Do not include tests or explanations in the final answer.\n\n'

def build(raw, pilot):
    rows = [json.loads(line) for line in gzip.decompress(raw).splitlines() if line]
    rows.sort(key=lambda r: int(r['task_id'].split('/')[-1]))
    if [r['task_id'] for r in rows] != [f'HumanEval/{i}' for i in range(164)]:
        raise ValueError('Expected exactly all164 unique HumanEval tasks')
    old = {i['row']['task_id']: i for i in pilot['items'] if i['domain'] == 'coding'}
    items = []
    for i, row in enumerate(rows):
        if row['task_id'] in old and row != old[row['task_id']]['row']:
            raise ValueError('Published HumanEval rows differ from pilot')
        prompt = PREFIX + row['prompt']
        items.append({'item_id': f'humaneval_{i}', 'domain': 'coding', 'task_id': row['task_id'],
            'row_sha256': canonical_hash(row), 'user_prompt': prompt,
            'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
            'grader': {'kind': 'humaneval_external_sandbox', 'reference': row['test'],
                       'entry_point': row['entry_point'], 'evaluator_revision': REVISION}})
    result = {'schema_version': 1, 'purpose': 'full_humaneval_forced_reasoning_skip',
        'model_id': MODEL_ID, 'model_revision': MODEL_REVISION,
        'source_url': URL, 'source_revision': REVISION,
        'source_sha256': hashlib.sha256(raw).hexdigest(), 'items': items,
        'conditions': ['unpruned', 'reap', 'replaceability_only', 'frequency'],
        'pruning_ratio': 0.5, 'reasoning_end_prefilled': True,
        'generation': {'do_sample': True, 'temperature': 0.1, 'top_k': 50,
                       'top_p': 1.0, 'repetition_penalty': 1.05,
                       'max_new_tokens': 2048, 'batch_size': 1, 'seed': 1234},
        'order': 'task_id ascending; all four conditions per task',
        'accuracy_policy': 'Original HumanEval tests in separate isolated CPU environment; unfinished/invalid outputs remain failures; interrupted run is partial, not full benchmark.',
        'reuse_policy': 'No pilot answers reused; every task-condition generated under this frozen run protocol.'}
    result['manifest_sha256'] = canonical_hash(result)
    return result

if __name__ == '__main__':
    with urllib.request.urlopen(URL, timeout=30) as response:
        raw = response.read(2 * 1024**2)
    result = build(raw, json.loads((ROOT/'configs/lfm_protocol_pilot_manifest.json').read_text()))
    print(json.dumps(result, indent=2))
