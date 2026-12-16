"""Offline bundle checks. Never import a task evaluator or run a completion."""
from hashlib import sha256
import json
from pathlib import Path
import unittest

from replication.frozen_tasks import TASK_SETTINGS
from replication.protocol import digest
from replication.squared_grading import bundles


def fixture(task='humaneval'):
    cfg = TASK_SETTINGS[task]
    he = task == 'humaneval'
    inputs = [dict(doc_id=i, doc={'prompt': 'prompt\n', 'test': 'tests'},
                   target='target', arguments=[['prompt']], filter='create_test' if he else 'none',
                   doc_hash='doc', prompt_hash='prompt', target_hash='target')
              for i in range(cfg['count'])]
    row = dict(identity=digest(task), config={'eval_task': task}, task_input_sha256=digest(inputs))
    samples = []
    for i, item in enumerate(inputs):
        text = ('    pass\n \t```python\nexcluded', '```\nexcluded', 'inline ```')[i % 3]
        samples.append(dict(item, resps=[[text]],
                            filtered_resps=[['prompt\n' + text]] if he else [text]))
    return row, {'samples': {task: samples}, 'replication_original_configs': {task: cfg['config']},
                 'n-samples': {task: {'effective': cfg['count']}}}


class SquaredGrading(unittest.TestCase):
    def test_fence_policy_and_independent_bundles(self):
        row, saved = fixture()
        raw = json.dumps(saved).encode()
        result = bundles(row, raw)
        self.assertEqual(result, bundles(row, raw))
        first, second = result['raw'], result['he-first-fence-v1']
        self.assertEqual(first['identity'], row['identity'])
        self.assertEqual(first['source_sha256'], sha256(raw).hexdigest())
        self.assertNotEqual(first['identity'], second['identity'])
        self.assertEqual([s['filtered_resps'] for s in second['samples'][:3]],
                         [[['prompt\n    pass\n']], [['prompt\n']], [['prompt\ninline ```']]])
        second['samples'][0]['doc'].clear()
        self.assertEqual(first['samples'], saved['samples']['humaneval'])

    def test_rejects_invalid_inputs(self):
        for task in ('humaneval', 'mbpp'):
            for mutation in ({'doc_id': 1}, {'filter': 'bad'}, {'arguments': []},
                             {'doc': {'test': 'modified'}}, {'filtered_resps': ['changed']},
                             {'resps': [['one', 'two']]}, {'resps': [['replaced']]}):
                with self.subTest(task=task, mutation=mutation):
                    row, saved = fixture(task)
                    saved['samples'][task][0].update(mutation)
                    with self.assertRaises(ValueError):
                        bundles(row, json.dumps(saved).encode())

    def test_reproduces_archived_raw_bundles(self):
        root = Path(__file__).resolve().parents[1] / 'replication_evidence/ratio25_20261207/recovered'
        if not root.exists():
            self.skipTest('Local two-seed archive not present')
        for task, identity, binding in [
            ('humaneval', '6ee1403f6829367d420374e8fe32e2c526f90a5eea91932feb0f69ca572c75c2',
             'aea74ffeddcda9a6abf707f70de99dd267433e145a2d12d66ef5b0064ea713b8'),
            ('mbpp', '0a6afef7cbbf1e7563f8402d0d3a37e245d7daf3c98307e1b308167b1c6ccfc7',
             'ce9a1a15565efb30b751723fccb06c3b25ee3ebd5f0e4920b99bdc855bf282ec'),
        ]:
            row = dict(identity=identity, config={'eval_task': task}, task_input_sha256=binding)
            folder = root / identity
            result = bundles(row, (folder / (identity + '.samples.json')).read_bytes())
            self.assertEqual(result['raw'], json.loads((folder / 'grading_bundle.json').read_bytes()))
            if task == 'mbpp':
                self.assertEqual(set(result), {'raw'})
