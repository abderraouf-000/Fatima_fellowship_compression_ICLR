"""Offline generation receipt fixtures. Neither generated code nor Modal is invoked."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from replication import squared_recovery as recovery
from replication.frozen_tasks import TASK_SETTINGS
from replication.protocol import digest
from replication.ratio25_protocol import calibration_refs
from replication.ratio25_results import json_bytes, sha, VOLUME_READ_ATTEMPTS
from replication.squared_grading import INPUT_FIELDS
from replication.squared_preflight import AUDIT, EVIDENCE
from replication.squared_reap import PHASE, group, inventory


class Volume:
    def __init__(self):
        self.files = {}
        self.reads = []

    def listdir(self, name, recursive=False):
        if name not in self.files:
            return []
        return [SimpleNamespace(path=name, type=1, size=len(self.files[name]))]

    def read_file(self, name):
        self.reads.append(name)
        yield self.files[name]


def fixture(row):
    """Synthetic prompts and masks replace only their corresponding expected hashes."""
    task = row['config']['eval_task']
    cfg = TASK_SETTINGS[task]['config']
    n = TASK_SETTINGS[task]['count']
    he = task == 'humaneval'
    samples = [dict(doc_id=i, doc=dict(prompt='p', test='frozen'), target='t',
                    arguments=['prompt'], filter='create_test' if he else 'none',
                    doc_hash='d', prompt_hash='p', target_hash='t', resps=[['x']],
                    filtered_resps=[['px']] if he else ['x']) for i in range(n)]
    saved = dict(config={'batch_size': 8}, lm_eval_version='0.4.13', transformers_version='5.12.1',
                 samples={task: samples}, replication_original_configs={task: cfg},
                 configs={task: dict(cfg, metric_list=[dict(metric='bypass')], process_results='process_results')},
                 versions={task: 1.0}, replication_batch_checkpoint=dict(saved_batches=(n+7)//8, replayed_batches=0))
    saved['n-shot'] = {task: cfg['num_fewshot']}
    saved['n-samples'] = {task: dict(effective=n, original=n)}
    masks = {str(i): list(range(row['drop_count'])) for i in range(48)}
    row = dict(row, task_input_sha256=digest([{k:s[k] for k in INPUT_FIELDS} for s in samples]),
               runtime_sha256=digest(saved['config']), mask_sha256=digest(masks))
    row['identity'] = digest({k:v for k,v in row.items() if k != 'identity'})
    return row, saved, masks


def files(volume, row, saved, layers):
    root = group(row['seed'])
    key = row['identity']
    ref = calibration_refs()[root.name]
    snapshot = json_bytes(dict(status='complete_verified', calibration_identity=ref['identity'],
        calibration_receipt_sha256=ref['receipt_sha256'], calibration_artifacts_sha256=ref['artifacts_sha256'],
        file_states=[dict(path=a['path'], bytes=a['bytes']) for a in ref['artifacts']]))
    volume.files[str(root.relative_to('/outputs')/'calibration_verification.json')] = snapshot
    mask = dict(phase=PHASE, identity=key, pruning_ratio=row['pruning_ratio'], layers=layers)
    receipt = dict(operation=row, status='complete', grading='pending_isolated_cpu', started=100., finished=200.,
                   calibration_verification_sha256=sha(snapshot), artifacts=[])
    for suffix, data in (('samples', saved), ('masks', mask)):
        raw = json_bytes(data)
        path = root/'receipts'/(key+'.'+suffix+'.json')
        volume.files[str(path.relative_to('/outputs'))] = raw
        receipt['artifacts'].append(dict(path=str(path), bytes=len(raw), sha256=sha(raw)))
    name = str(root.relative_to('/outputs')/'receipts'/(key+'.complete.json'))
    volume.files[name] = json_bytes(receipt)
    return name


class Recovery(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.vol = Volume()
        self.fixtures = [fixture(row) for row in inventory()[:2]]
        self.row, self.saved, self.layers = self.fixtures[0]
        self.key = self.row['identity']
        self.folder = self.root/'recovered'/self.key
        self.name = files(self.vol, *self.fixtures[0])
        for p in (patch.object(recovery, 'inventory', return_value=[r[0] for r in self.fixtures]),
                  patch('replication.squared_reap.RUNTIME', self.row['runtime_sha256'])):
            p.start()
            self.addCleanup(p.stop)

    def test_correct_selection_cached_once_and_budget_shared(self):
        other = self.fixtures[1][0]['identity']
        for selection in ([other], []):
            self.assertEqual(recovery.recover(self.vol, self.root, selection), [])
        self.assertFalse((self.root/'egress.json').exists())
        self.assertEqual(recovery.recover(self.vol, self.root), [self.key])
        self.assertEqual(recovery.validated_samples(self.row, self.root), json_bytes(self.saved))
        files(self.vol, *self.fixtures[1])
        self.assertEqual(recovery.recover(self.vol, self.root, [other]), [other])
        self.assertEqual(recovery.recover(self.vol, self.root), [])
        self.assertEqual(len(self.vol.reads), 7)  # one calibration check shared across two tasks
        ledger = json.loads((self.root/'egress.json').read_bytes())
        self.assertEqual(ledger['phase'], PHASE)
        self.assertEqual([r['name'] for r in ledger['reads']], self.vol.reads)
        self.assertEqual(ledger['reserved_bytes'], sum(r['maximum_bytes'] for r in ledger['reads']))
        for record in ledger['reads']:
            if record['name'].endswith(('.samples.json', '.masks.json')):
                size = len(self.vol.files[record['name']])
                self.assertEqual(record['maximum_bytes'], VOLUME_READ_ATTEMPTS*size)

    def test_incomplete_then_complete_and_corruption(self):
        path = self.name.replace('.complete.json', '.masks.json')
        mask = self.vol.files.pop(path)
        self.assertEqual(recovery.recover(self.vol, self.root), [])
        with self.assertRaises(FileNotFoundError):
            recovery.validated_samples(self.row, self.root)
        self.vol.files[path] = mask
        self.assertEqual(recovery.recover(self.vol, self.root), [self.key])
        with self.assertRaises(ValueError):
            recovery.validated_samples(dict(self.row, seed=1006), self.root)
        for p in [self.folder/'receipt.json', self.folder/'verified.json',
                  self.root/'calibration_verifications/codealpaca_1005.json',
                  self.folder/(self.key+'.samples.json'), self.folder/(self.key+'.masks.json')]:
            raw = p.read_bytes()
            p.write_bytes(raw+b' ')
            with self.assertRaises(ValueError):
                recovery.validated_samples(self.row, self.root)
            p.write_bytes(raw)

    def test_rejects_mismatched_bindings(self):
        for selection in (['unknown'], [self.key, self.key], self.key):
            with self.assertRaises(ValueError):
                recovery.recover(self.vol, self.root, selection)
        self.assertFalse(self.vol.reads)
        for change in (lambda r: r['operation'].update(seed=1006),
                       lambda r: r['operation'].update(pruning_ratio=.25),
                       lambda r: r['artifacts'][0].update(path='/outputs/foreign'),
                       lambda r: r.update(calibration_verification_sha256='a'*64),
                       lambda r: r.update(finished=r['started']+100000),
                       lambda r: r['artifacts'][1].update(sha256='a'*64)):
            files(self.vol, *self.fixtures[0])
            receipt = json.loads(self.vol.files[self.name])
            change(receipt)
            self.vol.files[self.name] = json_bytes(receipt)
            with self.assertRaises(ValueError):
                recovery.recover(self.vol, self.root)
            self.assertFalse((self.folder/'verified.json').exists())

    def test_semantic_checks_even_with_consistent_receipt_hashes(self):
        for field, new in [('transformers_version', 'other'), ('config', dict(batch_size=4)),
                           ('replication_batch_checkpoint', dict(saved_batches=1, replayed_batches=0)),
                           ('configs', {}), ('n-shot', {'humaneval': 2})]:
            files(self.vol, self.row, dict(self.saved, **{field:new}), self.layers)
            with self.assertRaises(ValueError):
                recovery.recover(self.vol, self.root)
        self.layers['1'][0] = 127
        files(self.vol, *self.fixtures[0])
        with self.assertRaises(ValueError):
            recovery.recover(self.vol, self.root)
        self.assertFalse((self.folder/'verified.json').exists())

    def test_failed_reads_are_charged_and_phase_ledger_isolated(self):
        reader = recovery.BoundedReader(self.vol, self.root)
        with patch.object(self.vol, 'read_file', side_effect=ConnectionError()), self.assertRaises(ConnectionError):
            reader.read(self.name, recovery.MAX_RECEIPT_BYTES)
        path = self.root/'egress.json'
        ledger = json.loads(path.read_bytes())
        self.assertEqual(ledger['reserved_bytes'], recovery.MAX_RECEIPT_BYTES*VOLUME_READ_ATTEMPTS)
        with self.assertRaises(ValueError):
            reader.reserve('too large', recovery.EGRESS_LIMIT_BYTES)
        for change in (dict(phase='other'), dict(reserved_bytes=0)):
            path.write_bytes(json_bytes(dict(ledger, **change)))
            with self.assertRaises(ValueError):
                reader.reserve('another', 1)


class Archive(TestCase):
    def test_actual_mask_and_sample_shapes_from_archived_runs(self):
        root = EVIDENCE/'ratio25_20261207'
        if not (root.exists() and AUDIT.exists()):
            self.skipTest('Local historical records unavailable')
        # Temporary mock volume only. Historical answers stand in for the wire format.
        tasks = {}
        results = json.loads((root/'final_results_20261207/final_results.json').read_bytes())
        for r in results['results']:
            if r['task'] in ('humaneval','mbpp') and r['task'] not in tasks:
                i = r['identity']
                tasks[r['task']] = json.loads((root/'recovered'/i/(i+'.samples.json')).read_bytes())
        vol = Volume()
        rows = inventory()
        for row in rows:
            name = 'codealpaca_{}_{}.json'.format(row['seed'], int(100*row['pruning_ratio']))
            summary = json.loads((AUDIT/'saved'/name).read_bytes())
            layers = {k:sorted(v['pruned_sets']['reap_squared']) for k,v in summary['layers'].items()}
            files(vol, row, tasks[row['config']['eval_task']], layers)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(recovery.recover(vol, tmp), [r['identity'] for r in rows])
            for row in rows:
                raw = recovery.validated_samples(row, tmp)
                self.assertEqual(json.loads(raw), tasks[row['config']['eval_task']])
