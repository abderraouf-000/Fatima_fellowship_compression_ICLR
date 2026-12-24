"""Verify bounded grading with synthetic sandbox and billing interfaces only."""
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import MagicMock, patch

from replication import squared_cpu as cpu
from replication.squared_launch import prepare


class SquaredCPU(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        plan = prepare()
        self.rows = plan['inventory']
        self.row = self.rows[0]
        source = plan['source']
        manifest = cpu.json_bytes(plan)
        rates = dict(gpu_hour_cost_a100_80gb='2.69', cpu_hour_cost='.04730', mem_gib_hour_cost='.008',
                     cpu_hour_cost_sandbox='.14190', mem_gib_hour_cost_sandbox='.024',
                     volume_storage_gib_month_cost='.09', egress_gib_cost='.04')
        pricing = cpu.proposal(rates)
        (self.root/'manifest.json').write_bytes(manifest)
        self.ledger = dict(phase=cpu.PHASE, approved_cap_usd='25', grading_hold_usd='3.12',
                           pricing=pricing, rates=rates, reserved_usd=pricing['total'], automatic_retries=0,
                           pushed_commit='a'*40, source=source, manifest_sha256=cpu.sha(manifest),
                           status='submitted', submissions={
                               'codealpaca_'+str(i): dict(status='submitted', call_id='fc-'+str(i))
                               for i in (1005, 1006)})
        (self.root/'launch.json').write_bytes(cpu.json_bytes(self.ledger))
        self.modal = MagicMock()
        self.modal.Sandbox.create.return_value.object_id = 'sb-1'
        self.sb = self.modal.Sandbox.from_id.return_value
        self.sb.poll.return_value = 0
        self.sb.stderr = iter(['stderr'])
        for mock in (patch.dict('sys.modules', {'modal': self.modal}),
                     patch.object(cpu, 'validated_samples', return_value=b'saved'),
                     patch.object(cpu, 'bundles', side_effect=self.fake_bundles),
                     patch.object(cpu.subprocess, 'check_output', return_value=json.dumps({
                         'cpu_hour_cost_sandbox': '.1419', 'mem_gib_hour_cost_sandbox': '.024'}))):
            mock.start()
            self.addCleanup(mock.stop)

    def fake_bundles(self, row, raw):
        self.assertEqual(raw, b'saved')
        return {p: dict(identity=row['identity'] if p=='raw' else cpu.sha(row['identity'].encode()),
                        task=row['config']['eval_task'], samples=[{'doc_id': i} for i in (0, 1)])
                for p in row['grading']}

    def submit(self, policy='raw'):
        return cpu.submit(self.row, policy, self.root)

    def test_reservation_precedes_create_and_lost_reply_is_permanent(self):
        def lose_reply(*args, **kwargs):
            record = cpu.attempts(self.root)[0][1]
            self.assertEqual(record['status'], 'reserved_before_create')
            self.assertEqual(record['reserved_usd'], '0.26')
            self.assertEqual((kwargs['timeout'], kwargs['cpu'], kwargs['memory']),
                             (3600, (1, 1), (4096, 4096)))
            self.assertIsNone(kwargs['gpu'])
            self.assertTrue(kwargs['block_network'])
            for k in ('secrets', 'volumes', 'network_file_systems', 'include_oidc_identity_token'):
                self.assertFalse(kwargs[k])
            raise ConnectionError()
        self.modal.Sandbox.create.side_effect = lose_reply
        with self.assertRaises(ConnectionError):
            self.submit()
        self.assertEqual(self.submit()['status'], 'already_attempted')
        self.assertEqual(cpu.collect(self.root)[0]['status'], 'requires_reconciliation')
        self.modal.Sandbox.create.assert_called_once()

    def test_budget_and_inputs(self):
        self.assertEqual(sum(len(row['grading']) for row in self.rows), cpu.MAX_ATTEMPTS)
        self.assertEqual(cpu.MAX_ATTEMPTS*cpu.RESERVATION, cpu.HOLD)
        with self.assertRaises(ValueError):
            self.submit('other')
        with self.assertRaises(ValueError):
            cpu.submit(dict(self.row, seed=1007), 'raw', self.root)
        cpu.subprocess.check_output.return_value = json.dumps(
            {'cpu_hour_cost_sandbox': '.2', 'mem_gib_hour_cost_sandbox': '.1'})
        with self.assertRaisesRegex(ValueError, 'price'):
            self.submit()
        (self.root/'launch.json').write_bytes(cpu.json_bytes(dict(self.ledger, grading_hold_usd='0')))
        with self.assertRaisesRegex(ValueError, 'budget'):
            self.submit()
        self.modal.Sandbox.create.assert_not_called()
        self.assertFalse(cpu.attempts(self.root))

    def test_rejects_mismatched_reservation_or_manifest_before_spending(self):
        for change in ({'reserved_usd': '1.50'}, {'source': {}}, {'automatic_retries': 1},
                       {'status': 'submitting'}, {'manifest_sha256': '0'*64}):
            (self.root/'launch.json').write_bytes(cpu.json_bytes(dict(self.ledger, **change)))
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.submit()
        self.modal.Sandbox.create.assert_not_called()
        self.assertFalse(cpu.attempts(self.root))

    def test_four_slots_distinct_policy_and_staged_integrity(self):
        ids = []
        for row in self.rows:
            for policy in row['grading']:
                res = cpu.submit(row, policy, self.root)
                if len(ids) == 4:
                    self.assertEqual(res['status'], 'capacity_full')
                    self.assertEqual(len(set(ids)), 4)
                    (self.root/'bundles'/(ids[0]+'.json')).write_bytes(b'changed')
                    with self.assertRaisesRegex(ValueError, 'altered'):
                        cpu.collect(self.root)
                    return
                ids.append(res['identity'])
        self.fail('No concurrent limit')

    def test_collect_and_recheck_result(self):
        identity = self.submit('he-first-fence-v1')['identity']
        raw = (self.root/'bundles'/(identity+'.json')).read_bytes()
        value = dict(identity=identity, bundle_sha256=cpu.sha(raw), metrics={'pass@1': .5},
                     samples=[dict(doc_id=i, metrics={'pass@1': i}) for i in (0, 1)])
        self.sb.stdout = iter(['QWEN_GRADES_JSON='+json.dumps(value)])
        with self.assertRaisesRegex(ValueError, 'aggregate'):
            cpu.validate_result(dict(value, metrics={'pass@1': 1}), raw)
        with self.assertRaisesRegex(ValueError, 'identity'):
            cpu.validate_result(dict(value, bundle_sha256='0'*64), raw)
        self.assertEqual(cpu.collect(self.root)[0]['status'], 'graded')
        self.assertEqual(cpu.collect(self.root), [])
        self.assertGreater(json.loads((self.root/'egress.json').read_bytes())['reserved_bytes'], 0)
        result = self.root/'graders'/(identity+'.results.json')
        self.assertEqual(json.loads(result.read_bytes()), value)
        result.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'result changed'):
            cpu.collect(self.root)

    def test_failed_sandbox_does_not_requeue_or_produce_grade(self):
        identity = self.submit()['identity']
        self.sb.poll.return_value = 1
        self.sb.stdout = iter([])
        self.assertEqual(cpu.collect(self.root)[0]['status'], 'failed')
        self.assertEqual(self.submit()['status'], 'already_attempted')
        self.assertFalse((self.root/'graders'/(identity+'.results.json')).exists())
