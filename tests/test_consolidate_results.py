import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from replication import consolidate_results as consolidate
from replication.frozen_tasks import TASK_SETTINGS
from replication.protocol import inventory


def complete_report():
    results = []
    for row in inventory():
        if row['kind'] != 'evaluation':
            continue
        task = row['config']['eval_task']
        results.append({'identity': row['identity'], 'calibration': row['calibration'],
                        'seed': row['seed'], 'method': row['config']['pruning_strategy'], 'task': task,
                        'status': 'graded', 'questions': TASK_SETTINGS[task]['count'],
                        'metrics': {metric: 0.5 for _, name, metric in consolidate.METRIC_COLUMNS if name == task}})
    return {'expected_evaluations': 90, 'graded': 90, 'results': results}


class ConsolidationGuards(unittest.TestCase):
    def test_pending_result_never_publishes_final_directory(self):
        report = complete_report()
        report['graded'] = 89
        report['results'][-1]['status'] = 'grading_pending'
        with tempfile.TemporaryDirectory() as temporary:
            evidence = Path(temporary)
            target = evidence / 'final'
            with patch.object(consolidate, 'run_verified_report', return_value=report):
                with self.assertRaisesRegex(ValueError, 'all 90'):
                    consolidate.publish(evidence, target)
            self.assertFalse(target.exists())

    def test_duplicate_or_foreign_identity_is_rejected(self):
        for replacement in (complete_report()['results'][0]['identity'], 'f' * 64):
            report = complete_report()
            report['results'][-1]['identity'] = replacement
            with self.subTest(replacement=replacement), self.assertRaisesRegex(ValueError, 'all 90'):
                consolidate.validate_complete_report(report, inventory())

    def test_configuration_or_metric_variant_mismatch_is_rejected(self):
        for field, value in [('method', 'least_frequency'), ('questions', 32), ('metrics', {'wrong': 1})]:
            report = complete_report()
            report['results'][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                consolidate.validate_complete_report(report, inventory())

    def test_exact_inventory_produces_18_rows_with_all_eight_metrics(self):
        report = complete_report()
        consolidate.validate_complete_report(report, inventory())
        table = consolidate.configuration_table(report['results'])
        self.assertEqual(len(table), 18)
        columns = {column for column, _, _ in consolidate.METRIC_COLUMNS}
        self.assertEqual(len(columns), 8)
        self.assertTrue(all(columns.issubset(row) for row in table))
        self.assertTrue(all(row[column] == 50.0 for row in table for column in columns))

    def test_mask_integrity_and_cross_benchmark_consistency(self):
        identity = 'a' * 64
        mask = {'identity': identity, 'layers': {str(i): list(range(64)) for i in range(48)}}
        normalized = consolidate.validated_layers(mask, identity)
        configurations = {}
        key = ('codealpaca', 1005, 'least_frequency')
        consolidate.record_configuration_mask(configurations, key, 'humaneval', normalized)
        different = copy.deepcopy(normalized)
        different['0'][-1] = 64
        with self.assertRaisesRegex(ValueError, 'differs across'):
            consolidate.record_configuration_mask(configurations, key, 'mbpp', different)
        with self.assertRaisesRegex(ValueError, 'Duplicate benchmark'):
            consolidate.record_configuration_mask(configurations, key, 'humaneval', normalized)
        for invalid in ([0] * 64, list(range(63)), list(range(63)) + [128]):
            changed = copy.deepcopy(mask)
            changed['layers']['0'] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                consolidate.validated_layers(changed, identity)

    def test_changed_original_receipt_cannot_be_relabelled_as_unchanged(self):
        identity = 'a' * 64
        receipt = {'identity': identity, 'status': 'complete', 'artifacts': []}
        raw = json.dumps(receipt).encode()
        digest = hashlib.sha256(raw).hexdigest()
        verified = {'receipt': receipt, 'receipt_sha256': digest}
        consolidate.verify_original_receipt(identity, digest, raw, verified)
        with self.assertRaisesRegex(ValueError, 'hash changed'):
            consolidate.verify_original_receipt(identity, digest, raw + b' ', verified)
        changed = copy.deepcopy(verified)
        changed['receipt']['status'] = 'failed'
        with self.assertRaisesRegex(ValueError, 'receipt changed'):
            consolidate.verify_original_receipt(identity, digest, raw, changed)

    def test_coding_bundle_cannot_repair_saved_program_or_tests(self):
        saved = {'replication_original_configs': {'humaneval': {'frozen': True}},
                 'samples': {'humaneval': [{'filter': 'create_test', 'doc_id': 0,
                                           'filtered_resps': ['saved program'], 'doc': {'test': 'original test'}}]}}
        bundle = {'identity': 'a' * 64, 'task': 'humaneval', 'filter': 'create_test',
                  'task_config': {'frozen': True}, 'source_sha256': 'b' * 64,
                  'samples': copy.deepcopy(saved['samples']['humaneval'])}
        consolidate.verify_coding_binding(bundle, saved, 'a' * 64, 'humaneval', 'b' * 64)
        bundle['samples'][0]['filtered_resps'] = ['repaired program']
        with self.assertRaisesRegex(ValueError, 'exact saved answers'):
            consolidate.verify_coding_binding(bundle, saved, 'a' * 64, 'humaneval', 'b' * 64)

    def test_aggregate_is_checked_against_per_question_metrics(self):
        result = {'task': 'minerva_math500', 'metrics': {'exact_match,none': 0.0, 'math_verify,none': 0.0}}
        saved = {'samples': {'minerva_math500': [{'filter': 'none', 'exact_match': 0, 'math_verify': 0} for _ in range(500)]}}
        consolidate.verify_aggregation(result, saved)
        result['metrics']['math_verify,none'] = 0.5
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            consolidate.verify_aggregation(result, saved)

    def test_existing_directory_is_preserved_without_reading_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            evidence = Path(temporary)
            target = evidence / 'existing'
            target.mkdir()
            sentinel = target / 'keep.txt'
            sentinel.write_text('unchanged')
            with patch.object(consolidate, 'validate_evidence') as verify:
                with self.assertRaises(FileExistsError):
                    consolidate.publish(evidence, target)
                verify.assert_not_called()
            self.assertEqual(sentinel.read_text(), 'unchanged')


if __name__ == '__main__':
    unittest.main()
