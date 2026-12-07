import ast
import hashlib
import io
import json
import os
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from replication import ratio25_protocol as protocol
from replication import ratio25_worker as worker
from replication import ratio25_supervisor as supervisor
from replication.protocol import digest, inventory as old_inventory


class ProtocolTests(unittest.TestCase):
    def test_exact_new_scope_and_original_calibration_bindings(self):
        old = old_inventory()
        rows = protocol.inventory()
        self.assertEqual(len(rows), 90)
        self.assertEqual(len({r['identity'] for r in rows}), 90)
        self.assertFalse({r['identity'] for r in rows} & {r['identity'] for r in old})
        self.assertEqual({r['kind'] for r in rows}, {'evaluation'})
        self.assertEqual({r['config']['compression_ratio'] for r in rows}, {0.25})
        refs = protocol.calibration_refs()
        self.assertEqual({r['calibration_identity'] for r in rows},
                         {r['identity'] for r in old if r['kind'] == 'calibration'})
        for row in rows:
            ref = refs[protocol.group_key(row['calibration'], row['seed'])]
            self.assertEqual(row['calibration_receipt_sha256'], ref['receipt_sha256'])
            self.assertEqual(row['calibration_artifacts_sha256'], digest(ref['artifacts']))
            self.assertFalse(row['config']['calibrate'])
            self.assertFalse(row['config']['subspace_explainability_calculation'])
            self.assertIsNone(__import__('src.adapters.CompressionConfig', fromlist=['CompressionConfig']).CompressionConfig(**row['config']).eval_size_limit)
        self.assertEqual(old, old_inventory())

    def test_every_group_has_fifteen_operations_and_distinct_paths(self):
        rows = protocol.inventory()
        roots = set()
        for calibration in protocol.DATASETS:
            for seed in protocol.SEEDS:
                group = [r for r in rows if r['calibration'] == calibration and r['seed'] == seed]
                self.assertEqual(len(group), 15)
                root = protocol.group_root(calibration, seed)
                roots.add(root)
                self.assertEqual(protocol.receipt_root(calibration, seed).parent, root)
                self.assertEqual(protocol.checkpoint_root(calibration, seed).parent, root)
                self.assertEqual({r['config']['output_dir'] for r in group}, {str(root/'experiments')})
        self.assertEqual(len(roots), 6)

    def test_changed_calibration_reference_rejected(self):
        saved = json.loads(protocol.REFS_PATH.read_text())
        saved['calibrations']['codealpaca_1005']['artifacts'][0]['sha256'] = 'f'*64
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'refs.json';path.write_text(json.dumps(saved))
            with patch.object(protocol, 'REFS_PATH', path), self.assertRaises(ValueError):
                protocol.inventory()


class CalibrationReuseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        artifact = self.root/'original'/'gate.pt';artifact.parent.mkdir();artifact.write_bytes(b'original bytes')
        artifacts = [dict(path=str(artifact), bytes=artifact.stat().st_size,
                          sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())]
        receipt = self.root/'original'/'receipt.json'
        receipt.write_text(json.dumps(dict(status='complete', identity='a'*64, artifacts=artifacts)))
        self.ref = dict(identity='a'*64, receipt_path=str(receipt),
                        receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),
                        artifacts=artifacts, artifacts_sha256=digest(artifacts))
        self.verification = self.root/'new'/'calibration_verification.json'

    def test_verification_hash_once_then_state_and_receipt_guard(self):
        original_hash = worker._hash
        with patch.object(worker, '_hash', wraps=original_hash) as hashed:
            first = worker.prepare_calibration_verification(self.ref, self.verification)
            second = worker.prepare_calibration_verification(self.ref, self.verification)
        self.assertEqual(first, second)
        self.assertEqual(hashed.call_count, 1)
        original = Path(self.ref['artifacts'][0]['path'])
        original.write_bytes(b'changed bytes!')
        with self.assertRaisesRegex(ValueError, 'state changed'):
            worker.verify_calibration_snapshot(self.ref, self.verification)

    def test_corrupt_calibration_never_publishes_verification(self):
        Path(self.ref['artifacts'][0]['path']).write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            worker.prepare_calibration_verification(self.ref, self.verification)
        self.assertFalse(self.verification.exists())

    def test_changed_receipt_and_verification_bindings_rejected(self):
        worker.prepare_calibration_verification(self.ref, self.verification)
        saved = json.loads(self.verification.read_text())
        saved['calibration_identity'] = 'b'*64
        self.verification.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, 'binding'):
            worker.verify_calibration_snapshot(self.ref, self.verification)
        Path(self.ref['receipt_path']).write_text('{}')
        with self.assertRaisesRegex(ValueError, 'receipt changed'):
            worker.prepare_calibration_verification(self.ref, self.verification)

    def test_only_input_directories_map_to_original_artifacts(self):
        ref = protocol.calibration_refs()['codealpaca_1005']
        config = protocol.inventory()[0]['config']
        def upstream(**kwargs):
            root = Path(kwargs['output_root'])/'group'
            return {key: root/key for key in ('root', 'gate_logits', 'reap_statistics', 'pruning_statistics', 'metrics_pruned')}
        mapped = worker.directory_mapper(upstream, ref, config)(output_root=config['output_dir'])
        for name in ('gate_logits', 'reap_statistics'):
            self.assertTrue(mapped[name].is_relative_to(protocol.ORIGINAL_ROOT))
        for name in ('root', 'pruning_statistics', 'metrics_pruned'):
            self.assertTrue(mapped[name].is_relative_to(config['output_dir']))
        with self.assertRaisesRegex(ValueError, 'output root'):
            worker.directory_mapper(upstream, ref, config)(output_root=protocol.ORIGINAL_ROOT)


class MaskTests(unittest.TestCase):
    def test_cardinality_ranges_and_old_masks_rejected(self):
        masks = {str(i): list(range(32)) for i in range(48)}
        worker.validate_masks(masks)
        for invalid in ([0]*32, list(range(64)), list(range(31))+[128]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                worker.validate_masks({**masks, '0': invalid})
        with self.assertRaises(ValueError):worker.validate_masks({**masks, '48': list(range(32))})

    def test_actual_upstream_selection_has_32_not_first32_numeric_old_mask(self):
        import torch
        # Execute only the original source's three selection statements, never
        # its model loader/evaluator. This tests its real sorting/tie behavior.
        source = Path(__file__).resolve().parents[1]/'src/RL_experiment_runner.py'
        tree = ast.parse(source.read_text())
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
        assign = lambda n, target: isinstance(n, ast.Assign) and any(target in ast.unparse(t) for t in n.targets)
        count = next(n for n in ast.walk(main) if assign(n, 'n_experts_to_prune'))
        sort = next(n for n in ast.walk(main) if assign(n, 'sorted_expert_indices'))
        select = next(n for n in ast.walk(main) if isinstance(n, ast.For) and ast.unparse(n.target) == 'expert_idx'
                      and ast.unparse(n.iter) == 'sorted_expert_indices.tolist()')
        code = compile(ast.fix_missing_locations(ast.Module(body=[count, sort, select], type_ignores=[])), str(source), 'exec')
        for scores in (torch.arange(128).flip(0).float(), torch.zeros(128)):
            selections = []
            for ratio in (0.25, 0.5):
                context = dict(torch=torch, adapter=SimpleNamespace(n_experts=128),
                               config=SimpleNamespace(compression_ratio=ratio),
                               experts_scores=scores, protected_experts=set(), experts_to_prune=set())
                exec(code, context)
                chosen = context['experts_to_prune']
                self.assertEqual(len(chosen), int(128*ratio))
                self.assertEqual(chosen, set(torch.sort(scores).indices[:int(128*ratio)].tolist()))
                selections.append(chosen)
            self.assertTrue(selections[0] <= selections[1])
        scores = torch.arange(128).flip(0).float()
        expected = set(torch.sort(scores).indices[:32].tolist())
        self.assertNotEqual(expected, set(sorted(torch.sort(scores).indices[:64].tolist())[:32]))

    def test_pristine_guard_prevents_cumulative_old_mask(self):
        import torch
        router = SimpleNamespace()
        adapter = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(gate=router))])))
        def replace(a, experts, layer):
            router._drop_mask = torch.zeros(128, dtype=torch.bool)
            router._drop_mask[list(experts)] = True
            router.experts_to_drop = set(experts)
            return router
        first, actual = worker.apply_pristine_mask(adapter, set(range(32)), 0, replace)
        self.assertEqual(actual, list(range(32)))
        with self.assertRaisesRegex(ValueError, 'already masked'):
            worker.apply_pristine_mask(adapter, set(range(32,64)), 0, replace)
        self.assertEqual(first._drop_mask.sum().item(), 32)

    def test_checkpoint_supports_32_while_preserving_64_default(self):
        class HFLM:
            batch_size = 8
            eot_token_id = 2
            tokenizer = SimpleNamespace(pad_token_id=0)
            model = SimpleNamespace(dtype='torch.float16', generation_config=SimpleNamespace(to_dict=lambda:{}))
        modules = {'lm_eval.models.huggingface': SimpleNamespace(HFLM=HFLM)}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules), \
                patch('importlib.metadata.version', return_value='fixture'), \
                patch('inspect.getfile', return_value=__file__), \
                patch('replication.batch_checkpoint.install_batch_checkpoint', return_value='hook'):
            masks = {str(i): list(range(32)) for i in range(48)}
            args = (tmp, 'a'*64, masks, ['humaneval'], {}, HFLM(), Mock())
            self.assertEqual(worker.generation_checkpoint(*args, expected_drop_count=32), 'hook')
            with self.assertRaisesRegex(ValueError, 'mask binding'):
                worker.generation_checkpoint(*args)
            masks.update({str(i): list(range(64)) for i in range(48)})
            self.assertEqual(worker.generation_checkpoint(*args), 'hook')


class SupervisorTests(unittest.TestCase):
    def test_storage_scan_tolerates_atomic_rename_but_not_other_errors(self):
        vanished = Mock()
        vanished.is_file.return_value = True
        vanished.stat.side_effect = FileNotFoundError('published under final name')
        present = Mock()
        present.is_file.return_value = True
        present.stat.return_value = SimpleNamespace(st_size=123)
        with patch.object(Path, 'rglob', return_value=iter([vanished, present])):
            self.assertEqual(supervisor._storage_used('/unused'), 123)
        vanished.stat.side_effect = PermissionError('unexpected access failure')
        with patch.object(Path, 'rglob', return_value=iter([vanished])), self.assertRaises(PermissionError):
            supervisor._storage_used('/unused')

    def test_completion_requires_new_ratio_original_parent_and_exact_bytes(self):
        row = protocol.inventory()[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);identity = row['identity'];artifacts = []
            for suffix in ('samples', 'masks'):
                path=root/f'{identity}.{suffix}.json';path.write_text('{}')
                artifacts.append(dict(path=str(path), bytes=2, sha256=hashlib.sha256(b'{}').hexdigest()))
            receipt = dict(identity=identity, status='complete', phase=protocol.PHASE, pruning_ratio=.25,
                           calibration_identity=row['calibration_identity'],
                           calibration_receipt_sha256=row['calibration_receipt_sha256'],
                           calibration_artifacts_sha256=row['calibration_artifacts_sha256'], artifacts=artifacts)
            path=root/f'{identity}.complete.json';path.write_text(json.dumps(receipt))
            self.assertTrue(supervisor.verify_completed(row, root))
            receipt['pruning_ratio']=.5;path.write_text(json.dumps(receipt))
            with self.assertRaises(ValueError):supervisor.verify_completed(row, root)
            receipt['pruning_ratio']=.25;path.write_text(json.dumps(receipt))
            (root/f'{identity}.samples.json').write_text('[]')
            with self.assertRaisesRegex(ValueError, 'changed'):supervisor.verify_completed(row, root)

    def test_worker_and_supervisor_reject_local_execution(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):worker.run('bad', '/bad', 1e20)
            with self.assertRaises(RuntimeError):supervisor.run_group('codealpaca', 1005, 1e20)

    def test_logs_are_piped_through_python_writer(self):
        process = SimpleNamespace(stdout=io.BytesIO(b'trusted fixture log'), returncode=0, poll=lambda:0)
        with tempfile.TemporaryDirectory() as tmp, patch.object(supervisor.subprocess, 'Popen', return_value=process) as popen:
            path=Path(tmp)/'log';supervisor.run_operation(['fixture'], path, 1e20, tmp)
            self.assertEqual(path.read_bytes(), b'trusted fixture log')
            self.assertEqual(popen.call_args.kwargs['stdout'], supervisor.subprocess.PIPE)

    def test_completed_fifteen_skipped_and_interrupted_operation_not_repeated(self):
        rows = [r for r in protocol.inventory() if r['calibration']=='codealpaca' and r['seed']==1005]
        for interrupted in (False, True):
            with self.subTest(interrupted=interrupted), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)/'receipts';root.mkdir()
                if interrupted:(root/(rows[0]['identity']+'.started.json')).write_text('{}')
                with patch.dict(os.environ, {'QWEN_REPLICATION_GPU_WORKER':'authorized-cloud-worker'}), \
                        patch.object(supervisor, 'receipt_root', return_value=root), \
                        patch.object(supervisor, 'group_root', return_value=Path(tmp)), \
                        patch.object(supervisor, 'verification_path', return_value=Path(tmp)/'verification.json'), \
                        patch.object(supervisor, 'prepare_calibration_verification') as prepare, \
                        patch.object(supervisor, 'verify_calibration_snapshot'), \
                        patch.object(supervisor, 'verify_completed', return_value=not interrupted) as completed, \
                        patch.object(supervisor, 'run_operation') as operation, \
                        patch('replication.ratio25_quota.install'), \
                        patch('replication.volume_commit.commit_volume'):
                    if interrupted:
                        with self.assertRaisesRegex(RuntimeError, 'no automatic retry'):
                            supervisor.run_group('codealpaca',1005,1e20)
                    else:
                        supervisor.run_group('codealpaca',1005,1e20)
                        self.assertEqual(completed.call_count, 15)
                        self.assertTrue((root/'codealpaca_1005.complete.json').exists())
                    prepare.assert_called_once()
                    operation.assert_not_called()


if __name__ == '__main__':
    unittest.main()
