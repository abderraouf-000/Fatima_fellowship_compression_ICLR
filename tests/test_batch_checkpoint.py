import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch

from replication.batch_checkpoint import install_batch_checkpoint, _bytes, _write_exclusive


class BatchCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.binding = dict(identity='a'*64, model_revision='pinned-model-revision',
                            mask_sha256='b'*64, protocol_sha256='c'*64, runtime_sha256='d'*64)
        self.calls = []
        calls = self.calls

        class Model:
            def _model_generate(self, context, max_length, stop, **kwargs):
                calls.append((context, max_length, stop, kwargs))
                return torch.cat([context, torch.tensor([[7, 9]]*len(context), dtype=context.dtype)], dim=1)

        self.model_class = Model
        self.model = Model()
        self.commit = Mock()
        self.hook = install_batch_checkpoint(Model, self.root, lambda: self.binding, self.commit)
        self.addCleanup(lambda: self.hook.restore())
        self.context = torch.tensor([[0, 0, 3], [4, 5, 6]], dtype=torch.int64)
        self.mask = torch.tensor([[0, 0, 1], [1, 1, 1]], dtype=torch.int64)

    def generate(self, **changes):
        args = dict(context=self.context, max_length=5, stop=['END', '\nclass'],
                    attention_mask=self.mask, do_sample=False, temperature=0.0)
        args.update(changes)
        return self.model._model_generate(**args)

    def test_mixed_padding_exact_original_call_and_cached_tokens(self):
        first = self.generate()
        second = self.generate()
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(second.dtype, first.dtype)
        self.assertEqual(second.device, self.context.device)
        self.assertEqual(len(self.calls), 1)
        self.assertIs(self.calls[0][0], self.context)
        self.assertIs(self.calls[0][3]['attention_mask'], self.mask)
        self.assertEqual(self.calls[0][2], ['END', '\nclass'])
        self.assertEqual(self.calls[0][3]['temperature'], 0.0)
        self.assertEqual((self.hook.misses, self.hook.hits), (1, 1))
        self.assertEqual(self.commit.call_count, 2)

    def test_context_order_mask_stops_and_generation_settings_are_keys(self):
        self.generate()
        self.generate(context=self.context.flip(0), attention_mask=self.mask.flip(0))
        self.generate(attention_mask=torch.ones_like(self.mask))
        self.generate(stop=['different stop'])
        self.generate(max_length=6)
        self.generate(repetition_penalty=1.1)
        self.assertEqual(len(self.calls), 6)

    def test_each_scientific_binding_isolated(self):
        self.generate()
        for key in ('identity', 'model_revision', 'mask_sha256', 'protocol_sha256', 'runtime_sha256'):
            original = self.binding[key]
            self.binding[key] = ('e'*64 if key != 'model_revision' else 'another-revision')
            self.generate()
            self.binding[key] = original
        self.assertEqual(len(self.calls), 6)
        self.generate()
        self.assertEqual(len(self.calls), 6)

    def test_dictionary_cannot_collide_with_tensor_encoding(self):
        self.generate()
        self.generate(attention_mask={'tensor_dtype':'torch.int64', 'shape':[2,3],
                                      'data':self.mask.tolist()})
        self.assertEqual(len(self.calls), 2)
        self.generate()
        self.assertEqual(len(self.calls), 2)

    def test_corruption_never_regenerates_or_returns_unverified_tokens(self):
        self.generate()
        path = next(self.root.glob('*/*.json'))
        record = json.loads(path.read_text())
        record['output']['data'][0][-1] = 10
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'integrity'):
            self.generate()
        self.assertEqual(len(self.calls), 1)

    def test_binding_mismatch_inside_existing_record_rejected(self):
        self.generate()
        path = next(self.root.glob('*/*.json'))
        record = json.loads(path.read_text())
        record['binding']['mask_sha256'] = 'e'*64
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.generate()

    def test_malformed_shape_or_bool_token_rejected_even_with_checksum(self):
        self.generate()
        path = next(self.root.glob('*/*.json'))
        record = json.loads(path.read_text())
        record['output']['data'][0][-1] = True
        record['output_sha256'] = hashlib.sha256(_bytes(record['output'])).hexdigest()
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'token values'):
            self.generate()

    def test_interruption_after_publish_reuses_completed_batch(self):
        self.commit.side_effect = RuntimeError('volume commit interrupted')
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            self.generate()
        self.assertEqual(len(list(self.root.glob('*/*.json'))), 1)
        self.commit.side_effect = None
        self.generate()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.hook.hits, 1)

    def test_process_restart_replays_same_batch_without_generating(self):
        expected = self.generate()
        self.hook.restore()
        self.hook = install_batch_checkpoint(self.model_class, self.root, lambda: self.binding, self.commit)
        self.assertTrue(torch.equal(self.generate(), expected))
        self.assertEqual(len(self.calls), 1)

    def test_sampling_and_opaque_arguments_rejected_before_gpu_call(self):
        for kwargs in ({'do_sample':True}, {'do_sample':None, 'temperature':0.5},
                       {'num_beams':2}, {'opaque':object()}, {'max_new_tokens':2}):
            with self.assertRaises(ValueError):
                self.generate(**kwargs)
        self.assertFalse(self.calls)

    def test_missing_binding_rejected_before_generation(self):
        del self.binding['mask_sha256']
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            self.generate()
        self.assertFalse(self.calls)

    def test_existing_checkpoint_never_overwritten(self):
        path = self.root/'entry.json'
        _write_exclusive(path, b'original')
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            _write_exclusive(path, b'changed')
        self.assertEqual(path.read_bytes(), b'original')
        self.assertFalse(list(self.root.glob('*.publish.lock')))

    def test_duplicate_install_refused(self):
        with self.assertRaisesRegex(RuntimeError, 'already installed'):
            install_batch_checkpoint(self.model_class, self.root, lambda: self.binding, self.commit)


if __name__ == '__main__':
    unittest.main()
