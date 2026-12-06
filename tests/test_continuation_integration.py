import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from replication.worker import install_evaluation_capture
from replication.execution_spec import GRADER_TIMEOUT_SECONDS, GRADER_RESERVATION_USD


class ContinuationIntegrationTests(unittest.TestCase):
    def test_terminal_checkpoint_reconciliation_preserves_completed_batch(self):
        from replication.continuation_runtime import preserve_incomplete_checkpoint_publications
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);identity='a'*64;folder=root/identity;folder.mkdir()
            (folder/'good.json').write_bytes(b'published output')
            (folder/'batch.publish.lock').write_bytes(b'publishing')
            (folder/'.batch-old.tmp').write_bytes(b'incomplete')
            with self.assertRaises(ValueError):preserve_incomplete_checkpoint_publications(root,[identity],'active')
            preserve_incomplete_checkpoint_publications(root,[identity],'failed')
            self.assertEqual((folder/'good.json').read_bytes(),b'published output')
            self.assertFalse((folder/'batch.publish.lock').exists())
            archive=root/'preserved_incomplete_publications'/'continuation_02'/identity
            self.assertEqual((archive/'batch.publish.lock').read_bytes(),b'publishing')
            self.assertEqual((archive/'.batch-old.tmp').read_bytes(),b'incomplete')

    def test_checkpoint_binding_accepts_pinned_nested_task_callables(self):
        from replication.worker import generation_checkpoint
        class HFLM:
            batch_size=8
            eot_token_id=0
            tokenizer=SimpleNamespace(pad_token_id=0)
            model=SimpleNamespace(dtype='float16',generation_config=SimpleNamespace(to_dict=lambda:{}))
        captured={}
        def install(cls,root,binding,commit):captured.update(binding());return 'hook'
        originals={'humaneval':{'filter_list':[{'filter_fn':lambda x:x}],
                               'fewshot_config':{'samples':lambda:[]}}}
        import replication.batch_checkpoint as cache
        # Keep a real source file for inspect.getfile while mocking installation.
        with patch.dict('sys.modules',{'lm_eval.models.huggingface':SimpleNamespace(HFLM=HFLM)}),patch('importlib.metadata.version',return_value='test'),patch.object(cache,'install_batch_checkpoint',install):
            result=generation_checkpoint('/unused','a'*64,{str(i):list(range(64)) for i in range(48)},['humaneval'],originals,HFLM(),lambda:None)
        self.assertEqual(result,'hook')
        self.assertEqual(len(captured['protocol_sha256']),64)

    def test_checkpoint_wrap_preserves_arguments_and_restores(self):
        events=[]
        model=object()
        checkpoint=SimpleNamespace(hits=2,misses=3,restore=lambda:events.append('restored'))
        def factory(names, originals, received_model):
            self.assertEqual(names,['gsm8k'])
            self.assertEqual(originals,{'gsm8k':{'official':'settings'}})
            self.assertIs(received_model,model)
            events.append('installed')
            return checkpoint
        def evaluate(**kwargs):
            self.assertIs(kwargs['model'],model)
            self.assertEqual(kwargs['batch_size'],8)
            self.assertNotIn('gen_kwargs',kwargs)
            events.append('evaluated')
            return {'samples':{'gsm8k':['untouched']},'results':{'official':1}}
        evaluator=SimpleNamespace(simple_evaluate=evaluate)
        with tempfile.TemporaryDirectory() as tmp,patch.dict('sys.modules',{'lm_eval':SimpleNamespace(evaluator=evaluator)}):
            install_evaluation_capture(Path(tmp),'id',config_loader=lambda names:{'gsm8k':{'official':'settings'}},checkpoint_factory=factory)
            result=evaluator.simple_evaluate(model=model,tasks='gsm8k',batch_size=8)
            self.assertEqual(events,['installed','evaluated','restored'])
            self.assertEqual(result['samples'],{'gsm8k':['untouched']})
            self.assertEqual(result['replication_batch_checkpoint'],{'saved_batches':3,'replayed_batches':2})
            self.assertEqual(json.loads((Path(tmp)/'id.samples.json').read_text()),result)

    def test_failed_evaluation_restores_hook_without_publishing_completion(self):
        restored=[]
        def evaluate(**kwargs):raise RuntimeError('interrupted')
        evaluator=SimpleNamespace(simple_evaluate=evaluate)
        checkpoint=SimpleNamespace(restore=lambda:restored.append(True))
        with tempfile.TemporaryDirectory() as tmp,patch.dict('sys.modules',{'lm_eval':SimpleNamespace(evaluator=evaluator)}):
            install_evaluation_capture(Path(tmp),'id',config_loader=lambda names:{'humaneval':{}},checkpoint_factory=lambda *args:checkpoint)
            with self.assertRaises(RuntimeError):evaluator.simple_evaluate(tasks='humaneval')
            self.assertEqual(restored,[True])
            self.assertFalse((Path(tmp)/'id.samples.json').exists())

    def test_grader_job_lifetime_exceeds_full_mbpp_timeout_budget(self):
        # Frozen metric: 3s per program, with a 4s process join maximum.
        self.assertGreaterEqual(GRADER_TIMEOUT_SECONDS,500*4+600)
        from decimal import Decimal
        cost=(Decimal('.1419')+4*Decimal('.024'))*GRADER_TIMEOUT_SECONDS/3600
        self.assertLessEqual(cost,Decimal(GRADER_RESERVATION_USD))

    def test_durable_batch_progress_is_distinct_from_tqdm(self):
        from replication.progress import summarize
        value=summarize('Running generate_until requests: 1%| | 1/164 [00:30<10:00, 2s/it]\n'
                        'QWEN_BATCH_CHECKPOINT={"kind":"saved","batch_rows":8,"durable_rows_this_process":8,"saved_batches":1,"replayed_batches":0}\n',30)
        self.assertEqual(value['completed_requests'],1)
        self.assertEqual(value['durable_answers'],8)
        self.assertNotIn('accuracy',value)


if __name__=='__main__':unittest.main()
