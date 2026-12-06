import json
from pathlib import Path
import tempfile
import unittest
from replication.protocol import configuration, inventory, claim
from replication.progress import summarize
from src.adapters.CompressionConfig import CompressionConfig

class ReplicationTests(unittest.TestCase):
    def test_full_scope(self):
        rows=inventory()
        self.assertEqual(len(rows),96)
        self.assertEqual(sum(r['kind']=='calibration' for r in rows),6)
        self.assertEqual(len({r['identity'] for r in rows}),96)
        self.assertEqual({r['config']['compression_ratio'] for r in rows},{.5})
    def test_config_upstream_compatible(self):
        for row in inventory():
            c=CompressionConfig(**row['config'])
            self.assertEqual(c.calib_size,512)
            self.assertIsNone(c.eval_size_limit)
            self.assertFalse(c.exclude_hitters)
            self.assertFalse(c.normalize_explainability_scores)
    def test_calibration_not_evaluation(self):
        for row in inventory():
            c=row['config']
            self.assertEqual(c['calibrate'],not c['extrinsic_eval'])
            self.assertEqual(c['calibrate'],c['subspace_explainability_calculation'])
    def test_seed_outputs(self):
        configs=[r['config'] for r in inventory() if r['kind']=='calibration']
        self.assertEqual(len({c['experiment_name'] for c in configs}),6)
        self.assertEqual({c['seed'] for c in configs},{1005,1006})
    def test_mixture(self):
        self.assertEqual(configuration('mixture',1005)['calibration_mixture'],'alpaca:30,GSM8K:35,CodeAlpaca:35')
    def test_unknown_rejected(self):
        for args in [('bad',1005),('mixture',42),('mixture',1005,'reap_score','bad')]:
            with self.assertRaises(ValueError): configuration(*args)
    def test_duplicate_attempt(self):
        with tempfile.TemporaryDirectory() as root:
            row=inventory()[0];claim(root,row)
            with self.assertRaises(FileExistsError):claim(root,row)
    def test_progress_not_overcount(self):
        self.assertEqual(summarize('Calibrating batch 12/512',120)['completed_batches'],11)
        self.assertIsNone(summarize('Calibrating batch 2/512',120)['eta_seconds'])
    def test_saving_not_done(self):
        s=summarize('Calibrating batch 512/512\nComputing expert contribution scores: dataset=x, layer=47',1000)
        self.assertEqual(s['stage'],'scoring_and_saving')
        self.assertIsNone(s['eta_seconds'])

if __name__=='__main__':unittest.main()

class SafetyTests(unittest.TestCase):
    def test_grading_rejects_local_execution(self):
        from replication.grade_saved import grade
        with self.assertRaises(RuntimeError):grade('/missing','bad')
    def test_worker_rejects_local_execution(self):
        from replication.worker import run
        with self.assertRaises(RuntimeError):run('missing','/missing',0)
    def test_coding_capture_defers_metrics(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from replication.worker import install_evaluation_capture
        seen={}
        def evaluate(*args,**kwargs):seen.update(kwargs);return {'samples':{},'results':{}}
        evaluator=SimpleNamespace(simple_evaluate=evaluate)
        with tempfile.TemporaryDirectory() as tmp, patch.dict('sys.modules',{'lm_eval':SimpleNamespace(evaluator=evaluator)}):
            install_evaluation_capture(Path(tmp),'id',config_loader=lambda names:{n:{} for n in names})
            evaluator.simple_evaluate(tasks='humaneval')
            self.assertTrue(seen['predict_only'])
            self.assertTrue(seen['log_samples'])
            self.assertTrue((Path(tmp)/'id.samples.json').exists())

class BundleTests(unittest.TestCase):
    def test_coding_bundle_preserves_program_and_tests(self):
        from replication.coding_bundle import build
        sample={'doc_id':0,'filter':'none','doc':{'test':'original test'},'filtered_resps':['original program']}
        result={'samples':{'humaneval':[sample]},'n-samples':{'humaneval':{'effective':1}},'configs':{'humaneval':{}},'replication_original_configs':{'humaneval':{}}}
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'saved.json';source.write_text(json.dumps(result));target=Path(tmp)/'bundle.json'
            build(source,'id','humaneval','none',target)
            self.assertEqual(json.loads(target.read_text())['samples'],[sample])
            with self.assertRaises(FileExistsError):build(source,'id','humaneval','none',target)
    def test_partial_bundle_rejected(self):
        from replication.coding_bundle import build
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'saved.json';source.write_text(json.dumps({'samples':{'mbpp':[{'doc_id':0,'filter':'none'}]},'n-samples':{'mbpp':{'effective':500}},'configs':{'mbpp':{}},'replication_original_configs':{'mbpp':{}}}))
            with self.assertRaises(ValueError):build(source,'id','mbpp','none',Path(tmp)/'bundle.json')

class CaptureTests(unittest.TestCase):
    def test_missing_masks_prevent_evaluation(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from replication.worker import install_evaluation_capture
        calls=[]
        def fail():raise ValueError('incomplete masks')
        evaluator=SimpleNamespace(simple_evaluate=lambda **kwargs:calls.append(kwargs))
        with tempfile.TemporaryDirectory() as tmp,patch.dict('sys.modules',{'lm_eval':SimpleNamespace(evaluator=evaluator)}):
            install_evaluation_capture(Path(tmp),'id',config_loader=lambda names:{},before_eval=fail)
            with self.assertRaises(ValueError):evaluator.simple_evaluate(tasks='gsm8k')
            self.assertEqual(calls,[])
    def test_original_metrics_preserved_for_cpu_grading(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from replication.worker import install_evaluation_capture
        evaluator=SimpleNamespace(simple_evaluate=lambda **kwargs:{'configs':{'humaneval':{'metric_list':['bypass']}}})
        original={'humaneval':{'metric_list':['pass_at_k']}}
        with tempfile.TemporaryDirectory() as tmp,patch.dict('sys.modules',{'lm_eval':SimpleNamespace(evaluator=evaluator)}):
            install_evaluation_capture(Path(tmp),'id',config_loader=lambda names:original)
            result=evaluator.simple_evaluate(tasks='humaneval')
            self.assertEqual(result['replication_original_configs'],original)

class StorageTests(unittest.TestCase):
    def test_storage_limit_preserves_existing_file(self):
        from replication.storage_budget import StorageBudget
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);existing=root/'old';existing.write_bytes(b'12345');budget=StorageBudget(root,10)
            with self.assertRaises(RuntimeError):budget.check(root/'new',6)
            self.assertEqual(existing.read_bytes(),b'12345')
            budget.check(root/'new',5)
            with self.assertRaises(ValueError):budget.check(root.parent/'outside',1)

class GraderBudgetTests(unittest.TestCase):
    def test_duplicate_and_overbudget_stop_before_cloud_access(self):
        import hashlib
        from unittest.mock import patch
        from replication import launch_grader
        for duplicate in (False,True):
            with self.subTest(duplicate=duplicate),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);bundle=root/'bundle.json';bundle.write_text('{}');cache=root/'cache';cache.write_bytes(b'fixture')
                (root/'gpu_launch_01.json').write_text(json.dumps({'approved_cap_usd':'230','ancillary_hold_usd':'75'}))
                prior={'bundle_sha256':hashlib.sha256(bundle.read_bytes()).hexdigest() if duplicate else 'old','cache_sha256':'cache','reserved_usd':'1' if duplicate else '75'}
                (root/'old.json').write_text(json.dumps(prior))
                argv=['grader','--bundle',str(bundle),'--cache',str(cache),'--cache-sha256',hashlib.sha256(cache.read_bytes()).hexdigest(),'--attempt','new']
                with patch.object(launch_grader,'EVIDENCE',root),patch('sys.argv',argv),patch.object(launch_grader.subprocess,'check_output') as cloud:
                    with self.assertRaises(ValueError):launch_grader.main()
                    cloud.assert_not_called()
                    self.assertFalse((root/'new.json').exists())

class EvaluationProgressTests(unittest.TestCase):
    def test_batched_generation_progress_is_not_accuracy(self):
        value=summarize('Running generate_until requests: 15%|█| 25/164 [05:31<26:59, 11.65s/it]',100)
        self.assertEqual(value['stage'],'evaluation')
        self.assertEqual(value['completed_requests'],25)
        self.assertEqual(value['total_requests'],164)
        self.assertEqual(value['eta_seconds'],1619)
        self.assertNotIn('accuracy',value)
