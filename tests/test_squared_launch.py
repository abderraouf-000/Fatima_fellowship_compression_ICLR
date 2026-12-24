"""No backend calls. Exercise the bounded launch specification and dry-run guards."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock
from replication import squared_launch as launch, squared_modal as deploy
from replication import squared_worker as worker


class LaunchTests(unittest.TestCase):
    def test_boundaries(self):
        plan=launch.prepare()
        deploy.validate_manifest(json.loads(json.dumps(plan)))
        self.assertEqual(list(plan['groups']),['codealpaca_1005','codealpaca_1006'])
        self.assertEqual(deploy.remaining(0,0),8280)
        self.assertEqual(deploy.SPEC['retries'],0)
        self.assertEqual(deploy.SPEC['max_containers'],2)
        for field in ('inventory','volumes','image','phase','spec','groups'):
            with self.assertRaises(ValueError):
                deploy.validate_manifest(dict(plan,**{field:None}))
        for name in ('squared_reap','squared_grading','squared_cpu','squared_recovery','squared_worker'):
            self.assertIn('replication/'+name+'.py',plan['source'])

    def test_no_repeat(self):
        with TemporaryDirectory() as tmp,patch.object(launch,'EVIDENCE',Path(tmp)),patch('sys.argv',['sq','--launch']):
            path=Path(tmp)/'launch.json'
            launch.reserve(path,{'status':'ambiguous'})
            with self.assertRaises(FileExistsError):
                launch.reserve(path,{})
            with patch.object(launch,'build_deployment') as builder,self.assertRaises(ValueError):
                launch.main()
            builder.assert_not_called()

    def test_two_parallel_workers_and_no_image_build(self):
        import sys
        modal=Mock()
        with patch.dict(sys.modules,{'modal':modal}):
            plan=launch.prepare()
            app,_=deploy.build_deployment(launch.ROOT,launch.EVIDENCE/'manifest.json',plan['source'])
            modal.Image.from_id.assert_called_once_with(deploy.IMAGE_ID)
            limits=app.function.call_args.kwargs
            self.assertEqual((limits['gpu'],limits['cpu'],limits['memory']),('A100-80GB',(4,4),(131072,131072)))
            self.assertEqual((limits['timeout'],limits['startup_timeout'],limits['retries']),(8400,600,0))
            self.assertEqual(limits['max_containers'],2)
            app.run.assert_not_called()

    def test_valid_child_environment(self):
        import time
        with patch.dict(os.environ,dict(QWEN_SQUARED_WORKER=deploy.PHASE,
                                      QWEN_REPLICATION_GPU_WORKER='authorized-cloud-worker')):
            for seed in (1005,1006):
                rows=worker.check_worker(seed,time.time()+8200)
                self.assertEqual([(r['pruning_ratio'],r['config']['eval_task']) for r in rows],
                   [(.5,'humaneval'),(.5,'mbpp'),(.25,'humaneval'),(.25,'mbpp')])
