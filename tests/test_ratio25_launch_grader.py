import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from replication import ratio25_launch_grader as g
from replication.ratio25_protocol import PHASE
from replication.ratio25_results import BoundedReader


class Ratio25GraderTests(unittest.TestCase):
    def prior(self,n,status='submitted'):
        return [(Path(str(i)),{'phase':PHASE,'identity':str(i),'bundle_sha256':'hash'+str(i),'reserved_usd':'.26','status':status}) for i in range(n)]

    def test_one_bundle_gets_only_one_attempt_including_ambiguous(self):
        for state in ['submitted','completed','failed','failed_or_ambiguous','reserved_before_create']:
            self.assertEqual(g.reservation_check(self.prior(1,state),'hash0','new'),'already_attempted')
            self.assertEqual(g.reservation_check(self.prior(1,state),'different','0'),'already_attempted')

    def test_six_live_attempts_limit_and_completed_jobs_release_slots(self):
        self.assertEqual(g.reservation_check(self.prior(6),'newhash','newid'),'capacity_full')
        self.assertEqual(g.reservation_check(self.prior(6,'completed'),'newhash','newid'),'ready')
        self.assertEqual(g.reservation_check(self.prior(6,'failed_or_ambiguous'),'newhash','newid'),'capacity_full')

    def test_thirty_six_reservations_exhaust_hold_even_when_failed(self):
        with self.assertRaises(ValueError):g.reservation_check(self.prior(36,'failed'),'newhash','newid')
        prior=self.prior(35,'completed');prior[0][1]['reserved_usd']='.30'
        with self.assertRaises(ValueError):g.reservation_check(prior,'newhash','newid')

    def test_sandbox_is_hard_bounded_isolated_cpu(self):
        args,kwargs=g.sandbox_kwargs('image','existing-app','a'*64)
        self.assertEqual(args[:2],('/bin/bash','-c'))
        self.assertIn('ulimit -f',args[2]);self.assertIn('grade_saved.py',args[2])
        self.assertEqual(kwargs['timeout'],3600);self.assertEqual(kwargs['cpu'],(1,1));self.assertEqual(kwargs['memory'],(4096,4096))
        self.assertTrue(kwargs['block_network']);self.assertFalse(kwargs['include_oidc_identity_token'])
        self.assertIsNone(kwargs['gpu']);self.assertEqual(kwargs['volumes'],{});self.assertEqual(kwargs['secrets'],[])
        self.assertEqual(kwargs['network_file_systems'],{})

    def test_exact_bundle_and_full_document_coverage_required(self):
        bundle=json.dumps({'identity':'a'*64,'samples':[{'doc_id':0},{'doc_id':1}]}).encode()
        value={'identity':'a'*64,'bundle_sha256':g.sha(bundle),'samples':[{'doc_id':0},{'doc_id':1}]}
        g.validate_grade(value,bundle)
        value['samples']=[{'doc_id':0},{'doc_id':0}]
        with self.assertRaises(ValueError):g.validate_grade(value,bundle)
        value['bundle_sha256']='b'*64
        with self.assertRaises(ValueError):g.validate_grade(value,bundle)

    def test_log_transfer_is_in_phase_egress_account(self):
        with tempfile.TemporaryDirectory() as tmp:
            reader=BoundedReader(None,Path(tmp))
            self.assertEqual(g.bounded_log(iter(['one','two']),reader,'grader:stdout'),b'onetwo')
            self.assertEqual(json.loads((Path(tmp)/'egress.json').read_bytes())['reserved_bytes'],g.MAX_LOG_BYTES)

    def test_no_legacy_budget_gate(self):
        source=Path(g.__file__).read_text()
        self.assertNotIn('gpu_launch_01.json',source);self.assertNotIn("approved_cap_usd')!='230'",source)
        self.assertEqual(g.GRADING_HOLD,g.RESERVATION*36)

    def test_reservation_precedes_create_and_ambiguous_create_is_not_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence=Path(tmp);identity='b'*64;bundle=evidence/'bundle.json';bundle.write_bytes(b'fixture')
            cache=evidence/'cache.tar.gz';cache.write_bytes(b'cache fixture')
            (evidence/'launch.json').write_text('{}')
            created=[]
            class Image:
                def add_local_file(self,*args,**kwargs):return self
            def create(*args,**kwargs):
                record=json.loads((evidence/'graders'/(identity+'.json')).read_bytes())
                self.assertEqual(record['status'],'reserved_before_create')
                self.assertEqual(record['reserved_usd'],'0.26')
                created.append(record)
                raise ConnectionError('response lost after possible create')
            fake=SimpleNamespace(Image=SimpleNamespace(from_id=lambda _:Image()),
                App=SimpleNamespace(lookup=lambda *a,**k:'existing'),Sandbox=SimpleNamespace(create=create))
            with patch.object(g,'validate_phase',return_value={'pushed_commit':'a'*40}), \
                    patch.object(g,'build_coding_bundle',return_value=bundle), \
                    patch.object(g,'CACHE_SHA',g.sha(cache.read_bytes())), \
                    patch.object(g.subprocess,'check_output',return_value=json.dumps({'cpu_hour_cost_sandbox':'.1','mem_gib_hour_cost_sandbox':'.01'})), \
                    patch.dict('sys.modules',{'modal':fake}):
                with self.assertRaises(ConnectionError):g.submit(identity,evidence,cache)
                self.assertEqual(g.submit(identity,evidence,cache)['status'],'already_attempted')
            self.assertEqual(len(created),1)
            self.assertEqual(json.loads((evidence/'graders'/(identity+'.json')).read_bytes())['status'],'failed_or_ambiguous')


if __name__=='__main__':unittest.main()
