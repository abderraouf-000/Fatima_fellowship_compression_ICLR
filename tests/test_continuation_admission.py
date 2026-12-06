import json
import tempfile
import unittest
import subprocess
from pathlib import Path
from replication.continuation_admission import classify, archive_interrupted, quote, recorded_supervisor_timeout

ROWS = [{'identity':'a'*64, 'kind':'calibration'}, {'identity':'b'*64, 'kind':'evaluation'}]

def base():
    return {'a'*64+'.complete.json':json.dumps({'identity':'a'*64,'status':'complete'}).encode()}


class ContinuationAdmissionTests(unittest.TestCase):
    def test_remote_deadline_distinct_from_poll_timeout(self):
        command=['/.uv/.venv/bin/python','-u','-c',"from replication.supervisor import run_group; run_group('codealpaca',1005,1796544847.7)"]
        self.assertTrue(recorded_supervisor_timeout(subprocess.TimeoutExpired(command,21499.99)))
        self.assertFalse(recorded_supervisor_timeout(TimeoutError()))
        self.assertFalse(recorded_supervisor_timeout(subprocess.TimeoutExpired(['network_probe'],21500)))
        self.assertFalse(recorded_supervisor_timeout(subprocess.TimeoutExpired(command,10)))

    def test_active_worker_refused(self):
        with self.assertRaises(ValueError): classify(ROWS,base(),'active')

    def test_no_calibration_rerun(self):
        with self.assertRaises(ValueError): classify(ROWS,{},'failed')

    def test_missing_complement(self):
        p=classify(ROWS,base(),'failed')
        self.assertEqual(p['missing'],['b'*64]);self.assertEqual(p['interrupted'],[])

    def test_saved_answers_never_regenerated(self):
        f=base();f['b'*64+'.samples.json']=b'{}'
        with self.assertRaises(ValueError): classify(ROWS,f,'failed')

    def test_bad_completion_refused(self):
        f=base();f['b'*64+'.complete.json']=b'{"identity":"wrong","status":"complete"}'
        with self.assertRaises(ValueError): classify(ROWS,f,'failed')

    def test_unknown_partial_refused(self):
        f=base();f['b'*64+'.unexpected']=b'unknown'
        with self.assertRaises(ValueError): classify(ROWS,f,'failed')

    def test_archive_requires_approval_and_preserves_bytes(self):
        f=base();name='b'*64+'.started.json';f[name]=b'original interrupted attempt'
        p=classify(ROWS,f,'failed')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/name).write_bytes(f[name])
            with self.assertRaises(ValueError): archive_interrupted(root,p,'attempt_02',False)
            self.assertEqual((root/name).read_bytes(),f[name])
            archive_interrupted(root,p,'attempt_02',True)
            self.assertEqual((root/'preserved_attempts'/'attempt_02'/('b'*64)/name).read_bytes(),f[name])
            self.assertFalse((root/name).exists())

    def test_changed_partial_refused_before_move(self):
        f=base();name='b'*64+'.log';f[name]=b'old';p=classify(ROWS,f,'failed')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/name).write_bytes(b'new')
            with self.assertRaises(ValueError): archive_interrupted(root,p,'attempt_02',True)
            self.assertEqual((root/name).read_bytes(),b'new')

    def test_new_answers_block_archive(self):
        f=base();name='b'*64+'.log';f[name]=b'old';p=classify(ROWS,f,'failed')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/name).write_bytes(b'old');(root/('b'*64+'.samples.json')).write_bytes(b'new answers')
            with self.assertRaises(ValueError): archive_interrupted(root,p,'attempt_02',True)
            self.assertTrue((root/name).exists())

    def test_quote_preserves_prior_reservations_and_exceeds_230(self):
        rates={'gpu_hour_cost_a100_80gb':'2.69','cpu_hour_cost':'.0473','mem_gib_hour_cost':'.008',
               'volume_storage_gib_month_cost':'.09','egress_gib_cost':'.04',
               'cpu_hour_cost_sandbox':'.1419','mem_gib_hour_cost_sandbox':'.024'}
        old={'preparation_reserved_usd':'9.75','pricing':{'compute_ceiling_usd':'144.4184'},'approved_cap_usd':'230'}
        p=quote(rates,old,'13.95',12)
        self.assertFalse(p['within_original_cap']);self.assertFalse(p['original_ledger_modified'])
        self.assertEqual(p['future_grading_hold_usd'],'3.12')
        self.assertEqual(p['execution_spec']['execution_seconds'],14400)
        self.assertGreater(float(p['total_envelope_usd']),250)

    def test_deployment_bounds_without_cloud_calls(self):
        from unittest.mock import MagicMock,patch
        from types import SimpleNamespace
        from replication.modal_continuation import build_deployment,ROOT
        from replication.continuation_admission import sha
        app=MagicMock();image=MagicMock();image.add_local_file.return_value=image
        app.function.side_effect=lambda **kwargs:lambda fn:fn
        sdk=SimpleNamespace(App=MagicMock(return_value=app),Image=SimpleNamespace(from_id=MagicMock(return_value=image)),
                            Volume=SimpleNamespace(from_name=MagicMock(return_value='existing-volume')))
        source={f'replication/{name}':sha((ROOT/'replication'/name).read_bytes()) for name in
                ('continuation_admission.py','continuation_runtime.py','modal_continuation.py')}
        with tempfile.TemporaryDirectory() as tmp,patch.dict('sys.modules',{'modal':sdk}):
            manifest=Path(tmp)/'manifest.json';manifest.write_text('{}')
            returned,functions=build_deployment(tmp,manifest,source)
        self.assertIs(returned,app);self.assertEqual(set(functions),{14400})
        for call in app.function.call_args_list:
            settings=call.kwargs
            self.assertEqual(settings['cpu'],(4,4));self.assertEqual(settings['memory'],(131072,131072))
            self.assertEqual(settings['retries'],0);self.assertEqual(settings['max_containers'],6)
            self.assertEqual(settings['startup_timeout'],600)
            self.assertEqual(settings['timeout'],14400)
            self.assertEqual(settings['scaledown_window'],2);self.assertEqual(settings['secrets'],[])
        app.run.assert_not_called()
        for call in sdk.Volume.from_name.call_args_list:self.assertFalse(call.kwargs['create_if_missing'])
        for call in image.add_local_file.call_args_list:self.assertFalse(call.kwargs['copy'])

    def test_runtime_admission_checks_completed_bytes(self):
        from replication.protocol import inventory
        from replication.continuation_runtime import admit_and_archive
        from replication.continuation_admission import sha
        rows=[r for r in inventory() if r['calibration']=='codealpaca' and r['seed']==1005]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);artifact=root/'calibration.bin';artifact.write_bytes(b'frozen calibration')
            receipt={'identity':rows[0]['identity'],'status':'complete','artifacts':[
                {'path':str(artifact),'bytes':len(artifact.read_bytes()),'sha256':sha(artifact.read_bytes())}]}
            name=rows[0]['identity']+'.complete.json';raw=json.dumps(receipt).encode();(root/name).write_bytes(raw)
            group=classify(rows,{name:raw},'failed')
            manifest={'groups':{'codealpaca_1005':group},'provider_states':{'codealpaca_1005':{'state':'failed'}}}
            admit_and_archive(manifest,'codealpaca_1005',root,False)
            artifact.write_bytes(b'changed')
            with self.assertRaises(ValueError):admit_and_archive(manifest,'codealpaca_1005',root,False)


if __name__=='__main__':unittest.main()
