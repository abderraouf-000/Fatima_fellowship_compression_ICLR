import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from replication import ratio25_results as r
from replication.ratio25_protocol import inventory,PHASE,receipt_root,group_root,calibration_refs
from replication import ratio25_launch_grader as g


class Volume:
    def __init__(self,files):self.files=files;self.reads=[]
    def read_file(self,name):
        self.reads.append(name)
        if name not in self.files:raise FileNotFoundError(name)
        yield self.files[name]
    def listdir(self,name,recursive=False):
        if name not in self.files:raise FileNotFoundError(name)
        return [SimpleNamespace(path=name,type=1,size=len(self.files[name]))]


def fixture(row):
    identity=row['identity'];task=row['config']['eval_task'];count=r.TASK_SETTINGS[task]['count']
    filters=['strict-match','flexible-extract'] if task=='gsm8k' else (['create_test'] if task=='humaneval' else ['none'])
    metrics=[metric for _,name,metric in r.METRIC_COLUMNS if name==task]
    samples=[]
    for name in filters:
        for doc_id in range(count):
            item={'doc_id':doc_id,'filter':name,'doc':{'test':'frozen original fixture'},'filtered_resps':['saved fixture; never executed']}
            for metric in metrics:
                if ',' in metric and metric.split(',',1)[1]==name:item[metric.split(',',1)[0]]=doc_id%2
            samples.append(item)
    saved={'replication_original_configs':{task:copy.deepcopy(r.TASK_SETTINGS[task]['config'])},'n-samples':{task:{'effective':count}},'samples':{task:samples},'results':{task:{metric:sum(i%2 for i in range(count))/count for metric in metrics}}}
    mask={'identity':identity,'pruning_ratio':.25,'layers':{str(i):list(range(32)) for i in range(48)}}
    ref=calibration_refs()[f"{row['calibration']}_{row['seed']}"]
    verification={'status':'complete_verified','calibration_identity':row['calibration_identity'],'calibration_receipt_sha256':row['calibration_receipt_sha256'],'calibration_artifacts_sha256':row['calibration_artifacts_sha256'],'file_states':[{'path':a['path'],'bytes':a['bytes']} for a in ref['artifacts']]}
    verification_raw=r.json_bytes(verification);files={}
    artifacts=[]
    for suffix,value in [('samples',saved),('masks',mask)]:
        path=str(receipt_root(row['calibration'],row['seed'])/(identity+'.'+suffix+'.json'));raw=r.json_bytes(value)
        artifacts.append({'path':path,'bytes':len(raw),'sha256':r.sha(raw)});files[path.removeprefix('/outputs/')]=raw
    receipt={'identity':identity,'status':'complete','phase':PHASE,'pruning_ratio':.25,'calibration_identity':row['calibration_identity'],'calibration_receipt_sha256':row['calibration_receipt_sha256'],'calibration_verification_sha256':r.sha(verification_raw),'artifacts':artifacts}
    files[str(receipt_root(row['calibration'],row['seed'])/(identity+'.complete.json')).removeprefix('/outputs/')]=r.json_bytes(receipt)
    files[str(group_root(row['calibration'],row['seed'])/'calibration_verification.json').removeprefix('/outputs/')]=verification_raw
    return files,receipt,saved,mask


class Ratio25RecoveryTests(unittest.TestCase):
    def setUp(self):self.row=next(row for row in inventory() if row['config']['eval_task']=='minerva_math500')

    def test_exact_recovery_and_verified_skip(self):
        files,receipt,_,_=fixture(self.row);volume=Volume(files)
        with tempfile.TemporaryDirectory() as tmp,patch.object(r,'inventory',return_value=[self.row]):
            evidence=Path(tmp)
            self.assertEqual(r.recover(volume,evidence),[self.row['identity']])
            before=len(volume.reads);r.recover(volume,evidence)
            self.assertEqual(len(volume.reads),before)
            r.validate_local(self.row,evidence)
            ledger=json.loads((evidence/'egress.json').read_bytes())
            self.assertGreater(ledger['reserved_bytes'],0)

    def test_wrong_ratio_or_old_namespace_is_rejected(self):
        _,receipt,_,mask=fixture(self.row)
        changed=copy.deepcopy(receipt);changed['pruning_ratio']=.5
        with self.assertRaises(ValueError):r.validate_receipt(changed,self.row)
        changed=copy.deepcopy(receipt);changed['artifacts'][0]['path']=changed['artifacts'][0]['path'].replace('qwen-two-seed-25-20261207','qwen-two-seed-20261206')
        with self.assertRaises(ValueError):r.validate_receipt(changed,self.row)
        mask['layers']['0']=list(range(64))
        with self.assertRaises(ValueError):r.validate_layers(mask,self.row['identity'])

    def test_existing_corrupt_artifact_is_preserved_and_fails(self):
        files,receipt,_,_=fixture(self.row);volume=Volume(files)
        with tempfile.TemporaryDirectory() as tmp,patch.object(r,'inventory',return_value=[self.row]):
            evidence=Path(tmp);folder=evidence/'recovered'/self.row['identity'];folder.mkdir(parents=True)
            target=folder/(self.row['identity']+'.samples.json');target.write_bytes(b'old file must survive')
            with self.assertRaises(ValueError):r.recover(volume,evidence)
            self.assertEqual(target.read_bytes(),b'old file must survive')
            self.assertFalse((folder/'verified.json').exists())

    def test_changed_calibration_verification_fails(self):
        files,receipt,_,_=fixture(self.row);name=str(group_root(self.row['calibration'],self.row['seed'])/'calibration_verification.json').removeprefix('/outputs/')
        files[name]+=b' '
        with tempfile.TemporaryDirectory() as tmp,patch.object(r,'inventory',return_value=[self.row]):
            with self.assertRaises(ValueError):r.recover(Volume(files),Path(tmp))

    def test_egress_is_reserved_before_read_and_never_refunded_on_failure(self):
        class LostRead(Volume):
            def read_file(self,name):
                self.reads.append(name)
                raise ConnectionError('payload request failed')
        volume=LostRead({'existing':b'x','too-large':b'x'})
        with tempfile.TemporaryDirectory() as tmp:
            reader=r.BoundedReader(volume,Path(tmp))
            with self.assertRaises(ConnectionError):reader.read('existing',1024)
            self.assertEqual(json.loads((Path(tmp)/'egress.json').read_bytes())['reserved_bytes'],1024*5)
            with self.assertRaises(ValueError):reader.read('too-large',r.EGRESS_LIMIT_BYTES)
            self.assertEqual(volume.reads,['existing'])

    def test_oversized_or_nonregular_remote_metadata_prevents_payload_read(self):
        volume=Volume({'big':b'123'})
        with tempfile.TemporaryDirectory() as tmp:
            reader=r.BoundedReader(volume,Path(tmp))
            with self.assertRaises(ValueError):reader.read('big',2)
            with patch.object(volume,'listdir',return_value=[SimpleNamespace(path='big',type=3,size=1)]):
                with self.assertRaises(ValueError):reader.read('big',2)
            self.assertEqual(volume.reads,[])

    def test_progress_checks_actual_execution_before_first_answer(self):
        row=self.row;key=f"{row['calibration']}_{row['seed']}";ledger={'phase':PHASE,'manifest_sha256':'c'*64,
            'submissions':{key:{'call_id':'call-fixture'}}}
        execution={'phase':PHASE,'group':key,'status':'running','manifest_sha256':'c'*64,
            'provider_execution_seconds':43200,'entered_at':123}
        files={PHASE+'/executions/'+key+'.json':r.json_bytes(execution)}
        class Call:
            def get(self,timeout):raise TimeoutError()
        fake=SimpleNamespace(FunctionCall=SimpleNamespace(from_id=lambda _:Call()))
        with tempfile.TemporaryDirectory() as tmp,patch.dict('sys.modules',{'modal':fake}):
            evidence=Path(tmp);(evidence/'launch.json').write_bytes(r.json_bytes(ledger))
            result=r.check(Volume(files),evidence)
            self.assertEqual(result['workers'][key]['execution']['status'],'running')
            self.assertEqual(result['workers'][key]['completed_operations'],0)
            execution['group']='foreign';files[PHASE+'/executions/'+key+'.json']=r.json_bytes(execution)
            with self.assertRaises(ValueError):r.check(Volume(files),evidence)

    def test_remote_stream_cannot_exceed_declared_artifact_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):r.BoundedReader(Volume({'x':b'123'}),Path(tmp)).read('x',2)

    def test_duplicate_questions_or_changed_task_protocol_fail(self):
        _,_,saved,_=fixture(self.row)
        changed=copy.deepcopy(saved);changed['samples']['minerva_math500'][-1]['doc_id']=0
        with self.assertRaises(ValueError):r.validate_saved(changed,'minerva_math500')
        changed=copy.deepcopy(saved);changed['replication_original_configs']['minerva_math500']['num_fewshot']=0
        with self.assertRaises(ValueError):r.validate_saved(changed,'minerva_math500')

    def test_non_coding_aggregation_and_missing_are_distinct(self):
        files,_,_,_=fixture(self.row)
        other=next(row for row in inventory() if row['config']['eval_task']=='mathqa')
        with tempfile.TemporaryDirectory() as tmp,patch.object(r,'inventory',return_value=[self.row,other]):
            evidence=Path(tmp);r.recover(Volume(files),evidence)
            report=r.report(evidence)
            self.assertEqual(report['graded'],1)
            self.assertEqual(report['results'][0]['metrics']['math_verify,none'],.5)
            self.assertEqual(report['results'][1]['status'],'not_recovered')
            self.assertIsNone(report['results'][1]['metrics'])

    def test_coding_bundle_binds_saved_text_and_original_tests(self):
        row=next(row for row in inventory() if row['config']['eval_task']=='humaneval');files,_,_,_=fixture(row)
        with tempfile.TemporaryDirectory() as tmp,patch.object(r,'inventory',return_value=[row]):
            evidence=Path(tmp);r.recover(Volume(files),evidence)
            bundle=r.build_coding_bundle(row['identity'],evidence)
            data=json.loads(bundle.read_bytes());data['samples'][0]['filtered_resps']=['changed code']
            bundle.write_bytes(r.json_bytes(data))
            with self.assertRaises(ValueError):r.build_coding_bundle(row['identity'],evidence)

    def test_incomplete_report_never_publishes_final_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence=Path(tmp);target=evidence/'final'
            with patch.object(r,'report',return_value={'graded':89,'coding_graded':36,'results':[]}):
                with self.assertRaises(ValueError):r.finalize(target,evidence)
            self.assertFalse(target.exists())

    def test_mask_values_must_be_unique_valid_and_complete(self):
        _,_,_,mask=fixture(self.row)
        for invalid in ([0]*32,list(range(31)),list(range(31))+[128]):
            changed=copy.deepcopy(mask);changed['layers']['0']=invalid
            with self.assertRaises(ValueError):r.validate_layers(changed,self.row['identity'])

    def test_full_ninety_evaluation_consolidation_from_saved_fixtures(self):
        # Full official split sizes and every identity; fixture strings are never
        # evaluated. This exercises the real recovery, bundle and report paths.
        rows=inventory();files={}
        for row in rows:files.update(fixture(row)[0])
        with tempfile.TemporaryDirectory() as tmp:
            evidence=Path(tmp);preflight=r.json_bytes({'status':'passed'})
            (evidence/'preflight.json').write_bytes(preflight)
            ledger={'phase':PHASE,'approved_cap_usd':'300','grading_hold_usd':'9.36',
                    'pushed_commit':'a'*40,'preflight_sha256':r.sha(preflight),
                    'manifest_sha256':'c'*64,
                    'source':{name:r.sha((r.ROOT/name).read_bytes()) for name in g.GRADER_SOURCES}}
            (evidence/'launch.json').write_bytes(r.json_bytes(ledger))
            self.assertEqual(len(r.recover(Volume(files),evidence)),90)
            for row in rows:
                task=row['config']['eval_task']
                if task not in ('humaneval','mbpp'):continue
                identity=row['identity'];bundle=r.build_coding_bundle(identity,evidence)
                count=r.TASK_SETTINGS[task]['count'];metric='pass@1' if task=='humaneval' else 'pass_at_1'
                grade={'identity':identity,'bundle_sha256':r.sha(bundle.read_bytes()),
                       'metrics':{metric:sum(i%2 for i in range(count))/count},
                       'samples':[{'doc_id':i,'metrics':{metric:i%2}} for i in range(count)]}
                attempt={'phase':PHASE,'identity':identity,'status':'completed','exit_code':0,
                         'bundle_sha256':grade['bundle_sha256'],'cache_sha256':g.CACHE_SHA,
                         'grader_source_sha256':ledger['source']['replication/grade_saved.py'],
                         'pushed_commit':ledger['pushed_commit'],'network':False,'secrets':False,'volumes':False,'gpu':False,
                         'reserved_usd':'0.26','seconds':3600,'cpu':[1,1],'memory_mib':[4096,4096],
                         'automatic_retries':0,'sandbox_id':'fixture-'+identity}
                r.write_once(evidence/'graders'/(identity+'.json'),r.json_bytes(attempt))
                r.write_once(evidence/'graders'/(identity+'.results.json'),r.json_bytes(grade))
            groups={f"{row['calibration']}_{row['seed']}" for row in rows}
            (evidence/'latest_progress.json').write_bytes(r.json_bytes({'phase':PHASE,'workers':{
                key:{'function_state':'complete','completed_operations':15,'execution':{
                    'phase':PHASE,'group':key,'status':'generation_complete','manifest_sha256':'c'*64,
                    'provider_execution_seconds':43200}} for key in groups}}))
            output=r.finalize(evidence/'final',evidence)
            self.assertEqual(output['evaluations'],90);self.assertEqual(output['coding_grades'],36)
            value=json.loads((evidence/'final/final_results.json').read_bytes())
            self.assertEqual(len(value['configuration_table_percent']),18)
            self.assertEqual({x['Pruning (%)'] for x in value['configuration_table_percent']},{25})
            self.assertEqual({x['dropped_experts_per_layer'] for x in value['mask_consistency']},{32})
            with self.assertRaises(FileExistsError):r.finalize(evidence/'final',evidence)


if __name__=='__main__':unittest.main()
