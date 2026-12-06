import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace

from replication.continuation_admission import (classify, reconcile_recovery_group,
    verified_terminal_error, verify_recovery_archives)
from replication.prepare_continuation import verify_recovery_terminal_states


CAL = 'a'*64
EVAL = 'b'*64
ROWS = [{'identity':CAL,'kind':'calibration'},{'identity':EVAL,'kind':'evaluation'}]


def evidence():
    files = {CAL+'.complete.json':json.dumps({'identity':CAL,'status':'complete'}).encode(),
             EVAL+'.log':b'original log', EVAL+'.started.json':b'original claim'}
    parent = classify(ROWS, files, 'failed')
    item = parent['interrupted'][0]
    archive = {EVAL+'/archive_manifest.json':json.dumps(item,indent=2).encode(),
               **{EVAL+'/'+name:files[name] for name in item['files']}}
    return files, parent, archive


class RecoveryAdmissionTests(unittest.TestCase):
    def test_all_original_partials_archived_preserve_missing_and_completed(self):
        files,parent,archive=evidence()
        live={name:raw for name,raw in files.items() if not name.startswith(EVAL)}
        current, hashes=reconcile_recovery_group(ROWS,live,parent,archive,'failed')
        self.assertEqual(current['interrupted'],[])
        self.assertEqual(current['completed'],parent['completed'])
        self.assertEqual(current['missing'],parent['missing'])
        self.assertEqual(len(hashes),3)

    def test_canceled_before_archive_keeps_original_live_partials(self):
        files,parent,_=evidence()
        current, hashes=reconcile_recovery_group(ROWS,files,parent,{},'failed')
        self.assertEqual(current,parent);self.assertEqual(hashes,{})

    def test_interrupted_rename_retains_all_original_bytes(self):
        files,parent,archive=evidence()
        live={name:raw for name,raw in files.items() if name != EVAL+'.log'}
        archive.pop(EVAL+'/'+EVAL+'.started.json')
        current,_=reconcile_recovery_group(ROWS,live,parent,archive,'failed')
        self.assertEqual(set(current['interrupted'][0]['files']),{EVAL+'.started.json'})

    def test_missing_changed_or_extra_archive_rejected(self):
        files,parent,archive=evidence()
        live={CAL+'.complete.json':files[CAL+'.complete.json']}
        for mutation in ('missing','changed','extra','manifest'):
            damaged=dict(archive)
            if mutation=='missing':del damaged[EVAL+'/'+EVAL+'.log']
            if mutation=='changed':damaged[EVAL+'/'+EVAL+'.log']=b'changed'
            if mutation=='extra':damaged[EVAL+'/new.json']=b'new'
            if mutation=='manifest':damaged[EVAL+'/archive_manifest.json']=b'{}'
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                reconcile_recovery_group(ROWS,live,parent,damaged,'failed')

    def test_new_saved_answers_or_new_partial_rejected(self):
        files,parent,archive=evidence()
        live={CAL+'.complete.json':files[CAL+'.complete.json']}
        for name,raw in ((EVAL+'.samples.json',b'new answers'),(EVAL+'.log',b'new generated log')):
            with self.subTest(name=name),self.assertRaises(ValueError):
                reconcile_recovery_group(ROWS,dict(live,**{name:raw}),parent,archive,'failed')

    def test_new_completed_frontier_not_silently_regenerated(self):
        files,parent,archive=evidence()
        live={CAL+'.complete.json':files[CAL+'.complete.json'],
              EVAL+'.complete.json':json.dumps({'identity':EVAL,'status':'complete'}).encode()}
        with self.assertRaisesRegex(ValueError,'frontier'):
            reconcile_recovery_group(ROWS,live,parent,archive,'failed')

    def test_changed_completion_receipt_rejected(self):
        files,parent,archive=evidence()
        files[CAL+'.complete.json']=json.dumps({'identity':CAL,'status':'complete','changed':True}).encode()
        with self.assertRaisesRegex(ValueError,'frontier'):
            reconcile_recovery_group(ROWS,files,parent,archive,'failed')

    def test_only_matching_explicit_cancellation_accepted(self):
        RemoteError=type('RemoteError',(Exception,),{})
        error=RemoteError('Function call was cancelled by user or a failure.')
        record={'workers':{'key':{'call_id':'fc-exact','state':'cancellation_requested'}}}
        self.assertTrue(verified_terminal_error(error,'fc-exact',record))
        self.assertFalse(verified_terminal_error(error,'fc-other',record))
        self.assertFalse(verified_terminal_error(error,'fc-exact',{}))
        self.assertFalse(verified_terminal_error(RemoteError('network failed'),'fc-exact',record))
        self.assertFalse(verified_terminal_error(TimeoutError(),'fc-exact',record))
        self.assertFalse(verified_terminal_error(ConnectionError(),'fc-exact',record))
        self.assertTrue(verified_terminal_error(subprocess.CalledProcessError(1,['worker']),'fc-exact'))

    def test_runtime_rechecks_archived_bytes_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);prefix='preserved_attempts/continuation_02';name=EVAL+'/old.log'
            path=root/prefix/name;path.parent.mkdir(parents=True);path.write_bytes(b'old')
            manifest={'prior_archive_verification':{'key':{'prefix':prefix,'files':{name:hashlib.sha256(b'old').hexdigest()}}}}
            verify_recovery_archives(root,manifest,'key')
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):verify_recovery_archives(root,manifest,'key')
            manifest['prior_archive_verification']['key']['prefix']='../outside'
            with self.assertRaisesRegex(ValueError,'Unsafe'):verify_recovery_archives(root,manifest,'key')

    def test_launch_rechecks_exact_call_and_cancellation_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ledger=root/'ledger.json';cancel=root/'cancel.json'
            ledger.write_text(json.dumps({'submissions':{'key':{'call_id':'fc-exact'}}}))
            cancel.write_text(json.dumps({'workers':{'key':{'call_id':'fc-exact','state':'cancellation_requested'}}}))
            manifest={'recovery_parent_ledger_path':str(ledger),'recovery_parent_ledger_sha256':hashlib.sha256(ledger.read_bytes()).hexdigest(),
                      'cancellation_record_path':str(cancel),'cancellation_record_sha256':hashlib.sha256(cancel.read_bytes()).hexdigest(),
                      'provider_states':{'key':{'call_id':'fc-exact','state':'failed'}}}
            error=type('RemoteError',(Exception,),{})('Function call was cancelled by user or a failure.')
            call=Mock();call.get.side_effect=error
            sdk=SimpleNamespace(FunctionCall=SimpleNamespace(from_id=Mock(return_value=call)))
            with patch.dict('sys.modules',{'modal':sdk}):
                self.assertTrue(verify_recovery_terminal_states(manifest))
                sdk.FunctionCall.from_id.assert_called_once_with('fc-exact')
                call.get.side_effect=TimeoutError()
                with self.assertRaisesRegex(ValueError,'terminal'):verify_recovery_terminal_states(manifest)
                cancel.write_text('{}')
                with self.assertRaisesRegex(ValueError,'Cancellation'):verify_recovery_terminal_states(manifest)

    def test_parallel_reads_bounded_and_all_results_collected(self):
        import threading
        import time
        from replication.prepare_continuation import read_volume_files
        lock=threading.Lock();counts={'active':0,'peak':0};visited=[]
        def read(path):
            with lock:
                counts['active']+=1
                counts['peak']=max(counts['peak'],counts['active'])
            time.sleep(.01)
            with lock:
                counts['active']-=1;visited.append(path)
            return [path.encode()]
        paths=[str(i) for i in range(15)]
        result=read_volume_files(SimpleNamespace(read_file=read),paths)
        self.assertEqual(result,{path:path.encode() for path in paths})
        self.assertEqual(set(visited),set(paths))
        self.assertGreater(counts['peak'],1);self.assertLessEqual(counts['peak'],6)

    def test_failed_read_does_not_hide_other_results(self):
        from replication.prepare_continuation import read_volume_files
        visited=[]
        def read(path):
            visited.append(path)
            if path=='bad':raise OSError('remote failure')
            return [path.encode()]
        paths=['first','bad','last']
        with self.assertRaisesRegex(RuntimeError,'Snapshot read failed: bad'):
            read_volume_files(SimpleNamespace(read_file=read),paths)
        self.assertEqual(set(visited),set(paths))
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            read_volume_files(SimpleNamespace(read_file=read),['same','same'])

    def test_volume_listing_is_direct_and_never_flattens_archived_names(self):
        from replication.prepare_continuation import direct_volume_file_names
        prefix='run/receipts/'
        sdk=SimpleNamespace(iterdir=Mock(return_value=[
            SimpleNamespace(path='run/receipts/complete.json',type=1),
            SimpleNamespace(path='run/receipts/preserved_attempts',type=2),
            SimpleNamespace(path='run/receipts/preserved_attempts/old/missing.log',type=1),
            SimpleNamespace(path='run/receipts/untrusted-link',type=3)]))
        self.assertEqual(direct_volume_file_names(sdk,prefix),{'complete.json'})
        sdk.iterdir.assert_called_once_with(prefix,recursive=False)
        sdk.iterdir.reset_mock()
        sdk.iterdir.return_value=[SimpleNamespace(path='run/receipts/preserved_attempts/old/missing.log',type=1)]
        folder='run/receipts/preserved_attempts/old'
        self.assertEqual(direct_volume_file_names(sdk,folder),{'missing.log'})
        sdk.iterdir.assert_called_once_with(folder,recursive=False)


if __name__=='__main__':unittest.main()
