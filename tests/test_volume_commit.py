"""Real subprocess/socket checks; the child has no site packages or Modal SDK."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from replication.volume_commit import VolumeCommitBridge, SOCKET_ENV, TOKEN_ENV


ROOT=Path(__file__).resolve().parents[1]


class VolumeCommitTests(unittest.TestCase):
    def child(self, bridge, body, timeout=10, extra_env=None):
        # Isolated + no-site Python prevents this test's SDK installation from
        # masking a child runtime dependency. Only our stdlib bridge is imported.
        code=('import sys; sys.path.insert(0, '+repr(str(ROOT))+'); '
              'import importlib.util; assert importlib.util.find_spec("modal") is None; '
              'from replication.volume_commit import commit_volume; '+body)
        return subprocess.run([sys.executable,'-I','-S','-c',code],
                              env={**os.environ,**bridge.environment,**(extra_env or {})},
                              capture_output=True,text=True,timeout=timeout)

    def test_sdk_free_child_receives_ack_only_after_parent_commits(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'batch.json'; durable=Path(tmp)/'committed.json'
            def commit():
                durable.write_bytes(source.read_bytes())
            with VolumeCommitBridge(commit) as bridge:
                result=self.child(bridge,
                    'from pathlib import Path; '
                    f'Path({str(source)!r}).write_text("saved batch"); '
                    'commit_volume(); '
                    f'assert Path({str(durable)!r}).read_text()=="saved batch"; print("acknowledged")')
                self.assertEqual(result.returncode,0,result.stderr)
                self.assertIn('acknowledged',result.stdout)
                self.assertEqual(os.stat(bridge.path).st_mode & 0o777,0o600)

    def test_parent_commit_failure_fails_child_without_success_ack(self):
        def fail():raise OSError('private provider diagnostic')
        with VolumeCommitBridge(fail) as bridge:
            result=self.child(bridge,'commit_volume(); print("false success")')
        self.assertNotEqual(result.returncode,0)
        self.assertIn('Parent volume commit failed: OSError',result.stderr)
        self.assertNotIn('private provider diagnostic',result.stderr)
        self.assertNotIn('false success',result.stdout)

    def test_invalid_token_cannot_commit(self):
        calls=[]
        with VolumeCommitBridge(lambda:calls.append(1)) as bridge:
            result=self.child(bridge,'commit_volume()',extra_env={TOKEN_ENV:'invalid'})
        self.assertNotEqual(result.returncode,0)
        self.assertEqual(calls,[])

    def test_missing_bridge_configuration_fails_closed(self):
        with VolumeCommitBridge(lambda:None) as bridge:
            result=self.child(bridge,'commit_volume()',extra_env={SOCKET_ENV:''})
        self.assertNotEqual(result.returncode,0)
        self.assertIn('not configured',result.stderr)

    def test_unavailable_parent_fails_closed(self):
        with VolumeCommitBridge(lambda:None) as bridge:
            result=self.child(bridge,'commit_volume()',extra_env={SOCKET_ENV:'/tmp/no-such-qwen-commit.sock'})
        self.assertNotEqual(result.returncode,0)

    def test_slow_commit_times_out_without_claiming_durability(self):
        entered=threading.Event();release=threading.Event()
        def commit():entered.set();release.wait(5)
        with VolumeCommitBridge(commit) as bridge:
            try:
                result=self.child(bridge,'commit_volume(timeout=0.1); print("false success")')
                self.assertTrue(entered.is_set())
                self.assertNotEqual(result.returncode,0)
                self.assertNotIn('false success',result.stdout)
            finally:release.set()

    def test_parent_periodic_and_child_commits_are_serialized(self):
        active=0;maximum=0;calls=0;lock=threading.Lock()
        def commit():
            nonlocal active,maximum,calls
            with lock:active+=1;maximum=max(maximum,active)
            time.sleep(.06)
            with lock:active-=1;calls+=1
        with VolumeCommitBridge(commit) as bridge:
            periodic=threading.Thread(target=lambda:[bridge.commit() for _ in range(3)])
            periodic.start()
            result=self.child(bridge,'commit_volume(); commit_volume()')
            periodic.join()
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(maximum,1)
        self.assertEqual(calls,5)

    def test_real_module_self_test_with_no_site_packages(self):
        calls=[]
        with VolumeCommitBridge(lambda:calls.append(1)) as bridge:
            code=('import sys,runpy; sys.path.insert(0,'+repr(str(ROOT))+'); '
                  'sys.argv=["volume_commit", "--self-test"]; '
                  'runpy.run_module("replication.volume_commit",run_name="__main__")')
            result=subprocess.run([sys.executable,'-I','-S','-c',code],
                env={**os.environ,**bridge.environment},capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stderr)
        record=json.loads(result.stdout.split('QWEN_VOLUME_COMMIT_BRIDGE_READY=')[1])
        self.assertEqual(record,{'committed':True,'child_modal_available':False})
        self.assertEqual(calls,[1])

    def test_close_removes_private_socket(self):
        bridge=VolumeCommitBridge(lambda:None); path=Path(bridge.path)
        self.assertTrue(path.exists());bridge.close();self.assertFalse(path.exists())


if __name__=='__main__':unittest.main()
