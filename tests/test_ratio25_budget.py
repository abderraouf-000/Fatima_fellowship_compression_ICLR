import builtins
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from replication.ratio25_modal import SPEC, pricing, remaining
from replication.ratio25_launch import reserve
from replication.ratio25_quota import install


class Ratio25BudgetTests(unittest.TestCase):
    def rates(self):
        return dict(gpu_hour_cost_a100_80gb='2.69',cpu_hour_cost='.0473',mem_gib_hour_cost='.008',
                    cpu_hour_cost_sandbox='.1419',mem_gib_hour_cost_sandbox='.024',
                    volume_storage_gib_month_cost='.09',egress_gib_cost='.04')

    def test_entire_attempt_fits_cap_and_includes_startup_and_cpu(self):
        q=pricing(self.rates())
        expected=Decimal('3.9032')*Decimal(6*(43200+600+2))/3600+Decimal('9.36')+5
        self.assertEqual(Decimal(q['reserved_usd']),expected)
        self.assertLess(expected,300)
        self.assertEqual(SPEC['retries'],0)

    def test_rate_increase_fails_closed(self):
        for key,value in [('gpu_hour_cost_a100_80gb','3'),('cpu_hour_cost_sandbox','1'),('egress_gib_cost','1')]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                pricing(dict(self.rates(),**{key:value}))

    def test_deadline_starts_at_function_entry(self):
        self.assertEqual(remaining(123456,123456),43200-120)
        self.assertEqual(remaining(123456,123516),43200-180)
        self.assertEqual(remaining(123456,123516,False),43200-120)
        with self.assertRaises(ValueError):remaining(100,99)

    def test_exclusive_reservation_prevents_duplicate_or_ambiguous_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'launch.json'
            reserve(p,{'status':'reserved_before_submit'})
            with self.assertRaises(FileExistsError):reserve(p,{'status':'retry'})
            self.assertEqual(json.loads(p.read_text())['status'],'reserved_before_submit')

    def test_quota_checks_before_write_and_leaves_old_files_untouched(self):
        with tempfile.TemporaryDirectory() as folder:
            original_builtin,original_io=builtins.open,io.open
            original_replace,original_rename=os.replace,os.rename
            original_dump=json.dump
            group=Path(folder)/'new';old=Path(folder)/'old.json';old.write_text('original')
            try:
                q=install(group,10)
                (group/'a').write_bytes(b'123456')
                with self.assertRaises(RuntimeError):(group/'b').write_bytes(b'12345')
                self.assertEqual(q.used(),6)
                with (group/'a').open('ab') as f:f.write(b'7890')
                with (group/'a').open('ab') as f:
                    with self.assertRaises(RuntimeError):f.write(b'1')
                self.assertEqual((group/'a').read_bytes(),b'1234567890')
                self.assertEqual(old.read_text(),'original')
            finally:
                builtins.open,io.open=original_builtin,original_io
                os.replace,os.rename=original_replace,original_rename
                json.dump=original_dump

    def test_text_quota_counts_utf8_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            original_builtin,original_io=builtins.open,io.open
            original_replace,original_rename=os.replace,os.rename
            original_dump=json.dump
            try:
                q=install(folder,4)
                Path(folder,'text').write_text('éé',encoding='utf-8')
                self.assertEqual(q.used(),4)
                with Path(folder,'text').open('a',encoding='utf-8') as f:
                    with self.assertRaises(RuntimeError):f.write('a')
            finally:
                builtins.open,io.open=original_builtin,original_io
                os.replace,os.rename=original_replace,original_rename
                json.dump=original_dump

    def test_checkpoint_fdopen_path_cannot_bypass_quota(self):
        import os
        with tempfile.TemporaryDirectory() as folder:
            original_builtin,original_io=builtins.open,io.open
            original_replace,original_rename=os.replace,os.rename
            original_dump=json.dump
            try:
                q=install(folder,4)
                fd,path=tempfile.mkstemp(dir=folder)
                with os.fdopen(fd,'wb') as f:
                    f.write(b'1234')
                    with self.assertRaises(RuntimeError):f.write(b'5')
                self.assertEqual(q.used(),4)
            finally:
                builtins.open,io.open=original_builtin,original_io
                os.replace,os.rename=original_replace,original_rename
                json.dump=original_dump

    def test_json_dump_is_identical_and_scans_once(self):
        value={'text':'é' * 50,'samples':[{'answer':'fixture','n':i} for i in range(100)]}
        options=dict(indent=4,ensure_ascii=False,sort_keys=True,default=str)
        expected=json.dumps(value,**options).encode('utf-8')
        with tempfile.TemporaryDirectory() as folder:
            originals=(builtins.open,io.open,os.replace,os.rename,json.dump)
            try:
                quota=install(folder,len(expected))
                with patch.object(quota,'used',wraps=quota.used) as scans:
                    with Path(folder,'result.json').open('w',encoding='utf-8') as handle:
                        json.dump(value,handle,**options)
                self.assertEqual(scans.call_count,1)
                self.assertEqual(Path(folder,'result.json').read_bytes(),expected)
                self.assertEqual(quota.used(),len(expected))
            finally:
                builtins.open,io.open,os.replace,os.rename,json.dump=originals

    def subprocess_writers(self,folder,limit,mode):
        code='''
import json,os,sys,tempfile,time
from pathlib import Path
from replication.ratio25_quota import install
root=Path(sys.argv[1]);limit=int(sys.argv[2]);mode=sys.argv[3];label=sys.argv[4]
quota=install(root,limit);writes=rejected=0
for i in range(100):
    try:
        if mode=='atomic':
            fd,temporary=tempfile.mkstemp(prefix=label+'-',dir=root)
            with os.fdopen(fd,'wb') as handle:handle.write(b'x'*256)
            os.replace(temporary,root/(label+'.json'))
        else:
            with (root/(label+'.log')).open('ab') as handle:handle.write(b'x'*128)
        writes+=1
    except RuntimeError:
        rejected+=1
    time.sleep(.0005)
print(json.dumps({'writes':writes,'rejected':rejected,'used':quota.used()}))
'''
        children=[subprocess.Popen([sys.executable,'-c',code,folder,str(limit),mode,label],
                    cwd=Path(__file__).resolve().parents[1],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                  for label in ('first','second')]
        values=[]
        try:
            for child in children:
                stdout,stderr=child.communicate(timeout=15)
                self.assertEqual(child.returncode,0,stderr)
                values.append(json.loads(stdout))
        finally:
            for child in children:
                if child.poll() is None:child.kill();child.wait()
        return values

    def test_two_process_atomic_publication_does_not_break_quota_scans(self):
        with tempfile.TemporaryDirectory() as folder:
            values=self.subprocess_writers(folder,4096,'atomic')
            self.assertEqual([v['writes'] for v in values],[100,100])
            self.assertEqual([v['rejected'] for v in values],[0,0])
            self.assertEqual(sum(p.stat().st_size for p in Path(folder).iterdir()),512)

    def test_two_process_writers_cannot_overrun_shared_quota(self):
        with tempfile.TemporaryDirectory() as folder:
            values=self.subprocess_writers(folder,4096,'append')
            self.assertEqual(sum(v['writes'] for v in values)*128,4096)
            self.assertGreater(sum(v['rejected'] for v in values),0)
            self.assertEqual(sum(p.stat().st_size for p in Path(folder).iterdir()),4096)


if __name__=='__main__':unittest.main()
