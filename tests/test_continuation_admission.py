import json
import tempfile
import unittest
from pathlib import Path
from replication.continuation_admission import classify, archive_interrupted, quote

ROWS = [{'identity':'a'*64, 'kind':'calibration'}, {'identity':'b'*64, 'kind':'evaluation'}]

def base():
    return {'a'*64+'.complete.json':json.dumps({'identity':'a'*64,'status':'complete'}).encode()}


class ContinuationAdmissionTests(unittest.TestCase):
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
               'volume_storage_gib_month_cost':'.09','egress_gib_cost':'.04'}
        old={'preparation_reserved_usd':'9.75','pricing':{'compute_ceiling_usd':'144.4184'},'approved_cap_usd':'230'}
        p=quote(rates,old,'13.95',12)
        self.assertFalse(p['within_original_cap']);self.assertFalse(p['original_ledger_modified'])
        self.assertLess(float(p['total_envelope_usd']),250)


if __name__=='__main__':unittest.main()
