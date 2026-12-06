import copy
import hashlib
import json
import signal
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, patch

from replication.execution_spec import (EXECUTION_SPEC, pending_identities,
    remaining_execution_seconds, remaining_outer_seconds, compute_gpu_reservation,
    validate_frozen_scope, validate_execution_spec)
from replication.launch_continuation import validate_authorization, validate_revision, reserve_attempt
from replication.prepare_continuation import revise_manifest
from replication.modal_continuation import descendant_pids, terminate_process_tree
from replication.protocol import inventory


def frozen_manifest():
    groups = {}
    for key in ('codealpaca_1005','codealpaca_1006','tulu_math_1005','tulu_math_1006','mixture_1005','mixture_1006'):
        calibration, seed = key.rsplit('_',1)
        rows = [r for r in inventory() if r['calibration']==calibration and r['seed']==int(seed)]
        tasks = ('gsm8k','minerva_math500','mathqa') if key in ('codealpaca_1005','codealpaca_1006','tulu_math_1005') else ('humaneval','mbpp','gsm8k','minerva_math500','mathqa')
        missing = [r['identity'] for r in rows if r['kind']=='evaluation' and r['config']['pruning_strategy']=='least_frequency' and r['config']['eval_task'] in tasks]
        groups[key] = {'missing':missing,'completed':[{'identity':r['identity']} for r in rows if r['identity'] not in missing],
                       'interrupted':[{'identity':missing[0],'files':{}}]}
    return {'status':'frozen_pending_approval','groups':groups,'pending_evaluations':24,
            'provider_states':{key:{'state':'failed'} for key in groups},
            'original_ledger_sha256':'a'*64,'source_archive_sha256':'b'*64}


class ExecutionSpecTests(unittest.TestCase):
    def test_worker_entry_clock_is_independent_of_deployment_delay(self):
        self.assertEqual(remaining_execution_seconds(10_000,10_000),14280)
        self.assertEqual(remaining_execution_seconds(90_000,90_000),14280)
        self.assertEqual(remaining_execution_seconds(90_000,90_100),14180)
        self.assertEqual(remaining_outer_seconds(90_000,90_100),14240)

    def test_timeouts_leave_supervisor_cleanup_gap(self):
        self.assertEqual(remaining_outer_seconds(10,20)-remaining_execution_seconds(10,20),60)
        with self.assertRaises(ValueError):remaining_execution_seconds(20,10)

    def test_price_includes_all_deployed_time_and_resources(self):
        rates={'gpu_hour_cost_a100_80gb':'2.69','cpu_hour_cost':'.0473','mem_gib_hour_cost':'.008'}
        expected=Decimal('3.9032')*Decimal(6*(14400+600+2))/3600
        self.assertEqual(compute_gpu_reservation(rates,6),expected)
        with self.assertRaises(ValueError):compute_gpu_reservation(rates,7)
        modified=dict(EXECUTION_SPEC,startup_seconds=60)
        with self.assertRaises(ValueError):validate_execution_spec(modified)

    def test_full_scope_exact_complement_and_no_calibration(self):
        m=frozen_manifest();validate_frozen_scope(m)
        self.assertEqual(len(pending_identities(m)),24)
        self.assertEqual(sum(len(g['completed']) for g in m['groups'].values()),72)
        changed=copy.deepcopy(m);g=changed['groups']['codealpaca_1005']
        g['missing'][0],g['completed'][0]['identity']=g['completed'][0]['identity'],g['missing'][0]
        with self.assertRaises(ValueError):validate_frozen_scope(changed)

    def test_revision_keeps_frozen_evidence(self):
        m=frozen_manifest();raw=json.dumps(m).encode()
        proposal={'original_ledger_sha256':m['original_ledger_sha256'],'source_archive_sha256':m['source_archive_sha256'],
                  'execution_spec':dict(EXECUTION_SPEC)}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'parent.json';path.write_bytes(raw)
            revised=revise_manifest(raw,proposal,path)
            validate_revision(revised)
            self.assertEqual(path.read_bytes(),raw)
            self.assertEqual(revised['groups'],m['groups'])
            changed=copy.deepcopy(revised);changed['groups']['codealpaca_1005']['missing'].reverse()
            with self.assertRaises(ValueError):validate_revision(changed)

    def test_scoped_uncapped_authorization_does_not_fabricate_cap(self):
        m=frozen_manifest();auth={'mode':'uncapped_scoped','scope':'finish_remaining_24_frequency_evaluations',
                                 'manifest_sha256':'d'*64,'pending_identities':pending_identities(m),'approve_interrupted':True}
        self.assertEqual(validate_authorization(auth,'d'*64,m),auth)
        for field,value in [('manifest_sha256','e'*64),('pending_identities',[]),('approve_interrupted',False),('total_cap_usd','999999')]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate_authorization(dict(auth,**{field:value}),'d'*64,m)

    def test_ambiguous_submission_cannot_be_reserved_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'attempt.json'
            record={'status':'failed_or_ambiguous_do_not_repeat','submissions':{'codealpaca_1005':{'status':'submitting'}}}
            reserve_attempt(path,record)
            with self.assertRaises(FileExistsError):reserve_attempt(path,{'status':'reserved_before_submit'})
            self.assertEqual(json.loads(path.read_text()),record)

    def test_recovery_preserves_completed_receipts_and_exact_scope(self):
        m=frozen_manifest();raw=json.dumps(m).encode()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);parent=root/'parent.json';parent.write_bytes(raw)
            previous=root/'ledger.json';previous.write_text(json.dumps({'manifest_sha256':hashlib.sha256(raw).hexdigest()}))
            recovery=copy.deepcopy(m)
            recovery.update(parent_manifest_path=str(parent),parent_manifest_sha256=hashlib.sha256(raw).hexdigest(),
                            recovery_parent_ledger_path=str(previous),recovery_parent_ledger_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
                            prior_archive_verification={'verified':True})
            for group in recovery['groups'].values():group['interrupted']=[]
            validate_revision(recovery)
            validate_frozen_scope(recovery)
            changed=copy.deepcopy(recovery);changed['groups']['codealpaca_1005']['completed'][0]['receipt_sha256']='bad'
            with self.assertRaises(ValueError):validate_revision(changed)
            changed=copy.deepcopy(recovery);changed['prior_archive_verification']={}
            with self.assertRaises(ValueError):validate_revision(changed)

    def test_process_tree_finds_independent_worker_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for pid,parent in ((100,1),(101,100),(102,101),(200,1)):
                p=root/str(pid);p.mkdir();(p/'stat').write_text(f'{pid} (command with spaces) S {parent} 0 0')
            self.assertEqual(set(descendant_pids(100,root)),{100,101,102})

    def test_timeout_terminates_descendants_and_process_groups(self):
        process=MagicMock(pid=100)
        with patch('replication.modal_continuation.descendant_pids',return_value=[102,101,100]),patch('os.killpg') as groups,patch('os.kill') as pids:
            terminate_process_tree(process)
        for pid in (100,101,102):
            groups.assert_any_call(pid,signal.SIGTERM);groups.assert_any_call(pid,signal.SIGKILL)
            pids.assert_any_call(pid,signal.SIGTERM);pids.assert_any_call(pid,signal.SIGKILL)


if __name__=='__main__':unittest.main()
