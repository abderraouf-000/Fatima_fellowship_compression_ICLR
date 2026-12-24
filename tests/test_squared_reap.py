"""Local algebra, inventory, archive bindings and guard tests. No model or cloud."""
from decimal import Decimal
import json
import os
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import patch

from replication import squared_reap as sq
from replication.squared_preflight import preflight, EVIDENCE, AUDIT
from replication.squared_worker import check_applied, check_worker, run
from replication.protocol import inventory as old, digest
from replication.ratio25_protocol import inventory as quarter
from src.adapters.CompressionConfig import CompressionConfig


class SquaredReapTests(TestCase):
    def test_matched_inventory(self):
        rows = sq.inventory()
        expected = {(s,r,t) for s in (1005,1006) for r in (.25,.50)
                    for t in ('humaneval','mbpp')}
        self.assertEqual({(r['seed'],r['pruning_ratio'],r['config']['eval_task']) for r in rows},expected)
        self.assertEqual(len(rows),8)
        self.assertEqual(len({r['identity'] for r in rows}),8)
        self.assertEqual(len({r['calibration_identity'] for r in rows}),2)
        self.assertEqual(len({r['mask_sha256'] for r in rows}),4)
        self.assertEqual(len({r['config']['output_dir'] for r in rows}),8)
        history = old()+quarter()
        self.assertFalse({r['identity'] for r in history} & {r['identity'] for r in rows})
        for row in rows:
            cfg = CompressionConfig(**row['config'])
            self.assertEqual(cfg.pruning_strategy,'reap_squared')
            self.assertIsNone(cfg.eval_size_limit)
            self.assertFalse(cfg.calibrate or cfg.subspace_explainability_calculation)
            self.assertEqual(row['identity'],digest({k:v for k,v in row.items() if k!='identity'}))
            matches = [r for r in history if r['seed']==row['seed'] and r['calibration']=='codealpaca'
                       and r['config']['compression_ratio']==row['pruning_ratio']
                       and r['config']['eval_task']==cfg.eval_task and r['config']['pruning_strategy']=='reap_score'
                       and r['kind']=='evaluation']
            self.assertEqual(len(matches),1)
            self.assertEqual({k for k,v in matches[0]['config'].items() if v!=row['config'][k]},
                             {'output_dir','pruning_strategy'})

    def test_mask_rejects_wrong_experts_even_if_size_matches(self):
        for row in sq.inventory():
            k=row['drop_count']
            layers={str(i):list(range(k)) for i in range(48)}
            with self.assertRaises(ValueError):
                sq.verify_masks(row,layers)
            bk = dict(row, mask_sha256=digest(layers))
            sq.verify_masks(bk,layers)
            layers['3'][2]=127
            with self.assertRaises(ValueError):
                sq.verify_masks(bk,layers)

    def test_router_is_pristine_and_applied(self):
        for k in (32,64):
            gate=Obj()
            adapter=Obj(model=Obj(model=Obj(layers=[Obj(mlp=Obj(gate=gate))])))
            def replace(model, experts, layer):
                gate._drop_mask=Obj(nonzero=lambda:Obj(flatten=lambda:Obj(tolist=lambda:sorted(experts))))
                return gate
            self.assertEqual(check_applied(adapter,set(range(k)),0,replace,k)[1],list(range(k)))
            with self.assertRaises(ValueError):
                check_applied(adapter,set(range(k)),0,replace,k)

    def test_bounded_proposal(self):
        rates = dict(gpu_hour_cost_a100_80gb='2.69',cpu_hour_cost='.04730',
            mem_gib_hour_cost='.008',cpu_hour_cost_sandbox='.1419',mem_gib_hour_cost_sandbox='.024',
            volume_storage_gib_month_cost='.09',egress_gib_cost='.04')
        quote=sq.proposal(rates)
        self.assertEqual(Decimal(quote['total']).quantize(Decimal('.01')),Decimal('24.26'))
        self.assertEqual(quote['isolated_cpu'],'3.12')
        with self.assertRaises(ValueError):
            sq.proposal(dict(rates,gpu_hour_cost_a100_80gb='3.5'))

    def test_no_unapproved_execution(self):
        with patch.dict(os.environ,{},clear=True),self.assertRaises(RuntimeError):
            run(1005,0)
        with patch.dict(os.environ,{'QWEN_SQUARED_WORKER':sq.PHASE,
                                    'QWEN_REPLICATION_GPU_WORKER':'authorized-cloud-worker'}):
            with self.assertRaises(ValueError):
                check_worker(1005,float('inf'))

    def test_original_artifacts_and_grades(self):
        if not (AUDIT.exists() and EVIDENCE.exists()):
            self.skipTest('Original local records unavailable')
        result=preflight()
        self.assertEqual(result['answers'],2656)
        self.assertEqual(result['grading_bundles'],12)
        self.assertEqual(sum(map(len,result['comparisons'].values())),24)
        self.assertEqual(result['calibration_passes'],0)
