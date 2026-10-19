"""Offline inventory and cost scenarios. Does not launch or reserve resources."""
from pathlib import Path
import json
import sys
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.mixed_domain_pruning.efficient_eval import MODES
from src.mixed_domain_pruning.artifacts import read_checkpoint


def plan(audit):
    rate=audit['assumptions']['resource_hour_usd']
    generation_hours=sum(r['gpu_hours_point'] for r in audit['domains'] if MODES[r['domain']]=='generation')
    mc_answers=sum(4*r['full_questions'] for r in audit['domains'] if MODES[r['domain']]=='likelihood')
    reusable=sum(r['saved'] for r in audit['domains'] if MODES[r['domain']]=='generation')
    scenarios=[]
    for seconds in (1,5,10):
        hours=generation_hours+mc_answers*seconds/3600
        scenarios.append({'assumed_seconds_per_mc_question_method':seconds,
            'measured_likelihood_throughput':False,'resource_hours':hours,
            'compute_usd':hours*rate,'planning_usd_with_15pct_overhead_and_150_cpu_ancillary':hours*rate*1.15+150,
            'ideal_seven_workers_days':hours/(7*24),
            'days_with_15pct_compute_overhead':hours*1.15/(7*24)})
    return {'created_utc':datetime.now(timezone.utc).isoformat(),'status':'offline_plan_no_authorization',
        'paid_jobs_launched':0,'resource_hour_usd':rate,'generation_hours_extrapolated':generation_hours,
        'generation_compute_usd_extrapolated':generation_hours*rate,'mc_question_method_evaluations':mc_answers,
        'compatible_old_generation_responses':reusable,'old_mc_generated_responses_not_reusable':audit['total_saved']-reusable,
        'scenarios':scenarios,'limits':['Not a maximum-cost guarantee or measured speedup',
        'Generation retains 8192 tokens and 900 seconds; smaller limits require a new protocol',
        'Gemma has no measured runtime or reusable LFM calibration: no defensible Gemma total yet',
        'Full evaluation export, pinned harness integration, provider launcher and approved timing remain gates']}


if __name__=='__main__':
    base=ROOT.parent/'experiment_preparation/lfm_seven_domains_2026-10-18'
    # Check immutable artifacts; no rerun of calibration or generated programs.
    for p in (base/'prepared').glob('*.json'):read_checkpoint(p)
    result=plan(json.loads((base/'full_benchmark_cost_audit_20261018.json').read_text()))
    (base/'efficient_harness_cost_scenarios.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
