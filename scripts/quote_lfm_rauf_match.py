"""Scenario arithmetic from historical throughput, never a measured speedup."""
import argparse
import json
from pathlib import Path
import statistics
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from scripts.lfm_rauf_deployment import function_spec

def quote(base,study):
    base,study=Path(base),Path(study)
    protocol,ph=read_checkpoint(study/'protocol.json')
    old=Path(read_checkpoint(base/'missing_only_120/manifest.json')[0]['snapshot'])
    new=Path(read_checkpoint(base/'missing_only_120/latest_status.json')[0]['directory'])
    rates=dict(gpu=2.5,function_cpu=.0473,function_ram=.008,sandbox_cpu=.1419,sandbox_ram=.024,
        egress_gib=.04,storage_gib_month=.09)
    function_rate=rates['gpu']+4*rates['function_cpu']+64*rates['function_ram']
    sandbox_rate=rates['gpu']+4*rates['sandbox_cpu']+64*rates['sandbox_ram']
    generation=[];mc=0
    for domain,spec in protocol['domains'].items():
        if spec['mode']=='likelihood':mc+=7*spec['full_questions'];continue
        responses={}
        for folder in (old/domain,new/domain):
            for file in folder.glob('response_*.json'):
                r,h=read_checkpoint(file);key=(r['question_index'],r['condition'])
                if key in responses:raise ValueError('Duplicate old answer')
                responses[key]=r
        for c in protocol['conditions']:
            rows=[r for r in responses.values() if r['condition']==c['method'] and r['output_tokens']>=32 and r['elapsed_seconds']>0]
            if not rows:raise ValueError('No historical token-throughput evidence')
            rate=statistics.median(r['output_tokens']/r['elapsed_seconds'] for r in rows)
            generation.append(dict(domain=domain,**c,historical_responses=len(rows),
                historical_median_tokens_per_second=rate,
                max_output_tokens=spec['full_questions']*spec['generation']['max_new_tokens'],
                serial_token_seconds_proxy=spec['full_questions']*spec['generation']['max_new_tokens']/rate))
    scenarios=[]
    for efficiency,mc_seconds in ((1,5),(2,2),(4,1)):
        gen=sum(r['serial_token_seconds_proxy'] for r in generation)/efficiency
        likelihood=mc*mc_seconds
        # Explicit, unmeasured loading/prefill/commit assumptions, not hidden in speedup.
        load_hours=7*.25
        workload_hours=(gen+likelihood)/3600
        for resource,rate in [('Function',function_rate),('Sandbox',sandbox_rate)]:
            compute=(workload_hours*1.25+load_hours)*rate
            cpu_grade=25.0;storage=10.0;egress=2.0
            scenarios.append(dict(resource=resource,assumed_batch_throughput_multiplier=efficiency,
                assumed_mc_seconds_per_question_all_options=mc_seconds,
                generation_hours=gen/3600,likelihood_hours=likelihood/3600,
                loading_hours_assumed=load_hours,extra_prefill_persistence_margin=.25,
                compute_usd=compute,cpu_grading_allowance_usd=cpu_grade,storage_allowance_usd=storage,
                egress_allowance_usd=egress,total_planning_usd=compute+cpu_grade+storage+egress,
                balanced_seven_worker_hours=(workload_hours*1.25+load_hours)/7))
    return dict(protocol_sha256=ph,planned_answers=protocol['planned_answers'],conditions=7,
        rates=rates,rates_checked_date_ist='2026-10-19',rates_source='Authenticated modal billing rates --json',
        function_hour_usd=function_rate,sandbox_hour_usd=sandbox_rate,
        calibration_new_cost_usd=0,old_answers_reused=0,historical_generation_evidence=generation,
        scenarios=scenarios,not_a_guaranteed_maximum=True,measured_new_throughput=False,
        limitations=['New prompts/greedy decoding/output limits; historical throughput is only a proxy',
            '25% uses historical 50% method token throughput as an explicitly unverified proxy',
            'All generation answers assumed to consume the new output ceiling; prefill included only through margin',
            'MC throughput and batching multipliers are assumptions, not measurements',
            'Queue time excluded; loading, CPU grading, storage and egress allowances unmeasured'],
        measurement_proposal=dict(approved=False,gpu_workers=1,settings=function_spec(),
            compute_envelope_usd=(4202/3600)*function_rate,ancillary_hold_usd=10,
            proposed_cap_usd=15,scope='Fixed representative requests, both ratios, batch1/8 parity and throughput; stop at hard bounds; no auto retry',
            full_run_authorized=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--study',required=True);a=p.parse_args()
    q=quote(a.base,a.study);save_checkpoint(Path(a.study)/'cost_scenarios.json',q)
    print(json.dumps({k:v for k,v in q.items() if k!='historical_generation_evidence'},indent=2))
