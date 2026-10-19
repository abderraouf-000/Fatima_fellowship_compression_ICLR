"""Report measured timing coverage; never invent unmeasured conditions."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.launch_lfm_timing import ATTEMPT,STUDY
from src.mixed_domain_pruning.artifacts import read_checkpoint

def paired_diagnostics(one,eight):
    """Distinguish numerical/token identity from task-level agreement."""
    if one['request_ids']!=eight['request_ids']:raise ValueError('Mismatched timing questions')
    a,b=one['results'],eight['results']
    if len(a)!=len(b):raise ValueError('Mismatched response coverage')
    result={'peak_gib_batch1':one['peak_bytes']/2**30,'peak_gib_batch8':eight['peak_bytes']/2**30}
    if 'harness_sample' in a[0]:
        def choice(r):
            values=[x[0][0] for x in r['harness_sample']['resps']]
            return max(range(len(values)),key=values.__getitem__)
        result['unnormalized_choice_agreement']=sum(choice(x)==choice(y) for x,y in zip(a,b))
        result['official_metric_counts']={m:{'batch1':sum(r['harness_sample'][m] for r in a),
            'batch8':sum(r['harness_sample'][m] for r in b)} for m in ('acc','acc_norm')}
    else:
        result['final_text_agreement']=sum(x['final_text']==y['final_text'] for x,y in zip(a,b))
        for n,rows in ((1,a),(8,b)):
            result[f'generated_tokens_batch{n}']=sum(r['generated_tokens'] for r in rows)
            result[f'cutoffs_batch{n}']=sum(r['stop_reason'] in ('length','time') for r in rows)
        result['correctness_graded']=False
    return result

def summarize():
    protocol,_=read_checkpoint(STUDY/'protocol.json');ledger,_=read_checkpoint(ATTEMPT/'ledger.json')
    pairs=[];blocks=[]
    folders=sorted(STUDY.glob('timing_15_v*/recovered')) if '--all-attempts' in sys.argv else [ATTEMPT/'recovered']
    def loading_hours():
        values=[read_checkpoint(f/'loaded.json')[0]['elapsed_since_start']/3600
            for f in folders if (f/'loaded.json').exists()]
        if not values:raise ValueError('Missing loading measurements')
        return max(values)
    for folder in folders:
        for p in folder.glob('*.json'):
            obj,_=read_checkpoint(p)
            if p.name.startswith('pair_'):pairs.append((obj,folder))
            elif 'wall_seconds' in obj and 'batch_size' in obj:blocks.append((obj,folder))
    rows=[];hours={1:0.,8:0.};seen=set()
    for pair,folder in pairs:
        b=pair['binding'];domain=b['domain'];key=(domain,b['method'],b['pruning_fraction'])
        if key in seen:raise ValueError('Duplicate timing pair')
        if b['protocol_sha256']!=read_checkpoint(STUDY/'protocol.json')[1]:raise ValueError('Wrong protocol')
        seen.add(key)
        matched={x['batch_size']:x for x,origin in blocks if origin==folder and x['binding']==b}
        if set(matched)!={1,8}:raise ValueError('Pair without both saved timing blocks')
        rows.append(dict(domain=domain,method=b['method'],ratio=b['pruning_fraction'],attempt=folder.parent.name,
            batch1_seconds=pair['batch1_seconds'],batch8_seconds=pair['batch8_seconds'],
            measured_speedup=pair['speedup'],exact_parity=sum(pair['exact_parity']),questions=8,
            diagnostics=paired_diagnostics(matched[1],matched[8])))
        for batch in (1,8):hours[batch]+=pair[f'batch{batch}_seconds']/8*protocol['domains'][domain]['full_questions']/3600
    all_pairs=len(seen)==49
    result=dict(measured_pairs=len(pairs),planned_pairs=49,complete_blocks=len(blocks),rows=rows,
        full_run_estimate_available=all_pairs,full_evaluation_launched=False,
        caveat='Extreme-length sample, single pass, includes persistence/wrapper overhead. Projected full costs are estimates, not measured full bills or guaranteed deadlines.',
        permanent_reservation_usd=ledger['permanent_reserved_usd'])
    baseline=[r for r in rows if r['method']=='unpruned']
    if len(baseline)==7:
        rates=read_checkpoint(ATTEMPT/'preflight.json')[0]['rates']
        loading=loading_hours()
        scenarios=[]
        for batch in (1,8):
            domain_hours={r['domain']:r[f'batch{batch}_seconds']/8*
                protocol['domains'][r['domain']]['full_questions']/3600*7 for r in baseline}
            for resource,cpu,ram in [('Function','cpu_hour_cost','mem_gib_hour_cost'),('Sandbox','cpu_hour_cost_sandbox','mem_gib_hour_cost_sandbox')]:
                rate=float(rates['gpu_hour_cost_a100_80gb'])+4*float(rates[cpu])+64*float(rates[ram])
                hours=sum(domain_hours.values())*1.25+loading*7
                scenarios.append(dict(batch_size=batch,resource=resource,
                    compute_usd=hours*rate,ancillary_assumed_usd=37,total_usd=hours*rate+37,
                    ideal_balanced_seven_worker_hours=hours/7,
                    one_domain_per_worker_bottleneck_hours=max(domain_hours.values())*1.25+loading))
        result['baseline_only_conditional_scenarios']=dict(
            warning='NOT a measured full-run quote or maximum. Assumes ALL six pruned conditions cost the same as baseline; this is unverified. Batch8 answer equivalence is not established. Extreme-length sample and repeated wrapper overhead may bias scaling. CPU grading and queue time are not timed.',
            scenarios=scenarios)
    if all_pairs:
        rates=read_checkpoint(ATTEMPT/'preflight.json')[0]['rates']
        loading=loading_hours()
        proposals=[]
        for resource,cpu,ram in [('Function','cpu_hour_cost','mem_gib_hour_cost'),('Sandbox','cpu_hour_cost_sandbox','mem_gib_hour_cost_sandbox')]:
            rate=float(rates['gpu_hour_cost_a100_80gb'])+4*float(rates[cpu])+64*float(rates[ram])
            gpu_hours=hours[8]*1.25+loading*7
            proposals.append(dict(resource=resource,projected_compute_usd=gpu_hours*rate,
                provisional_grading_storage_egress_usd=37,projected_total_usd=gpu_hours*rate+37,
                ideal_balanced_seven_worker_hours=gpu_hours/7,margin=0.25,
                function_lifetime_safety_unresolved=resource=='Function'))
        result['projections']=proposals
    print(json.dumps(result,indent=2));return result

if __name__=='__main__':
    result=summarize()
    if '--save' in sys.argv:
        import time
        from src.mixed_domain_pruning.artifacts import save_checkpoint
        save_checkpoint(ATTEMPT/f'timing_summary_{time.time_ns()}.json',result)
