"""Report measured timing coverage; never invent unmeasured conditions."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.launch_lfm_timing import ATTEMPT,STUDY
from src.mixed_domain_pruning.artifacts import read_checkpoint

def domain_projection_hours(protocol,rows):
    projections=[]
    for domain,spec in protocol['domains'].items():
        measured=[r for r in rows if r['domain']==domain]
        if len(measured)!=7:raise ValueError('Need all seven conditions for domain projection')
        projections.append(dict(domain=domain,mode=spec['mode'],questions_per_condition=spec['full_questions'],
            conditions=7,total_evaluations=7*spec['full_questions'],
            **{f'batch{batch}_gpu_hours_before_margin_and_startup':sum(
                r[f'batch{batch}_seconds']/8*spec['full_questions']/3600 for r in measured) for batch in (1,8)}))
    return projections

def schedule_hours(plan,rows,batch,loading):
    per_question={(r['domain'],r['method'],r['ratio']):r[f'batch{batch}_seconds']/8 for r in rows}
    scheduled=[]
    for jobs in plan['assignments']:
        seconds=0
        for job in jobs:
            b=job['binding'];a,z=job['request_slice']
            if not 0<=a<z:raise ValueError('Invalid scheduled coverage')
            seconds+=(z-a)*per_question[b['domain'],b['method'],b['pruning_fraction']]
        scheduled.append(seconds/3600*1.25+loading)
    return scheduled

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
        for n,block in ((1,one),(8,eight)):
            seconds=block['wall_seconds']
            if seconds<=0:raise ValueError('Nonpositive measured duration')
            result[f'end_to_end_tokens_per_second_batch{n}']=result[f'generated_tokens_batch{n}']/seconds
        rate1=result['end_to_end_tokens_per_second_batch1']
        result['token_throughput_ratio']=result['end_to_end_tokens_per_second_batch8']/rate1 if rate1 else None
        result['throughput_note']='Includes padding/stopped-row work and persistence; output lengths differ. Not isolated decode-kernel speed.'
        result['correctness_graded']=False
    return result

def summarize():
    protocol,_=read_checkpoint(STUDY/'protocol.json');ledger,_=read_checkpoint(ATTEMPT/'ledger.json')
    pairs=[];blocks=[]
    folders=sorted(STUDY.glob('timing_15_v*/recovered')) if '--all-attempts' in sys.argv else [ATTEMPT/'recovered']
    def loading_hours():
        values=[]
        for f in folders:
            if not (f/'loaded.json').exists():continue
            loaded=read_checkpoint(f/'loaded.json')[0]
            started=read_checkpoint(f/'started.json')[0]
            attempt_ledger=read_checkpoint(f.parent/'ledger.json')[0]
            # Includes upload/setup before worker entry as a conservative bound,
            # not a claim that every second before provisioning was billed.
            setup=max(0,started['epoch']-attempt_ledger['created_epoch'])
            values.append((setup+loaded['elapsed_since_start'])/3600)
        if not values:raise ValueError('Missing loading measurements')
        return max(values)
    for folder in folders:
        for p in folder.glob('*.json'):
            obj,_=read_checkpoint(p)
            if p.name.startswith('pair_'):pairs.append((obj,folder))
            elif 'wall_seconds' in obj and 'batch_size' in obj:blocks.append((obj,folder))
    use_optimized='--optimized-choices' in sys.argv
    chosen={};variants=set()
    for pair,folder in pairs:
        b=pair['binding'];key=(b['domain'],b['method'],b['pruning_fraction'])
        variant=pair.get('timing_variant','standard')
        if variant not in ('standard','prepared_task_index'):raise ValueError('Unknown execution variant')
        if b['protocol_sha256']!=read_checkpoint(STUDY/'protocol.json')[1]:raise ValueError('Wrong protocol')
        if variant=='prepared_task_index' and not use_optimized:continue
        if (key,variant) in variants:raise ValueError('Duplicate timing pair within execution variant')
        variants.add((key,variant))
        if key not in chosen or variant=='prepared_task_index':chosen[key]=(pair,folder)
    pairs=list(chosen.values())
    rows=[];hours={1:0.,8:0.};seen=set()
    for pair,folder in pairs:
        b=pair['binding'];domain=b['domain'];key=(domain,b['method'],b['pruning_fraction'])
        if key in seen:raise ValueError('Duplicate timing pair')
        if b['protocol_sha256']!=read_checkpoint(STUDY/'protocol.json')[1]:raise ValueError('Wrong protocol')
        seen.add(key)
        matched={x['batch_size']:x for x,origin in blocks if origin==folder and x['binding']==b}
        if set(matched)!={1,8}:raise ValueError('Pair without both saved timing blocks')
        rows.append(dict(domain=domain,method=b['method'],ratio=b['pruning_fraction'],attempt=folder.parent.name,
            timing_variant=pair.get('timing_variant','standard'),
            batch1_seconds=pair['batch1_seconds'],batch8_seconds=pair['batch8_seconds'],
            measured_speedup=pair['speedup'],exact_parity=sum(pair['exact_parity']),questions=8,
            diagnostics=paired_diagnostics(matched[1],matched[8])))
        for batch in (1,8):hours[batch]+=pair[f'batch{batch}_seconds']/8*protocol['domains'][domain]['full_questions']/3600
    optimized_count=sum(r['timing_variant']=='prepared_task_index' for r in rows)
    all_pairs=len(seen)==49 and (not use_optimized or optimized_count==14)
    result=dict(measured_pairs=len(pairs),planned_pairs=49,complete_blocks=len(blocks),rows=rows,
        optimized_likelihood_pairs=optimized_count,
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
        result['domain_projections']=domain_projection_hours(protocol,rows)
        rates=read_checkpoint(ATTEMPT/'preflight.json')[0]['rates']
        loading=loading_hours()
        plan,plan_hash=read_checkpoint(STUDY/'worker_plan.json')
        if plan['protocol_sha256']!=read_checkpoint(STUDY/'protocol.json')[1]:raise ValueError('Wrong schedule protocol')
        proposals=[]
        for batch in (1,8):
            scheduled=schedule_hours(plan,rows,batch,loading)
            for resource,cpu,ram in [('Function','cpu_hour_cost','mem_gib_hour_cost'),('Sandbox','cpu_hour_cost_sandbox','mem_gib_hour_cost_sandbox')]:
                rate=float(rates['gpu_hour_cost_a100_80gb'])+4*float(rates[cpu])+64*float(rates[ram])
                gpu_hours=sum(scheduled)
                proposals.append(dict(resource=resource,batch_size=batch,projected_compute_usd=gpu_hours*rate,
                    provisional_grading_storage_egress_usd=37,projected_total_usd=gpu_hours*rate+37,
                    calibration_new_usd=0,startup_hours_per_worker_conservative=loading,
                    scheduled_worker_hours=scheduled,generation_eta_hours=max(scheduled),
                    worker_plan_sha256=plan_hash,margin=0.25,queue_and_cpu_grading_time_unmeasured=True,
                    function_lifetime_safety_unresolved=resource=='Function',
                    eligible_under_current_no_automatic_retry_rule=resource=='Sandbox',
                    function_caveat=('Provider automatically reschedules infrastructure crashes/preemptions independently of application retries; reference pricing only, not launch-ready under current rule.' if resource=='Function' else None)))
        result['projections']=proposals
    print(json.dumps(result,indent=2));return result

if __name__=='__main__':
    result=summarize()
    if '--save' in sys.argv:
        import time
        from src.mixed_domain_pruning.artifacts import save_checkpoint
        save_checkpoint(ATTEMPT/f'timing_summary_{time.time_ns()}.json',result)
