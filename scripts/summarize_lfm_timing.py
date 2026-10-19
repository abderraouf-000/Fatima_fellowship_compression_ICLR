"""Report measured timing coverage; never invent unmeasured conditions."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.launch_lfm_timing import ATTEMPT,STUDY
from src.mixed_domain_pruning.artifacts import read_checkpoint

def domain_projection_hours(protocol,rows,batches=(1,8)):
    projections=[]
    for domain,spec in protocol['domains'].items():
        measured=[r for r in rows if r['domain']==domain]
        if len(measured)!=7:raise ValueError('Need all seven conditions for domain projection')
        projections.append(dict(domain=domain,mode=spec['mode'],questions_per_condition=spec['full_questions'],
            conditions=7,total_evaluations=7*spec['full_questions'],
            **{f'batch{batch}_gpu_hours_before_margin_and_startup':sum(
                r[f'batch{batch}_seconds']/8*spec['full_questions']/3600 for r in measured) for batch in batches}))
    return projections

def admitted_batch_rows(blocks,jobs,batch,optimized):
    """A complete batch block supports timing even if its paired block is absent.

    Never infer a paired speedup or include budget-censored/partial responses.
    Prefer the most recent complete block for an otherwise identical condition.
    """
    from src.mixed_domain_pruning.calibration import canonical_hash
    expected={canonical_hash(j['job']['binding']):j for j in jobs}
    chosen={}
    for block,folder in blocks:
        if block['batch_size']!=batch:continue
        key=canonical_hash(block['binding'])
        if key not in expected:raise ValueError('Unknown timing binding')
        job=expected[key]
        required='prepared_task_index' if optimized and block['binding']['mode']=='likelihood' else 'standard'
        if block.get('timing_variant','standard')!=required:continue
        requests=sorted(job['requests'],key=lambda r:(-len(r['input_ids']),r['id']))
        if block['request_ids']!=[r['id'] for r in requests]:raise ValueError('Wrong timing request identities')
        if len(block['results'])!=8 or any(r.get('stop_reason')=='budget_deadline' for r in block['results']):
            raise ValueError('Incomplete/censored block cannot support cost projection')
        if block['wall_seconds']<=0:raise ValueError('Nonpositive block duration')
        attempt=int(folder.parent.name.rsplit('v',1)[1])
        if key not in chosen or attempt>chosen[key][0]:chosen[key]=(attempt,block,folder)
    return [dict(domain=b['binding']['domain'],method=b['binding']['method'],
                 ratio=b['binding']['pruning_fraction'],attempt=f.parent.name,
                 **{f'batch{batch}_seconds':b['wall_seconds']}) for _,b,f in chosen.values()]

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

def missing_condition_sensitivity(jobs,measured,batch):
    """Explicit assumption envelope, NOT a measured quote/confidence bound."""
    key=lambda b:(b['domain'],b['method'],b['pruning_fraction'])
    known={(r['domain'],r['method'],r['ratio']):r for r in measured}
    low=list(measured);high=list(measured);missing=[]
    field=f'batch{batch}_seconds'
    for job in jobs:
        b=job['job']['binding']
        if key(b) in known:continue
        seconds=[r[field] for r in measured if r['domain']==b['domain']]
        if not seconds:return None
        row=dict(domain=b['domain'],method=b['method'],ratio=b['pruning_fraction'])
        low.append(dict(row,**{field:min(seconds)}))
        high.append(dict(row,**{field:max(seconds)}))
        missing.append(dict(row,assumed_seconds_low=min(seconds),assumed_seconds_high=max(seconds)))
    return low,high,missing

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
    from scripts.lfm_timing_worker import selected_jobs
    jobs=selected_jobs(STUDY)
    batch_rows={batch:admitted_batch_rows(blocks,jobs,batch,use_optimized) for batch in (1,8)}
    full_batches=[batch for batch in (1,8) if len(batch_rows[batch])==49]
    result=dict(measured_pairs=len(pairs),planned_pairs=49,complete_blocks=len(blocks),rows=rows,
        optimized_likelihood_pairs=optimized_count,
        paired_comparison_complete=all_pairs,
        complete_condition_coverage_by_batch={str(batch):len(batch_rows[batch]) for batch in (1,8)},
        full_run_estimate_available=bool(full_batches),full_evaluation_launched=False,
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
    if full_batches:
        result['domain_projections_by_batch']={str(batch):domain_projection_hours(protocol,batch_rows[batch],(batch,)) for batch in full_batches}
        if all_pairs:result['domain_projections']=domain_projection_hours(protocol,rows)
        rates=read_checkpoint(ATTEMPT/'preflight.json')[0]['rates']
        loading=loading_hours()
        plan,plan_hash=read_checkpoint(STUDY/'worker_plan.json')
        if plan['protocol_sha256']!=read_checkpoint(STUDY/'protocol.json')[1]:raise ValueError('Wrong schedule protocol')
        proposals=[]
        for batch in full_batches:
            scheduled=schedule_hours(plan,batch_rows[batch],batch,loading)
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
    if len(full_batches)<2:
        rates=read_checkpoint(ATTEMPT/'preflight.json')[0]['rates']
        loading=loading_hours()
        plan,plan_hash=read_checkpoint(STUDY/'worker_plan.json')
        if plan['protocol_sha256']!=read_checkpoint(STUDY/'protocol.json')[1]:raise ValueError('Wrong schedule protocol')
        sensitivity=[]
        for batch in (1,8):
            if batch in full_batches:continue
            assumed=missing_condition_sensitivity(jobs,batch_rows[batch],batch)
            if assumed is None:continue
            low,high,missing=assumed
            for resource,cpu,ram in [('Function','cpu_hour_cost','mem_gib_hour_cost'),('Sandbox','cpu_hour_cost_sandbox','mem_gib_hour_cost_sandbox')]:
                rate=float(rates['gpu_hour_cost_a100_80gb'])+4*float(rates[cpu])+64*float(rates[ram])
                schedules=[schedule_hours(plan,rs,batch,loading) for rs in (low,high)]
                sensitivity.append(dict(batch_size=batch,resource=resource,missing_conditions=missing,
                    total_usd_scenarios=[sum(s)*rate+37 for s in schedules],
                    generation_eta_hours_scenarios=[max(s) for s in schedules],
                    measured_conditions=len(batch_rows[batch]),margin=.25,
                    ancillary_assumed_usd=37,worker_plan_sha256=plan_hash))
        result['incomplete_scope_sensitivity']=dict(
            warning='NOT a fully measured quote, guaranteed maximum, or confidence interval. Missing conditions are assumed to fall between the fastest and slowest measured condition in the SAME domain; real values may fall outside. Extreme-length sample bias, queue and grading time remain unresolved. Function lifecycle safety remains unresolved.',
            scenarios=sensitivity)
    print(json.dumps(result,indent=2));return result

if __name__=='__main__':
    result=summarize()
    if '--save' in sys.argv:
        import time
        from src.mixed_domain_pruning.artifacts import save_checkpoint
        save_checkpoint(ATTEMPT/f'timing_summary_{time.time_ns()}.json',result)
