"""Report measured timing coverage; never invent unmeasured conditions."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.launch_lfm_timing import ATTEMPT,STUDY
from src.mixed_domain_pruning.artifacts import read_checkpoint

def summarize():
    protocol,_=read_checkpoint(STUDY/'protocol.json');ledger,_=read_checkpoint(ATTEMPT/'ledger.json')
    pairs=[];blocks=[]
    for p in (ATTEMPT/'recovered').glob('*.json'):
        obj,_=read_checkpoint(p)
        if p.name.startswith('pair_'):pairs.append(obj)
        elif 'wall_seconds' in obj and 'batch_size' in obj:blocks.append(obj)
    rows=[];hours={1:0.,8:0.};seen=set()
    for pair in pairs:
        b=pair['binding'];domain=b['domain'];key=(domain,b['method'],b['pruning_fraction'])
        if key in seen:raise ValueError('Duplicate timing pair')
        if b['protocol_sha256']!=read_checkpoint(STUDY/'protocol.json')[1]:raise ValueError('Wrong protocol')
        seen.add(key)
        rows.append(dict(domain=domain,method=b['method'],ratio=b['pruning_fraction'],
            batch1_seconds=pair['batch1_seconds'],batch8_seconds=pair['batch8_seconds'],
            measured_speedup=pair['speedup'],exact_parity=sum(pair['exact_parity']),questions=8))
        for batch in (1,8):hours[batch]+=pair[f'batch{batch}_seconds']/8*protocol['domains'][domain]['full_questions']/3600
    all_pairs=len(seen)==49
    result=dict(measured_pairs=len(pairs),planned_pairs=49,complete_blocks=len(blocks),rows=rows,
        full_run_estimate_available=all_pairs,full_evaluation_launched=False,
        caveat='Extreme-length sample, single pass, includes persistence/wrapper overhead. Projected full costs are estimates, not measured full bills or guaranteed deadlines.',
        permanent_reservation_usd=ledger['permanent_reserved_usd'])
    if all_pairs:
        rates=read_checkpoint(ATTEMPT/'preflight.json')[0]['rates']
        loading=read_checkpoint(ATTEMPT/'recovered/loaded.json')[0]['elapsed_since_start']/3600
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

if __name__=='__main__':summarize()
