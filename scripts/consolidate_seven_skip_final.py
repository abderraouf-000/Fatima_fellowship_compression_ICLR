"""Consolidate verified saved-answer evidence; never execute model programs."""
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.launch_lfm_saved_audit import PHASE
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint

def main():
    recovery,recovery_sha=read_checkpoint(PHASE/'latest_status.json')
    snapshot=Path(recovery['directory'])
    prior=json.loads((PHASE/'all_domains_parser_audit.json').read_text())
    methods=prior['method_order'];domains={};total=0
    for job in recovery['domains']:
        domain=job['domain']
        if job['exit_code'] is None or job.get('recovery_error'):raise ValueError('Nonterminal or incomplete recovery')
        files={name:digest for name,digest in job['files'].items() if name.startswith('response_')}
        if len(files)!=job['state']['completed_responses']:raise ValueError('Response count mismatch')
        total+=len(files);stops={m:Counter() for m in methods}
        for name,digest in files.items():
            response,h=read_checkpoint(snapshot/domain/name)
            if h!=digest:raise ValueError('Changed response')
            stops[response['condition']][response['stop_reason']]+=1
        if domain in ('coding','math','instruction_following'):
            result,h=read_checkpoint(PHASE/f'audit_{domain}_final_verified.json')
            bundle,bh=read_checkpoint(PHASE/f'audit_{domain}_final_bundle.json')
            if result['bundle_sha256']!=bundle['bundle_sha256']:raise ValueError('Grading identity mismatch')
            if any(x['grader_errors'] for x in result['summary'].values()):raise ValueError('Grader errors')
            scores=result['summary'];metric=result['policy'];evidence=h
        else:
            old=PHASE/prior['snapshot']/domain
            for name,digest in files.items():
                if read_checkpoint(old/name)[1]!=digest:raise ValueError('Audited answers changed')
            row=prior['domains'][domain]
            scores={m:{'strict_correct':row['strict_correct'][i],'recovered_correct':row['audited_correct'][i],'total':row['denominator']} for i,m in enumerate(methods)}
            metric=row['metric'];evidence='all_domains_parser_audit.json; exact saved responses reverified'
        domains[domain]={'exit_code':job['exit_code'],'saved_responses':len(files),'unattempted':128-len(files),'method_generation_stops':stops,'scores':scores,'metric':metric,'evidence':evidence}
    ledger,_=read_checkpoint(PHASE/'ledger.json')
    reserved=sum(Decimal(x['reserved_usd']) for x in ledger['grading_attempts'].values())
    if reserved>Decimal('20') or Decimal(ledger['total_reserved_usd'])>Decimal('160'):raise ValueError('Budget violation')
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'snapshot':str(snapshot),'recovery_sha256':recovery_sha,'methods':methods,'domains':domains,'saved_responses':total,'planned_responses':896,'unattempted_responses':896-total,'permanent_phase_envelope_usd':ledger['total_reserved_usd'],'cpu_allocated_within_held_20_usd':str(reserved),'limitations':['Not a complete seven-domain benchmark. Unequal domain coverage; only common four-method prefixes graded for incomplete domains. Six unmatched saved responses preserved but excluded from matched scores.','Recovered correctness is post-hoc final-boundary extraction without repairs, not strict whole-output compliance. Tool calling uses its prespecified wrapper-normalized checker. Choice/entity parser audits are manual; coding/math/IFEval use isolated original tests or official checkers.','EOS is not correctness. Length/time cutoffs remain failures. No missing answers imputed. No winner or statistical significance claim.','Input closing-think prefill did not guarantee reasoning suppression. Logical masks are not physical compression. Science was interrupted early; root cause not established.','Reservations are not billed spend. All artifacts and old ledgers retained; no GPU retry.']}
    save_checkpoint(PHASE/'final_saved_results.json',report)
    print(json.dumps(report))

if __name__=='__main__':main()
