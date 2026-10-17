"""Consolidate verified diagnostic evidence without executing model outputs."""
from datetime import datetime, timezone
from decimal import Decimal
import json
from scripts.launch_lfm_domains import PREP, record
from src.mixed_domain_pruning.artifacts import read_checkpoint, save_checkpoint

def main():
    job,jhash=read_checkpoint(PREP/'skip_grading_job.json')
    strict,shash=read_checkpoint(PREP/'skip_grade_verified.json')
    extracted,ehash=read_checkpoint(PREP/'skip_grade_extracted_verified.json')
    assert strict['exit_code']==extracted['exit_code']==0
    assert strict['job_sha256']==extracted['job_sha256']==job['job_sha256']
    rows=[]
    for case in job['cases']:
        r=case['response']; digest=case['response_sha256']
        s=next(x for x in strict['results'] if x['response_sha256']==digest)
        e=next(x for x in extracted['results'] if x['response_sha256']==digest)
        rows.append({'domain':r['domain'],'condition':r['condition'],'item_id':r['item_id'],
            'response_sha256':digest,'tokens':r['output_tokens'],'generation_seconds':r['elapsed_seconds'],
            'stop_reason':r['stop_reason'],'strict_outcome':s['outcome'],'extracted_outcome':e['outcome']})
    ledger=read_checkpoint(PREP/'new_study_ledger.json')[0]
    reserved=sum(Decimal(x['reserved_usd']) for x in ledger['reservations'].values())
    report={'status':'diagnostic_complete_no_scaleup','updated_utc':datetime.now(timezone.utc).isoformat(),
        'job_envelope_sha256':jhash,'strict_verification_sha256':shash,'extracted_verification_sha256':ehash,
        'results':rows,'reserved_usd':str(reserved),'remaining_allowance_usd':str(Decimal('1450')-reserved),
        'limitations':['Two failure-selected questions, not representative accuracy.',
            'Post-hoc wrapper extraction is supplementary; original strict results retained.',
            'No answer repair, GPU regeneration, calibration rerun or scaleup.',
            'Baseline coding killed with signal 9 near the 2-second CPU cap; no passing test result.',
            'Completion is not correctness; token limit remained 8192.']}
    path=PREP/'skip_diagnostic_complete.json'
    save_checkpoint(path,report)
    record('skip_matched:coding_tool_v1',status='generation_complete',exit_code=0,verified_results=str(path))
    print(json.dumps({'report':str(path),'reserved_usd':str(reserved),'rows':len(rows)}))

if __name__=='__main__':main()
