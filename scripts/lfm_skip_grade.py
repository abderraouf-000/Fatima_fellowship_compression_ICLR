"""Eight diagnostic outputs only; CPU isolation mandatory, no host fallback."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.mixed_domain_pruning.calibration import canonical_hash
from scripts.lfm_pilot_code_grader import require_isolated_runtime,emit
from scripts.lfm_domain_cpu_grader import bounded_noncode
from scripts.lfm_domain_grading import score


def validate(job):
    if job.get('kind')!='skip_matched_correctness_v1' or job['job_sha256']!=canonical_hash({k:v for k,v in job.items() if k!='job_sha256'}):raise ValueError('Wrong sealed job')
    if len(job['cases'])!=8:raise ValueError('Eight matched cases required')
    seen=set();examples={}
    for case in job['cases']:
        r,e=case['response'],case['example']; pair=(r['domain'],r['condition'])
        if pair in seen:raise ValueError('Duplicate case')
        seen.add(pair)
        if canonical_hash(r)!=case['response_sha256'] or canonical_hash(e)!=r['example_sha256'] or e['id']!=r['item_id'] or r['reasoning_end_prefilled'] is not True:raise ValueError('Broken answer/test binding')
        if r['domain'] in examples and examples[r['domain']]!=canonical_hash(e):raise ValueError('Different questions across conditions')
        examples[r['domain']]=canonical_hash(e)
    if seen!={(d,c) for d in ('coding','tool_calling') for c in ('unpruned','replaceability','reap','least_frequency')}:raise ValueError('Wrong pairs')
    return job['cases']


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--deadline',required=True,type=float);p.add_argument('--isolated-modal-sandbox',action='store_true');p.add_argument('--extract-wrappers',action='store_true');a=p.parse_args()
    uid,gid=require_isolated_runtime(explicitly_requested=a.isolated_modal_sandbox)
    if not 30<a.deadline-time.time()<=600:raise ValueError('Invalid deadline')
    with open(a.job,'rb') as f:data=f.read(2*1024**2+1)
    if len(data)>2*1024**2:raise ValueError('Oversized job')
    job=json.loads(data);cases=validate(job);results=[]
    for case in cases:
        if a.deadline-time.time()<30:raise TimeoutError('Grader deadline')
        domain=case['response']['domain']
        scored_case=case
        extraction_error=None
        if a.extract_wrappers:
            from scripts.lfm_skip_extraction import extracted_case, POLICY
            try: scored_case=extracted_case(case)
            except (ValueError,SyntaxError,TypeError,RecursionError) as error: extraction_error=type(error).__name__
        outcome=({'passed':False,'reason':'ambiguous_or_invalid_extraction','error':extraction_error} if extraction_error else
            score(domain,scored_case['example'],scored_case['response'],isolated_code=True) if domain=='coding' else bounded_noncode(domain,scored_case,uid,gid))
        row={'domain':domain,'condition':case['response']['condition'],'response_sha256':case['response_sha256'],'outcome':outcome}
        if a.extract_wrappers:
            row.update(extraction_policy=POLICY,extracted_text_sha256=canonical_hash(scored_case['response']['parsed']['final_text']) if not extraction_error else None)
        results.append(row);emit({'kind':'skip_grade_result','job_sha256':job['job_sha256'],**row})
    emit({'kind':'skip_grade_complete','job_sha256':job['job_sha256'],'results':results,'results_sha256':canonical_hash(results)})
    return int(any(r['outcome']['passed'] is None for r in results))


if __name__=='__main__':raise SystemExit(main())
