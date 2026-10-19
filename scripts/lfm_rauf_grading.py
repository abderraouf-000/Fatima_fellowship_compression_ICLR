"""Hash-bound matched-protocol grading adapter. Isolated CPU use only.

Import is safe. Calling grade requires the existing isolated Linux runtime gate,
even for non-coding answers. No resource creation, networking or code repair.
"""
from src.mixed_domain_pruning.calibration import canonical_hash

POLICY={'version':'lfm_rauf_matched_v1','cutoffs':'failure','missing':'separate',
    'thinking':'allowed','coding':'official prompt + exact completion; original tests',
    'cpu_seconds':10,'wall_seconds':15,'address_space_bytes':256*1024**2}

def coding_case(request,result):
    if result['stop_reason'] not in ('eos','stop_sequence'):raise ValueError('Cutoff has no executable case')
    raw=request['example']['raw']
    # Official HumanEval is completion, not full-function markdown extraction.
    code=raw['prompt']+result['final_text']
    return dict(case_id='matched_case',item_id=request['id'],response_sha256=canonical_hash(result),
        code=code,test=raw['test'],entry_point=raw['entry_point'])

def grade(binding,request,result,*,isolated=False,harness_root=None):
    from scripts.lfm_pilot_code_grader import require_isolated_runtime
    uid,gid=require_isolated_runtime(explicitly_requested=isolated)
    domain=binding['domain'];metrics={};details={}
    if result['stop_reason'] not in ('eos','stop_sequence'):
        passed=strict=False;details={'reason':'cutoff'}
        if domain=='math':metrics={'exact_match':0,'math_verify':0}
        elif domain=='coding':metrics={'pass@1':0}
        elif domain=='instruction_following':
            n=len(request['example']['raw']['instruction_id_list'])
            metrics={'prompt_level_strict_acc':False,'prompt_level_loose_acc':False,
                'inst_level_strict_acc':[False]*n,'inst_level_loose_acc':[False]*n}
        elif domain=='entity_extraction':
            from scripts.lfm_domain_data import entities
            metrics={'tp':0,'fp':0,'fn':len(entities(request['example']['raw']))}
    elif domain=='coding':
        from scripts import lfm_pilot_code_grader as supervisor
        previous=(supervisor.CPU_SECONDS,supervisor.WALL_SECONDS,supervisor.ADDRESS_SPACE_BYTES)
        try:
            supervisor.CPU_SECONDS=10;supervisor.WALL_SECONDS=15;supervisor.ADDRESS_SPACE_BYTES=256*1024**2
            details=supervisor.run_case(coding_case(request,result),uid,gid)
        finally:
            supervisor.CPU_SECONDS,supervisor.WALL_SECONDS,supervisor.ADDRESS_SPACE_BYTES=previous
        passed=strict=bool(details['passed']);metrics={'pass@1':int(passed)}
    elif domain in ('math','instruction_following'):
        from scripts.efficient_harness_backend import verify_harness
        verify_harness(harness_root)
        if domain=='math':
            from lm_eval.tasks.minerva_math.utils import process_results,process_docs
            from datasets import Dataset
            normalized=process_docs(Dataset.from_list([request['example']['raw']]))[0]
            metrics=process_results(normalized,[result['final_text']])
            strict=bool(metrics['exact_match']);passed=bool(metrics['math_verify'])
        else:
            from lm_eval.tasks.ifeval.utils import process_results
            metrics=process_results(request['example']['raw'],[result['final_text']])
            strict=bool(metrics['prompt_level_strict_acc']);passed=strict
            # Loose is diagnostic, not a replacement for official strict adherence.
    elif domain in ('entity_extraction','tool_calling'):
        from scripts.lfm_domain_grading import score
        response=dict(item_id=request['id'],stop_reason='eos',parsed={'status':'complete','final_text':result['final_text']})
        details=score(domain,request['example'],response,isolated_code=False)
        passed=strict=bool(details['passed']);metrics=details
    else:raise ValueError('MC uses official likelihood_grades, not generated-answer grading')
    return dict(binding_sha256=canonical_hash(binding),request_sha256=canonical_hash(request),
        result_sha256=canonical_hash(result),original_tests_sha256=canonical_hash(request['example']['raw']),
        grading_policy_sha256=canonical_hash(POLICY),passed=passed,strict_passed=strict,
        metric_label={'math':'official math_verify','coding':'HumanEval pass@1','instruction_following':'IFEval prompt strict'}.get(domain,'custom domain adapter'),
        metrics=metrics,details=details)

def aggregate_metrics(grades):
    """Official instruction micro averaging and entity micro-F1, not mean-of-means.

    Caller supplies only exact-hash-admitted grades for a single condition.
    Missing grades remain outside this conditional diagnostic, never invented.
    """
    if not grades:return {'graded':0,'metrics':{}}
    policies={g['grading_policy_sha256'] for g in grades}
    if len(policies)!=1:raise ValueError('Mixed grading policies')
    values={};counts={};entities={'tp':0,'fp':0,'fn':0}
    for g in grades:
        for key,value in g.get('metrics',{}).items():
            if key in entities:entities[key]+=value
            elif isinstance(value,(bool,int,float)) or (isinstance(value,list) and all(isinstance(x,(bool,int,float)) for x in value)):
                items=value if isinstance(value,list) else [value]
                values[key]=values.get(key,0)+sum(items);counts[key]=counts.get(key,0)+len(items)
    result={k:values[k]/counts[k] for k in values if counts[k]}
    if any(any(k in g.get('metrics',{}) for k in entities) for g in grades):
        denominator=2*entities['tp']+entities['fp']+entities['fn']
        result['entity_micro_f1']=2*entities['tp']/denominator if denominator else 1.0
        result['entity_counts']=entities
    return {'graded':len(grades),'metrics':result,'coverage':'graded answers only; merge coverage reported separately'}
