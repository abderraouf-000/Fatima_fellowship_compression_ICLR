"""Isolated saved-answer audit. Original strict parser retained alongside recovery."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.mixed_domain_pruning.calibration import canonical_hash
from src.mixed_domain_pruning.artifacts import read_checkpoint
from scripts.lfm_domain_bundle import SKIP_PHASE_SHA256
from scripts.lfm_domain_cpu_grader import bounded_noncode
from scripts.lfm_pilot_code_grader import require_isolated_runtime
METHODS=['unpruned','replaceability','reap','least_frequency']
POLICY='saved_final_boundary_v1_eos_only_no_repairs'

def validate(b):
    if b.get('schema') == 'lfm_missing_only_grading_v1':
        from scripts.lfm_missing_admission import validate_cases
        if b.get('bundle_sha256') != canonical_hash({k:v for k,v in b.items() if k!='bundle_sha256'}):
            raise ValueError('Invalid continuation bundle')
        if b['domain'] not in ['coding','math','instruction_following','science']:
            raise ValueError('Unsupported audit domain')
        return validate_cases(b)
    if b.get('schema')!='lfm_saved_matched_audit_v1' or b.get('bundle_sha256')!=canonical_hash({k:v for k,v in b.items() if k!='bundle_sha256'}):raise ValueError('Invalid bundle')
    if b.get('phase_manifest_sha256')!=SKIP_PHASE_SHA256:raise ValueError('Wrong phase')
    if b['domain'] not in ['coding','math','instruction_following']:raise ValueError('Wrong domain')
    indices=b['audit_indices']
    if not indices or indices!=list(range(len(indices))) or len(indices)>32:raise ValueError('Invalid matched prefix')
    seen=set();questions={}
    for c in b['cases']:
        r=c['response'];e=c['example'];pair=(r['question_index'],r['condition'])
        if pair in seen or pair[0] not in indices or pair[1] not in METHODS:raise ValueError('Invalid pair')
        seen.add(pair)
        if canonical_hash(r)!=c['response_sha256'] or canonical_hash(e)!=c['example_sha256']:raise ValueError('Changed case')
        if r['item_id']!=e['id'] or r['domain']!=b['domain'] or r['prepared_sha256']!=b['prepared_sha256']:raise ValueError('Wrong case identity')
        if pair[0] in questions and questions[pair[0]]!=c['example_sha256']:raise ValueError('Different original tests')
        questions[pair[0]]=c['example_sha256']
    if len(seen)!=len(indices)*4:raise ValueError('Unmatched coverage')
    return b['cases']

def recovered(case):
    """Extract terminal final segment without consulting gold; never repair an answer."""
    c=copy.deepcopy(case);r=c['response']
    if r['stop_reason']!='eos':raise ValueError('Cutoff remains failure')
    text=r['raw_text']
    if len(text.encode())>1024**2:raise ValueError('Oversized output')
    text=text.removesuffix('<|im_end|>').strip()
    if '</think>' in text:
        text=text.rsplit('</think>',1)[1].strip()
    if not text or any(x in text for x in ['<think>','</think>','<|im_start|>','<|im_end|>']):raise ValueError('Ambiguous final boundary')
    if r['domain']=='coding':
        if '```' in text:
            blocks=re.findall(r'```(?:python|py)?\s*\n(.*?)\n```',text,re.S)
            if text.count('```')!=2 or len(blocks)!=1:raise ValueError('Ambiguous code blocks')
            text=blocks[0]
        if len(text.encode())>65536:raise ValueError('Oversized program')
    if r['domain']=='science':
        # Post-hoc format audit only: do not select a letter from explanation,
        # consult the key, or guess among alternatives. Primary strict is intact.
        text=sole_choice(text)
    r['parsed']={'status':'complete','final_text':text,'truncated':False,'reasoning_complete':True}
    return c


def sole_choice(text):
    """Recover a single A-D surrounded only by formatting, not prose."""
    if len(text)>256:raise ValueError('Choice requires manual review')
    cleaned=re.sub(r'\\(?:boxed|text|mathrm|mathbf)\s*', '', text)
    cleaned=re.sub(r'[\s$\\{}\[\]()*`.:]', '', cleaned)
    if re.fullmatch('[A-D]',cleaned) is None:
        raise ValueError('No unambiguous sole choice; manual review required')
    return cleaned

def grade(domain,c,uid,gid):
    if domain!='coding':return bounded_noncode(domain,c,uid,gid)
    from scripts import lfm_pilot_code_grader as runner
    from scripts.lfm_domain_grading import score,python_code
    runner.CPU_SECONDS=10;runner.WALL_SECONDS=15
    result=score(domain,c['example'],c['response'],isolated_code=True)
    text=c['response']['parsed'].get('final_text') or ''
    result['evaluated_program_sha256']=hashlib.sha256(python_code(text).encode()).hexdigest()
    return result

def fixtures(domain,uid,gid):
    if domain=='science':
        c={'example':{'id':'fixture','answer':'B','raw':{}},'response':{'item_id':'fixture','stop_reason':'eos','parsed':{'status':'complete','final_text':'B'}}}
        if not grade(domain,c,uid,gid)['passed']:raise ValueError('Science choice fixture failed')
    elif domain=='coding':
        c={'example':{'id':'fixture','raw':{'test':'def check(candidate):\n    assert candidate(3) == 4','entry_point':'f'}},'response':{'item_id':'fixture','stop_reason':'eos','parsed':{'status':'complete','final_text':'def f(x):\n    return x + 1'}}}
        if not grade(domain,c,uid,gid)['passed']:raise ValueError('Coding execution fixture failed')
    elif domain=='math':
        c={'example':{'id':'fixture','answer':r'\frac{1}{2}','raw':{}},'response':{'item_id':'fixture','stop_reason':'eos','parsed':{'status':'complete','final_text':r'\boxed{0.5}'}}}
        if not grade(domain,c,uid,gid)['passed']:raise ValueError('Math dependency fixture failed')
    else:
        c={'example':{'id':'fixture','raw':{'key':1,'instruction_id_list':['change_case:english_capital'],'prompt':'Use uppercase','kwargs':[{}]}},'response':{'item_id':'fixture','stop_reason':'eos','parsed':{'status':'complete','final_text':'THIS IS A COMPLETE ENGLISH SENTENCE ABOUT THE WEATHER AND THE PEOPLE WHO LIVE IN THIS BEAUTIFUL CITY.'}}}
        outcome=grade(domain,c,uid,gid)
        if not outcome['passed']:raise ValueError('IFEval dependency fixture failed: '+json.dumps(outcome))
        import nltk
        if len(nltk.sent_tokenize('One sentence. Another sentence.'))!=2:raise ValueError('NLTK corpus fixture failed')

def verify_results(b,out):
    cases=validate(b);rows=[];final=None;fixture=False
    for line in out.splitlines():
        if not line.startswith('{'):continue
        v=json.loads(line)
        if v.get('bundle_sha256')!=b['bundle_sha256'] or final is not None:raise ValueError('Wrong log identity/order')
        if v['kind']=='fixtures_passed':fixture=True
        elif v['kind']=='result':rows.append(v['record'])
        elif v['kind']=='complete':final=v
        else:raise ValueError('Incomplete grading')
    if not fixture or final is None or len(rows)!=len(cases) or final['results_sha256']!=canonical_hash(rows):raise ValueError('Missing/corrupt results')
    expected={c['response_sha256']:c for c in cases};seen=set();summary={m:{'strict_correct':0,'recovered_correct':0,'total':0,'grader_errors':0} for m in METHODS}
    for row in rows:
        h=row['response_sha256']
        if h in seen or h not in expected:raise ValueError('Duplicate or wrong result')
        seen.add(h);c=expected[h]
        if row['example_sha256']!=c['example_sha256']:raise ValueError('Wrong original test')
        s=summary[c['response']['condition']];s['total']+=1
        for k in ['strict','recovered']:
            s[k+'_correct']+=row[k]['passed'] is True
            s['grader_errors']+=row[k]['passed'] is None
    continuation = b['schema'] == 'lfm_missing_only_grading_v1'
    return {'bundle_sha256':b['bundle_sha256'],'policy':POLICY,'domain':b['domain'],'matched_questions':None if continuation else len(b['audit_indices']),'summary':summary,'rows':rows,'limitations':['New continuation answers only; merge with hash-bound old grades' if continuation else 'Matched saved prefix only, not full benchmark','Post-hoc final-boundary recovery; cutoffs are failures; no repairs','Instruction following recovery removes earlier reasoning: not strict whole-output compliance']}

def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args()
    uid,gid=require_isolated_runtime(explicitly_requested=True)
    if not math.isfinite(a.deadline) or not 30<a.deadline-time.time()<=3600:raise ValueError('Invalid lifetime')
    b,_=read_checkpoint(a.bundle);cases=validate(b)
    def emit(kind,**kw):print(json.dumps({'kind':kind,'bundle_sha256':b['bundle_sha256'],**kw}),flush=True)
    fixtures(b['domain'],uid,gid);emit('fixtures_passed');rows=[]
    for c in cases:
        if a.deadline-time.time()<40:raise TimeoutError('Whole-attempt deadline')
        strict=grade(b['domain'],c,uid,gid)
        try:rc=recovered(c)
        except ValueError as e:relaxed={'passed':False,'reason':str(e)}
        else:
            old=c['response']['parsed'];new=rc['response']['parsed']
            if old.get('status')==new['status'] and old.get('final_text')==new['final_text']:relaxed=copy.deepcopy(strict)
            else:relaxed=grade(b['domain'],rc,uid,gid)
        row={'response_sha256':c['response_sha256'],'example_sha256':c['example_sha256'],'strict':strict,'recovered':relaxed}
        rows.append(row);emit('result',record=row)
    emit('complete',results_sha256=canonical_hash(rows))
    return int(any(r[k]['passed'] is None for r in rows for k in ['strict','recovered']))

if __name__=='__main__':raise SystemExit(main())
