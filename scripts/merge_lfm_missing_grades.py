"""Merge hash-bound grades only. Never executes, repairs or imputes answers."""
import argparse
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.launch_lfm_missing import PREP, OLD, base
from scripts.lfm_missing_admission import verify_saved
from scripts.lfm_saved_audit_worker import validate, METHODS
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash


def bound_rows(bundle, report):
    if report['bundle_sha256']!=bundle['bundle_sha256']:
        raise ValueError('Report/bundle mismatch')
    validate(bundle)
    expected={c['response_sha256']:c for c in bundle['cases']}
    rows={}
    for row in report['rows']:
        h=row['response_sha256']
        if h in rows or h not in expected or row['example_sha256']!=expected[h]['example_sha256']:
            raise ValueError('Wrong or duplicate grade identity')
        if any(type(row[k]['passed']) is not bool for k in ('strict','recovered')):
            raise ValueError('Unresolved grader error')
        rows[h]=row
    if set(rows)!=set(expected):raise ValueError('Missing grade')
    return rows


def apply_choice_review(bundle, rows, review):
    if review['bundle_sha256']!=bundle['bundle_sha256']:
        raise ValueError('Choice review bundle mismatch')
    result=copy.deepcopy(rows);seen=set()
    cases={c['response_sha256']:c for c in bundle['cases']}
    for item in review['rows']:
        h=item['response_sha256']
        if h in seen or h not in cases:raise ValueError('Wrong/duplicate reviewed answer')
        seen.add(h);c=cases[h];r=c['response']
        if (item['example_sha256']!=c['example_sha256'] or item['question_index']!=r['question_index']
                or item['condition']!=r['condition'] or r['stop_reason']!='eos'
                or item['choice'] not in (None,'A','B','C','D')):
            raise ValueError('Invalid choice review identity')
        if result[h]['recovered']['passed'] is not False:
            raise ValueError('Review is only for extraction rejections')
        result[h]['automatic_recovered']=result[h]['recovered']
        result[h]['recovered']={'passed':item['choice'] is not None and item['choice']==c['example']['answer'],
            'prediction':item['choice'],'reason':'manual_explicit_final_choice_audit','basis':item['basis']}
    return result


def merge(domain):
    manifest,_=read_checkpoint(PREP/'manifest.json');verify_saved(manifest,domain)
    prepared,_=read_checkpoint(base.PREP/'prepared'/f'{domain}.json')
    historical,historical_hash=read_checkpoint(OLD/'no_thinking_audit_v1.json')
    if domain=='science':
        old_rows={};old_report_hash=historical_hash
        previous={r['response_sha256']:r for r in historical['rows'] if r['domain']=='science'}
        for item in manifest['domains'][domain]['saved']:
            response,h=read_checkpoint(Path(manifest['snapshot'])/domain/item['file'])
            prior=previous[h];frozen=prepared['evaluation'][response['question_index']]
            if (prior['question_index'],prior['method'],prior['item_id'])!=(response['question_index'],response['condition'],response['item_id']) or response['evaluation_content_sha256']!=frozen['content_sha256']:
                raise ValueError('Science historical audit identity mismatch')
            old_rows[h]={'response_sha256':h,'example_sha256':canonical_hash(frozen['example']),
                'strict':{'passed':prior['previous_strict_pass']},'recovered':{'passed':prior['previous_recovered_pass']},
                'reason':'Previously documented explicit-choice audit; withdrawn no-thinking verdict ignored'}
        corrected,_=read_checkpoint(OLD/'corrected_policy_results_v1.json')
        for m in METHODS:
            selected=[old_rows[x['sha256']] for x in manifest['domains'][domain]['saved'] if x['condition']==m]
            expected=corrected['domains'][domain]['matched_scores'][m]
            if len(selected)!=expected['total'] or sum(x['recovered']['passed'] for x in selected)!=expected['recovered_correct'] or sum(x['strict']['passed'] for x in selected)!=expected['strict_correct']:
                raise ValueError('Science historical totals differ from corrected policy')
    else:
        old_bundle,_=read_checkpoint(OLD/f'audit_{domain}_final_bundle.json')
        old_report,old_report_hash=read_checkpoint(OLD/f'audit_{domain}_final_verified.json')
        old_rows=bound_rows(old_bundle,old_report)
    new_bundle,_=read_checkpoint(PREP/f'grading_{domain}_bundle.json')
    new_report,new_report_hash=read_checkpoint(PREP/f'grading_{domain}_verified.json')
    new_rows=bound_rows(new_bundle,new_report)
    choice_review_hash=None
    if domain=='science':
        raw=(PREP/'science_choice_review.json').read_bytes()
        choice_review_hash=hashlib.sha256(raw).hexdigest()
        new_rows=apply_choice_review(new_bundle,new_rows,json.loads(raw))
    if set(old_rows)&set(new_rows):raise ValueError('Regraded old answer')
    # This historical audit's no-thinking policy is withdrawn. Reuse ONLY its
    # explicitly recorded previous grades for the three unmatched EOS answers.
    supplemental={r['response_sha256']:r for r in historical['rows']
                  if r['domain']==domain and not r['matched'] and r['stop_reason']=='eos'}
    cases=[]
    for item in manifest['domains'][domain]['saved']:
        response,h=read_checkpoint(Path(manifest['snapshot'])/domain/item['file'])
        example=prepared['evaluation'][response['question_index']]['example']
        cases.append({'response':response,'response_sha256':h,'example':example,'example_sha256':canonical_hash(example)})
    cases+=new_bundle['cases']
    summary={m:{'strict_correct':0,'correct':0,'total':0,'cutoffs':0,'missing':0} for m in METHODS}
    rows=[];seen=set()
    for case in cases:
        r=case['response'];h=case['response_sha256'];pair=(r['question_index'],r['condition'])
        if pair in seen or canonical_hash(r)!=h:raise ValueError('Duplicate/changed response')
        seen.add(pair)
        row=old_rows.get(h,new_rows.get(h))
        if row is None and h in supplemental:
            prior=supplemental[h]
            allowed={('math',12,'unpruned'):'manual_exact_fraction_match_13_over_6; unmatched',
                ('instruction_following',17,'replaceability'):'manual_inspection_and_exact_official_paragraph_rule; unmatched',
                ('instruction_following',17,'reap'):'manual_inspection_and_exact_official_paragraph_rule; unmatched'}
            if (prior['question_index'],prior['method'],prior['item_id'])!=(pair[0],pair[1],r['item_id']) or prior['grade_source']!=allowed.get((domain,*pair)):
                raise ValueError('Unrecognized supplemental manual grade')
            frozen=prepared['evaluation'][pair[0]]
            if r['evaluation_content_sha256']!=frozen['content_sha256']:
                raise ValueError('Changed supplemental original question')
            row={'response_sha256':h,'example_sha256':case['example_sha256'],
                'strict':{'passed':prior['previous_strict_pass']},'recovered':{'passed':prior['previous_recovered_pass']},
                'reason':prior['grade_source'],'evidence_sha256':historical_hash,
                'note':'Only pre-existing grades reused; withdrawn no-thinking verdict ignored'}
        if row is None:
            if r['stop_reason'] not in ('length','time'):
                raise ValueError('Previously unmatched EOS requires an existing hash-bound grade: '+str(pair))
            row={'response_sha256':h,'example_sha256':case['example_sha256'],
                 'strict':{'passed':False},'recovered':{'passed':False},'reason':'Frozen cutoff-failure rule; no code execution'}
        if row['example_sha256']!=case['example_sha256']:raise ValueError('Original test mismatch')
        if r['stop_reason']!='eos' and (row['strict']['passed'] or row['recovered']['passed']):
            raise ValueError('Cutoff incorrectly passed')
        s=summary[r['condition']];s['total']+=1;s['cutoffs']+=r['stop_reason']!='eos'
        s['strict_correct']+=row['strict']['passed'];s['correct']+=row['recovered']['passed']
        rows.append(dict(row,question_index=pair[0],condition=pair[1]))
    missing={(i,m) for i in range(32) for m in METHODS}-seen
    expected_missing={tuple(x) for x in new_bundle.get('partial_terminal',{}).get('missing_pairs',[])}
    if missing != expected_missing:raise ValueError('Coverage differs from admitted missing identities')
    for m in METHODS:summary[m]['missing']=sum(method==m for _,method in missing)
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'domain':domain,'summary':summary,'rows':rows,
            'old_report_sha256':old_report_hash,'new_report_sha256':new_report_hash,
            'manual_choice_review_sha256':choice_review_hash,
            'missing_pairs':[list(x) for x in sorted(missing)],
            'policy':'Thinking allowed. Completed correct final answers pass. Cutoffs fail. Strict format separate.',
            'limitations':['32 frozen questions; exploratory, not a full benchmark','Final-boundary extraction without repairs','Bounded CPU test failures do not prove semantic incorrectness']}
    save_checkpoint(PREP/f'merged_{domain}_results.json',result)
    return result


if __name__=='__main__':
    import json
    p=argparse.ArgumentParser();p.add_argument('domain',choices=['coding','math','instruction_following','science'])
    print(json.dumps(merge(p.parse_args().domain)['summary']))
