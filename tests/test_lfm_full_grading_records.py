"""No generated program execution: response parsing and identity tests only."""
import copy
import json
from pathlib import Path
import pytest
from scripts.lfm_full_grading_records import prepare_case, validate_attempt_schedule, verify_record_summary
from scripts.lfm_decoding_check import check_result
from src.mixed_domain_pruning.calibration import canonical_hash

MANIFEST = json.loads((Path(__file__).resolve().parents[1]/'configs/lfm_humaneval_manifest.json').read_text())


def response(reason='eos', text='def has_close_elements(numbers, threshold):\n    return False'):
    r = check_result(MANIFEST['items'][0], text, [124900], reason, 1.0, True)
    r.update(condition='unpruned', item_id='humaneval_0',
             mask_sha256=canonical_hash({}), prompt_sha256=canonical_hash({}))
    return r


def prepare(r, **kw):
    return prepare_case(MANIFEST, 'humaneval_0', 'unpruned', r, {}, {}, **kw)


def test_exact_program_and_original_test_binding():
    r = response(); c, status = prepare(r)
    assert status == 'ready_for_isolated_grading'
    assert c['code'] == r['coding']['code']
    assert c['test'] == MANIFEST['items'][0]['grader']['reference']
    assert c['response_sha256'] == canonical_hash(r)


@pytest.mark.parametrize('key,value', [('raw_text','changed'), ('prompt_sha256','x'),
    ('mask_sha256','x'), ('generated_tokens_sha256','x'), ('condition','reap'),
    ('elapsed_seconds',float('nan')), ('generated_token_ids',[True]),
    ('generated_token_ids',[1]*2049)])
def test_tampered_response_rejected(key,value):
    r=response(); r[key]=value
    with pytest.raises(ValueError): prepare(r)


def test_cutoff_and_interrupted_not_admitted():
    r=response('token_limit'); assert prepare(r)[0] is None
    r=check_result(MANIFEST['items'][0], 'partial', [1], 'time_cutoff', 1.0, True)
    assert prepare(r, interrupted=True) == (None, 'interrupted')


def test_frozen_manifest_tamper_rejected():
    m=copy.deepcopy(MANIFEST); m['items'][0]['grader']['reference']='changed'
    with pytest.raises(ValueError):
        prepare_case(m,'humaneval_0','unpruned',response(),{}, {})


def test_partial_schedule_preserves_omissions():
    keys=['humaneval_0__'+c for c in MANIFEST['conditions']]
    status=dict(maximum_attempts=656, generated_code_executed=False,
                status='failed_or_deadline', records={k:{'state':'finished'} for k in keys})
    attempted, missing=validate_attempt_schedule(MANIFEST,status,keys)
    assert attempted==keys and len(missing)==652
    with pytest.raises(ValueError): validate_attempt_schedule(MANIFEST,status,keys[:-1])
    status['status']='complete'
    with pytest.raises(ValueError): validate_attempt_schedule(MANIFEST,status,keys)
    status['status']='failed_or_deadline'; status['records'][keys[0]]['state']='interrupted'
    with pytest.raises(ValueError): validate_attempt_schedule(MANIFEST,status,keys)
    status['records'][keys[0]]['state']='inflight'
    with pytest.raises(ValueError): validate_attempt_schedule(MANIFEST,status,keys)


def test_status_summary_checked():
    r=response()
    summary=dict(state='finished',finish_reason='eos',tokens=1,seconds=1.0,final_answer=True)
    verify_record_summary(summary,r)
    for key,value in [('tokens',2),('seconds',2.0),('final_answer',False)]:
        changed={**summary,key:value}
        with pytest.raises(ValueError): verify_record_summary(changed,r)
