import copy
import json
from pathlib import Path
import pytest
from scripts.lfm_decoding_check import full_items, check_result, CONDITIONS
from scripts.launch_lfm_decoding_check import admission, FULL_STAGE, quote, entry
from scripts.launch_lfm_protocol_pilot import VERIFIED_RATES
from src.mixed_domain_pruning.calibration import canonical_hash

def manifest():
    return json.loads(Path('configs/lfm_humaneval_manifest.json').read_text())

def test_all_tasks_conditions_frozen():
    items = full_items(manifest())
    assert len(items) == 164
    keys = [i['item_id']+'__'+c for i in items for c in CONDITIONS]
    assert len(keys) == len(set(keys)) == 656
    assert keys[:4] == ['humaneval_0__'+c for c in CONDITIONS]

@pytest.mark.parametrize('change', ['prompt', 'task', 'sampling', 'source', 'subset'])
def test_no_manifest_drift_even_rehashed(change):
    m = manifest()
    if change == 'prompt': m['items'][5]['user_prompt'] += 'extra'
    if change == 'task': m['items'][5]['grader']['reference'] = ''
    if change == 'sampling': m['generation']['temperature'] = 1
    if change == 'source': m['source_revision'] = 'a'*40
    if change == 'subset': m['items'].pop()
    m.pop('manifest_sha256')
    m['manifest_sha256'] = canonical_hash(m)
    with pytest.raises(ValueError): full_items(m)

def test_pilot_prompts_and_graders_identical():
    full = {i['item_id']:i for i in full_items(manifest())}
    pilot = json.loads(Path('configs/lfm_protocol_pilot_manifest.json').read_text())
    for item in pilot['items']:
        if item['domain'] == 'coding':
            for key in ('user_prompt', 'prompt_sha256', 'row_sha256'):
                assert full[item['item_id']][key] == item[key]
            for key in ('kind', 'reference', 'entry_point', 'evaluator_revision'):
                assert full[item['item_id']]['grader'][key] == item['grader'][key]

@pytest.mark.parametrize('index', range(164))
def test_all_extract_without_execution(index):
    item = full_items(manifest())[index]
    text = 'def '+item['grader']['entry_point']+'(*args, **kwargs):\n    return None\n<|im_end|>'
    result = check_result(item, text, [1,124900], 'eos', 1, True)
    assert result['extraction']['complete']
    assert result['grading']['correct'] is None
    assert result['raw_text'] == text
    assert result['generated_code_executed'] is False
    cutoff = check_result(item, text, [1], 'token_limit', 1, True)
    assert not cutoff['extraction']['complete']

def test_full_budget_and_separate_duplicate_gate():
    q = quote(VERIFIED_RATES, 21600)
    assert q.max_runtime_seconds == 21600 and q.max_attempts == q.max_containers == 1
    assert q.worst_case_usd() < 52
    admission({'reservations': {}}, FULL_STAGE)
    with pytest.raises(ValueError):
        admission({'reservations': {'x': {'status': 'complete','config': {'stage': FULL_STAGE}}}}, FULL_STAGE)
    with pytest.raises(ValueError):
        admission({'reservations': {'x': {'status': 'launched','config': {}}}}, FULL_STAGE)
    command = entry('/results/a','/calibration/b',123,True,True)
    assert '--full-humaneval' in command and '--skip-thinking' in command

def test_deadline_supports_full_run_without_relaxing_calibration():
    from scripts.lfm_mixed_calibration import Deadline, DeadlineReached
    from scripts.lfm_decoding_check import main
    from types import SimpleNamespace
    assert Deadline(21600,clock=lambda:0,max_lifetime_seconds=21600).remaining()==21540
    with pytest.raises(ValueError): Deadline(21600,clock=lambda:0)
    with pytest.raises(ValueError): Deadline(21601,clock=lambda:0,max_lifetime_seconds=21600)
    with pytest.raises(ValueError): Deadline(21600,clock=lambda:0,max_lifetime_seconds=21601)
    with pytest.raises(DeadlineReached): Deadline(50,clock=lambda:0).require()

def test_retry_only_exact_terminated_failure_once():
    from scripts.launch_lfm_decoding_check import FAILED_FULL
    record={'status':'complete','resources_terminated':True,'config':{'stage':FULL_STAGE}}
    admission({'reservations':{FAILED_FULL:record}},FULL_STAGE,True)
    for records in ({}, {'different':record}, {FAILED_FULL:record,'second':record},
                    {FAILED_FULL:{**record,'resources_terminated':False}}):
        with pytest.raises(ValueError): admission({'reservations':records},FULL_STAGE,True)

def test_actual_full_entry_passes_six_hour_deadline(monkeypatch):
    import time
    from types import SimpleNamespace
    from scripts import lfm_decoding_check as runner
    class ReachedOutput(Exception): pass
    def output(_): raise ReachedOutput()
    monkeypatch.setattr(runner,'resolve_output',output)
    with pytest.raises(ReachedOutput):
        runner.main(SimpleNamespace(full_humaneval=True,skip_thinking=True,
                                   deadline=time.time()+21600-120,output='unused'))
