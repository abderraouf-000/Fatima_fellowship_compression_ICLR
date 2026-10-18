import pytest
from scripts.lfm_saved_audit_worker import recovered

def case(text,domain='math',stop='eos'):
    return {'response':{'raw_text':text,'domain':domain,'stop_reason':stop,'parsed':{'status':'ambiguous_reasoning_end'}}}

def test_boundary():
    c=case('reasoning</think>\\boxed{2}<|im_end|>')
    assert recovered(c)['response']['parsed']['final_text']=='\\boxed{2}'
    assert c['response']['parsed']['status']=='ambiguous_reasoning_end'

@pytest.mark.parametrize('text,stop',[('x</think>','eos'),('x</think>A','length'),('x</think><think>A','eos')])
def test_refuse(text,stop):
    with pytest.raises(ValueError):recovered(case(text,stop=stop))

def test_exact_code():
    code='def f():\n    return 1'
    assert recovered(case('Analysis</think>Here:\n```python\n'+code+'\n```<|im_end|>','coding'))['response']['parsed']['final_text']==code

def test_multiple_blocks():
    with pytest.raises(ValueError):recovered(case('```python\na=1\n```\n```python\nb=2\n```','coding'))

@pytest.mark.parametrize('domain',['coding','math','instruction_following'])
def test_final_cohort_preserves_initial_paths(domain):
    from scripts.launch_lfm_saved_audit import audit_paths
    initial=audit_paths(domain,'v1')
    final=audit_paths(domain,'v1','final')
    assert initial[0]==f'saved_audit_{domain}_v1'
    assert initial[1].name==f'audit_{domain}_bundle.json'
    assert final[0]==f'saved_audit_{domain}_final_v1'
    assert final[1].name==f'audit_{domain}_final_bundle.json'
    assert final[2].name==f'audit_{domain}_final_verified.json'
    assert not set(initial)&set(final)

def test_invalid_cohorts_rejected():
    from scripts.launch_lfm_saved_audit import audit_paths
    with pytest.raises(ValueError):audit_paths('coding','v1','../bad')
    with pytest.raises(ValueError):audit_paths('dependencies','v1','final')
