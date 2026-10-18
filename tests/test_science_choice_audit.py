import pytest
from scripts.lfm_saved_audit_worker import sole_choice, recovered


@pytest.mark.parametrize('text',[r'\boxed{B}',r'$\boxed{B', '**B**', 'B.', r'\text{B}', '(B)'])
def test_format_only(text):
    assert sole_choice(text)=='B'


@pytest.mark.parametrize('text',['A or B','B because of gravity','The answer is B','BB','E','',r'\boxed{A}\boxed{B}','B'*1000])
def test_no_guessing(text):
    with pytest.raises(ValueError):sole_choice(text)


def test_thinking_allowed_cutoff_fails():
    c={'response':{'domain':'science','raw_text':'reasoning</think>**B**<|im_end|>','stop_reason':'eos'}}
    assert recovered(c)['response']['parsed']['final_text']=='B'
    c['response']['stop_reason']='length'
    with pytest.raises(ValueError):recovered(c)
