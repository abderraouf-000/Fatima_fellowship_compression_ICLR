import copy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from transformers import GenerationConfig
from scripts.lfm_decoding_check import NATIVE,generation_config,selected_item
from scripts.launch_lfm_decoding_check import admission,quote,entry,STAGE
from scripts.launch_lfm_protocol_pilot import VERIFIED_RATES

def test_exact_settings_and_unchanged_length():
    native=GenerationConfig(**NATIVE)
    before=copy.deepcopy(native.to_dict())
    result=generation_config(native,GenerationConfig)
    assert all(getattr(result,k)==v for k,v in NATIVE.items())
    assert result.max_new_tokens==2048 and result.num_beams==1 and result.use_cache
    assert native.to_dict()==before

@pytest.mark.parametrize('key',list(NATIVE))
def test_drift_fails(key):
    native=SimpleNamespace(**copy.deepcopy(NATIVE));setattr(native,key,None)
    with pytest.raises(ValueError):generation_config(native,GenerationConfig)

def test_one_frozen_question():
    manifest=json.loads(Path('configs/lfm_protocol_pilot_manifest.json').read_text())
    assert selected_item(manifest)['item_id']=='humaneval_0'
    manifest['items'][0]['user_prompt']='modified'
    with pytest.raises(ValueError):selected_item(manifest)

def test_no_duplicate_or_ambiguous_launch():
    admission({'reservations':{}})
    for record in ({'status':'launched','config':{}},{'status':'complete','config':{'stage':STAGE}}):
        with pytest.raises(ValueError):admission({'reservations':{'x':record}})

def test_whole_lifetime_and_entry():
    q=quote(VERIFIED_RATES)
    assert q.max_runtime_seconds==1800 and q.max_attempts==q.max_containers==1
    assert q.worst_case_usd()<8
    cmd=entry('/results/'+'a'*64,'/calibration/'+'b'*64,123.0)
    assert 'exec "$PILOT_PY" -B /experiment/scripts/lfm_decoding_check.py' in cmd
    assert 'test_lfm_decoding_check.py' in cmd
    assert '--resume' not in cmd

def test_forced_prompt_preserves_original():
    from scripts.lfm_decoding_check import skip_thinking_prompt
    from src.mixed_domain_pruning.calibration import canonical_hash
    tokenizer=lambda text, **kwargs: {'input_ids':[ord(x) for x in text]}
    prompt={'rendered_prompt':'Question\n<think>\n','input_token_ids':[1,2], 'user_prompt':'Question'}
    before=copy.deepcopy(prompt)
    result=skip_thinking_prompt(tokenizer,prompt)
    assert prompt==before
    assert result['rendered_prompt']==prompt['rendered_prompt']+'</think>\n'
    assert result['original_prompt_sha256']==canonical_hash(prompt)
    assert result['reasoning_end_prefilled']
    with pytest.raises(ValueError):skip_thinking_prompt(tokenizer,{'rendered_prompt':'closed </think>'})

@pytest.mark.parametrize('text,reason,complete',[
    ('```python\ndef has_close_elements(numbers, threshold):\n    return False\n```<|im_end|>','eos',True),
    ('unfinished code','token_limit',False),
    ('<think>new reasoning</think>answer<|im_end|>','eos',False),
    ('answer</think><|im_end|>','eos',False),
    ('<|im_end|>','eos',False),
    ('answer<|im_start|>new turn','eos',False),
])
def test_forced_output_never_relabels_raw_text(text,reason,complete):
    from scripts.lfm_decoding_check import check_result
    manifest=json.loads(Path('configs/lfm_protocol_pilot_manifest.json').read_text())
    item=selected_item(manifest)
    result=check_result(item,text,[1,2],reason,1.0,True)
    assert result['raw_text']==text and result['generated_token_ids']==[1,2]
    assert result['extraction']['complete']==complete
    assert result['extraction_boundary_source']=='input_prefill'
    assert result['grading']['correct'] is None
    assert not result['generated_code_executed']

def test_skip_has_separate_admission_and_same_bounds():
    from scripts.launch_lfm_decoding_check import SKIP_STAGE
    admission({'reservations':{'old':{'status':'complete','config':{'stage':STAGE}}}},SKIP_STAGE)
    with pytest.raises(ValueError):
        admission({'reservations':{'old':{'status':'complete','config':{'stage':SKIP_STAGE}}}},SKIP_STAGE)
    assert '--skip-thinking' in entry('/results/a','/calibration/b',123.0,True)
    assert '--skip-thinking' not in entry('/results/a','/calibration/b',123.0)
