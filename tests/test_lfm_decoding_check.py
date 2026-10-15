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
