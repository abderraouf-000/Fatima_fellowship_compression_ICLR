import pytest
from src.mixed_domain_pruning.efficient_inputs import prepare_domain, import_lfm_response
from src.mixed_domain_pruning.efficient_eval import ResultStore
from src.mixed_domain_pruning.calibration import canonical_hash,token_hash


class Tokenizer:
    chat_template='test'
    def apply_chat_template(self,messages,**kwargs):
        if 'enable_thinking' in kwargs:
            assert kwargs['enable_thinking'] is False
            return messages[0]['content']+'<|turn>model\n<|channel>thought\n<channel|>'
        return messages[0]['content']+'<think>'
    def __call__(self,s,**kw): return {'input_ids':list(s.encode())}
    def decode(self,ids,**kw): return bytes(ids).decode()


def jobs(family):
    item={'id':'a','prompt':'hello'}
    return prepare_domain(domain='math',family=family,model_id=family,revision='a'*40,
        tokenizer=Tokenizer(),template_sha256=canonical_hash('test'),model_config_sha256='b'*64,
        calibration_sha256='c'*64,masks={m:{'0':[0]} for m in ['replaceability','reap','least_frequency']},
        generation={'max_new_tokens':8192},old_items=[item],full_items=[item],
        dataset_revision='d'*40,seconds_per_request=10)


@pytest.mark.parametrize('family',['lfm','gemma4'])
def test_model_native_prompt(family):
    j=jobs(family)
    assert len(j)==4
    rendered=j[0]['requests'][0]['rendered']
    assert rendered.endswith('</think>\n') if family=='lfm' else rendered.endswith('<channel|>')


def test_exact_saved_import_preserves_cutoff(tmp_path):
    j=jobs('lfm')[0];r=j['requests'][0];s=ResultStore(tmp_path,j['binding'])
    meta={k:'a'*64 for k in ['phase_manifest_sha256','masks_sha256','prepared_sha256','evaluation_content_sha256']}
    response=dict(meta,condition='unpruned',domain='math',item_id='a',question_index=0,seed=1234,
                  input_token_sha256=token_hash(r['input_ids']),stop_reason='length',raw_text='untouched')
    import_lfm_response(s,r,response,expected_metadata=meta,old_generation=j['generation'],new_generation=j['generation'])
    assert s.get(r)==response
    with pytest.raises(ValueError):import_lfm_response(s,r,response,expected_metadata=meta,old_generation={},new_generation=j['generation'])
    response['seed']=99
    with pytest.raises(ValueError):import_lfm_response(s,r,response,expected_metadata=meta,old_generation=j['generation'],new_generation=j['generation'])
