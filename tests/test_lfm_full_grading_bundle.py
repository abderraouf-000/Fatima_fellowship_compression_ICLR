"""Synthetic bundle admission tests. No pretrained loading/program execution."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts import lfm_full_grading_bundle as b
from scripts.lfm_decoding_check import NATIVE, check_result
from src.mixed_domain_pruning.artifacts import save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash


class Tokenizer:
    chat_template = 'fixed-test-template'
    def apply_chat_template(self, messages, **kw):
        return messages[0]['content']+'<think>'
    def __call__(self, text, **kw):
        return {'input_ids':[ord(c) for c in text]}


class Generation:
    def __init__(self, **kw): self.__dict__.update(kw)
    def to_dict(self): return vars(self)


def fixture(tmp_path):
    m=json.loads((Path(__file__).resolve().parents[1]/'configs/lfm_humaneval_manifest.json').read_text())
    masks={'conditions':{c:{} for c in m['conditions']}}
    original=tmp_path/'original.json'; save_checkpoint(original,masks)
    config={'readiness':{'model_revision':m['model_revision']},'native_generation':NATIVE,
            'old_artifacts':{'masks.json':hashlib.sha256(original.read_bytes()).hexdigest()}}
    reservation={'status':'complete','resources_terminated':True,'config':config,
                 'app_id':'app','call_id':'sandbox'}
    launch={'configuration':canonical_hash(config),'app_id':'app','sandbox_id':'sandbox','deadline_epoch':100}
    prompts=b.render_prompts(Tokenizer(),m['items'])
    for k,p in prompts['prompts'].items(): prompts['prompts'][k]=b.skip_thinking_prompt(Tokenizer(),p)
    model={'model_type':'test'}
    generation=b.generation_config(SimpleNamespace(**NATIVE),Generation).to_dict()
    result=check_result(m['items'][0],'def has_close_elements(numbers, threshold):\n    return False',[124900],'eos',1,True)
    result.update(condition='unpruned',item_id='humaneval_0',mask_sha256=canonical_hash({}),
                  prompt_sha256=canonical_hash(prompts['prompts']['humaneval_0']))
    docs={'protocol.json':{'source':{'schema_version':1,'payload':config,'payload_sha256':canonical_hash(config)},
        'items':m['items'],'conditions':m['conditions'],'max_new_tokens':2048,'seed':1234,
        'pruned_ratio':0.5,'reasoning_end_prefilled':True,'purpose':'full_humaneval_forced_reasoning_skip','native_settings':NATIVE},
        'runtime.json':{'runtime':b.EXPECTED_RUNTIME,'model':model,'native_generation':NATIVE,'generation':generation},
        'prompts.json':prompts,'masks.json':masks,
        'status.json':{'deadline_epoch':100,'maximum_attempts':656,'generated_code_executed':False,
            'status':'failed_or_deadline','records':{'humaneval_0__unpruned':{
                'state':'finished','finish_reason':'eos','seconds':1,'tokens':1,'final_answer':True}}},
        'humaneval_0__unpruned.json':result}
    return m,reservation,launch,model,original,docs


def admit(tmp_path, values):
    m,r,l,model,original,docs=values
    root=tmp_path/'bundle';root.mkdir()
    for name,payload in docs.items(): save_checkpoint(root/name,payload)
    return b.build_job(root,m,r,l,model,original,tokenizer=Tokenizer(),generation_factory=Generation)


def test_valid_partial_bundle_and_omissions(tmp_path):
    job,report=admit(tmp_path,fixture(tmp_path))
    assert len(job['cases'])==1 and len(report['omissions'])==655
    assert report['correctness_evaluated'] is False


@pytest.mark.parametrize('change',['runtime','model','generation','prompt','token','mask','source','deadline','record','extra'])
def test_resealed_tampering_rejected(tmp_path,change):
    values=fixture(tmp_path); docs=values[-1]
    # Mutate and re-seal, so checksums alone cannot make these tests pass.
    if change=='runtime': docs['runtime.json']['runtime']={}
    elif change=='model': docs['runtime.json']['model']={'model_type':'other'}
    elif change=='generation': docs['runtime.json']['generation']['temperature']=0.9
    elif change=='prompt': docs['prompts.json']['prompts']['humaneval_0']['rendered_prompt']='changed'
    elif change=='token': docs['prompts.json']['prompts']['humaneval_0']['input_token_ids']=[1]
    elif change=='mask': docs['masks.json']={'conditions':{}}
    elif change=='source': docs['protocol.json']['source']['payload_sha256']='f'*64
    elif change=='deadline': docs['status.json']['deadline_epoch']=99
    elif change=='record': docs['status.json']['records']['humaneval_0__unpruned']['tokens']=2
    elif change=='extra': docs['extra.json']={}
    with pytest.raises(ValueError): admit(tmp_path,values)


def test_active_run_cannot_be_admitted(tmp_path):
    v=fixture(tmp_path); v[1]['resources_terminated']=False
    with pytest.raises(ValueError): admit(tmp_path,v)
