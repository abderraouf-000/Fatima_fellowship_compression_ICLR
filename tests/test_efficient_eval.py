import copy
import time
import pytest
from src.mixed_domain_pruning.efficient_eval import (
    identity, ResultStore, run_requests, import_compatible, freeze_full_items,
    shards, require_time, pruning_context)
from scripts.efficient_harness_backend import choice_call_options, context_limit
from types import SimpleNamespace


def test_native_text_context_limit():
    assert context_limit(SimpleNamespace(max_position_embeddings=32000)) == 32000
    assert context_limit(SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=128000))) == 128000
    with pytest.raises(ValueError):
        context_limit(SimpleNamespace())


def binding(domain='science',method='unpruned'):
    return identity(model_id='LiquidAI/LFM2.5-24B-A2B',revision='a'*40,domain=domain,
        method=method,mask_sha256='b'*64,calibration_sha256='c'*64,protocol_sha256='d'*64)


def lease():
    return dict(approved=True,reservation_recorded=True,provider_hard_deadline_epoch=time.time()+3600)


def test_resume_and_immutable(tmp_path):
    store=ResultStore(tmp_path,binding());requests=[{'id':i} for i in range(5)];calls=[]
    def backend(batch):calls.extend(batch);return [{'score':r['id']} for r in batch]
    first=run_requests(requests,store,backend,lease(),batch_size=2)
    assert len(calls)==5
    assert run_requests(requests,store,backend,lease(),batch_size=2)==first
    assert len(calls)==5
    with pytest.raises(ValueError):store.put(requests[0],{'score':999})


def test_failure_keeps_prior_batch_no_retry(tmp_path):
    store=ResultStore(tmp_path,binding());requests=[{'id':i} for i in range(3)];calls=[]
    def backend(batch):
        calls.append(batch)
        if len(calls)==2:raise RuntimeError('OOM')
        return [{'score':1}]*len(batch)
    with pytest.raises(RuntimeError):run_requests(requests,store,backend,lease(),batch_size=2)
    assert len(calls)==2 and store.get(requests[0]) is not None and store.get(requests[2]) is None


@pytest.mark.parametrize('field',['method','model_id','revision','mask_sha256','protocol_sha256','calibration_sha256','mode'])
def test_cache_namespaces_and_import_reject(tmp_path,field):
    original=binding();changed=copy.deepcopy(original);changed[field]='different'
    first=ResultStore(tmp_path,original);second=ResultStore(tmp_path,changed)
    first.put({'id':1},{'stop_reason':'length'})
    assert second.get({'id':1}) is None
    with pytest.raises(ValueError):import_compatible(second,{'id':1},{'stop_reason':'length'},original,{'id':1})


def test_cutoff_is_reused_not_retried(tmp_path):
    store=ResultStore(tmp_path,binding('math'));request={'id':1,'seed':1234}
    import_compatible(store,request,{'stop_reason':'length'},store.binding,request)
    def fail(_):raise AssertionError('Must not regenerate a cutoff')
    assert run_requests([request],store,fail,lease(),batch_size=1)[0]['stop_reason']=='length'
    with pytest.raises(ValueError):run_requests([request],store,fail,lease(),batch_size=2)


def test_full_export_preserves_old_indices_and_seeds():
    old=[{'id':'b','prompt':'b'},{'id':'a','prompt':'a'}]
    full=[old[1],{'id':'c','prompt':'c'},old[0]]
    rows=freeze_full_items(old,full)
    assert [r['example']['id'] for r in rows]==['b','a','c']
    assert [r['seed'] for r in rows]==[1234,1235,1236]
    assert sum(shards(rows,2),[])==rows
    with pytest.raises(ValueError):freeze_full_items(old,[{'id':'b','prompt':'changed'},old[1]])
    with pytest.raises(ValueError):freeze_full_items(old,full+full)


@pytest.mark.parametrize('patch',[{'approved':False},{'reservation_recorded':False},{'provider_hard_deadline_epoch':0}])
def test_unapproved_or_expired_refused(patch):
    l=lease();l.update(patch)
    with pytest.raises((PermissionError,TimeoutError)):require_time(l,900)


def test_official_mc_options():
    opts=choice_call_options('science','a'*40,[0,2],'cache',4)
    assert opts['tasks']==[{'include':'lm_eval/tasks/arc/arc_challenge.yaml','task':'arc_challenge','dataset_kwargs':{'revision':'a'*40}}]
    assert opts['samples']=={'arc_challenge':[0,2]}
    assert opts['limit'] is None and opts['num_fewshot'] is None
    assert opts['confirm_run_unsafe_code'] is False and opts['apply_chat_template'] is False
    assert 'gen_kwargs' not in opts
    with pytest.raises(ValueError):choice_call_options('coding','a'*40,[0],'cache')
    with pytest.raises(ValueError):choice_call_options('science','main',[0],'cache')
    with pytest.raises(ValueError):choice_call_options('science','a'*40,[0,0],'cache')


def test_cross_model_mask_forbidden():
    with pytest.raises(ValueError):
        with pruning_context(None,'gemma4',{},calibration_model_id='lfm',model_id='gemma'):
            pass


def test_duplicate_requests_refused_before_backend(tmp_path):
    with pytest.raises(ValueError):run_requests([{'id':0}]*2,ResultStore(tmp_path,binding()),None,lease())
