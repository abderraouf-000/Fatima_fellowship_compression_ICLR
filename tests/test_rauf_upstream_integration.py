"""Real pinned lm_eval integration, tiny CPU models / fixed fixtures only."""
import os
from pathlib import Path
import math
import pytest
import torch
from tests.test_lfm_scoring import model

HARNESS=os.environ.get('LFM_HARNESS_ROOT')
pytestmark=pytest.mark.skipif(not HARNESS,reason='Set LFM_HARNESS_ROOT and pinned dependency PYTHONPATH')

def test_real_hflm_likelihood_batch_parity(model,monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    from lm_eval.models.huggingface import HFLM
    from lm_eval.api.instance import Instance
    import socket
    monkeypatch.setattr(socket.socket,'connect',lambda *a,**k: (_ for _ in ()).throw(AssertionError('Network forbidden')))
    inner=Tokenizer(WordLevel({'[PAD]':0,'[BOS]':1,'[EOS]':2,'[UNK]':3,'question':4,'answer':5,'one':6,'two':7},unk_token='[UNK]'))
    inner.pre_tokenizer=Whitespace()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=inner,pad_token='[PAD]',bos_token='[BOS]',eos_token='[EOS]',unk_token='[UNK]')
    req=[Instance(request_type='loglikelihood',doc={},arguments=(s,t),idx=i)
         for i,(s,t) in enumerate([('question',' answer'),('question one',' two')])]
    one=HFLM(pretrained=model,tokenizer=tokenizer,batch_size=1,device='cpu',max_length=128)
    many=HFLM(pretrained=model,tokenizer=tokenizer,batch_size=2,device='cpu',max_length=128)
    a=one.loglikelihood(req);b=many.loglikelihood(req)
    assert len(a)==len(b)==2
    for x,y in zip(a,b):assert math.isclose(x[0],y[0],rel_tol=1e-5,abs_tol=1e-5) and x[1]==y[1]

def test_official_prompt_construction_without_network_or_code_execution(monkeypatch):
    from scripts.export_lfm_rauf_inputs import prompt_task
    import socket
    monkeypatch.setattr(socket.socket,'connect',lambda *a,**k: (_ for _ in ()).throw(AssertionError('Network forbidden')))
    task,rows=prompt_task('coding',HARNESS,[{'prompt':'def add(a,b):\n    ','test':'unused','entry_point':'add'}])
    assert task.fewshot_context(rows[0],0,apply_chat_template=False)=='def add(a,b):\n    '
    task,rows=prompt_task('math',HARNESS,[{'problem':'What is 1+1?','answer':'2','solution':'\\boxed{2}'}])
    context=task.fewshot_context(rows[0],4,apply_chat_template=False)
    assert context.count('Problem:')==5 and context.endswith('Solution:')
    assert 'What is 1+1?' in context and '\\boxed{2}' not in context

def test_actual_evaluator_aggregates_local_official_arc(monkeypatch):
    from scripts.export_lfm_rauf_inputs import prompt_task
    from lm_eval.api.model import LM
    from lm_eval import evaluator
    import socket
    monkeypatch.setattr(socket.socket,'connect',lambda *a,**k: (_ for _ in ()).throw(AssertionError('Network forbidden')))
    rows=[{'question':'Which?', 'choices':{'label':['A','B'],'text':['yes','no']},'answerKey':'A'}]*2
    task,_=prompt_task('science',HARNESS,rows)
    class FixtureLM(LM):
        def loglikelihood(self,requests):return [(0.0 if r.args[1].strip()=='yes' else -10.0,True) for r in requests]
        def generate_until(self,requests):raise AssertionError('MC must not generate')
        def loglikelihood_rolling(self,requests):raise AssertionError('Not needed')
    result=evaluator.simple_evaluate(model=FixtureLM(),tasks=[task],num_fewshot=0,
        bootstrap_iters=0,log_samples=True,confirm_run_unsafe_code=False)
    assert result['results']['arc_challenge']['acc,none']==1.0
    assert result['results']['arc_challenge']['acc_norm,none']==1.0
    assert len(result['samples']['arc_challenge'])==2
    from lm_eval.tasks import TaskManager
    task_fast,_=prompt_task('science',HARNESS,rows)
    fast=evaluator.simple_evaluate(model=FixtureLM(),tasks=[task_fast],num_fewshot=0,
        task_manager=TaskManager(include_defaults=False),
        bootstrap_iters=0,log_samples=True,confirm_run_unsafe_code=False)
    assert fast['samples']==result['samples']
    assert fast['results']==result['results']

def test_matched_choices_full_bridge_is_serializable(model,monkeypatch,tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    from scripts.export_lfm_rauf_inputs import prompt_task
    from scripts.efficient_harness_backend import matched_choices
    from src.mixed_domain_pruning.artifacts import save_checkpoint,read_checkpoint
    import socket
    inner=Tokenizer(WordLevel({'[PAD]':0,'[BOS]':1,'[EOS]':2,'[UNK]':3,'Question':4,'Answer':5,'yes':6,'no':7},unk_token='[UNK]'))
    inner.pre_tokenizer=Whitespace()
    tok=PreTrainedTokenizerFast(tokenizer_object=inner,pad_token='[PAD]',bos_token='[BOS]',eos_token='[EOS]',unk_token='[UNK]')
    raw={'question':'Which?', 'choices':{'label':['A','B'],'text':['yes','no']},'answerKey':'A'}
    task,docs=prompt_task('science',HARNESS,[raw])
    prompt=task.fewshot_context(docs[0],0,apply_chat_template=False)
    requests=[dict(dataset_index=17,example={'raw':raw},input_ids=tok(prompt,add_special_tokens=False)['input_ids'])]
    monkeypatch.setattr(socket.socket,'connect',lambda *a,**k: (_ for _ in ()).throw(AssertionError('Network forbidden')))
    results=matched_choices(model,tok,domain='science',requests=requests,harness_root=HARNESS,batch_size=2)
    assert results[0]['harness_sample']['doc_id']==17
    save_checkpoint(tmp_path/'sample.json',results[0])
    assert read_checkpoint(tmp_path/'sample.json')[0]==results[0]
