import copy
import time
from types import SimpleNamespace
import pytest
import torch
from tests.test_lfm_scoring import model
from scripts.lfm_greedy_backend import GreedyBatchBackend
from scripts.prepare_lfm_rauf_match import derive_masks, task_config
from src.mixed_domain_pruning.efficient_eval import identity,ResultStore,run_requests
from src.mixed_domain_pruning.calibration import canonical_hash
from src.mixed_domain_pruning.efficient_workflow import seal_plan,merge

class Tokens:
    pad_token_id=0
    def decode(self,ids,skip_special_tokens=False):
        return ' '.join(map(str,[x for x in ids if not skip_special_tokens or x not in (0,2)]))

def lease(): return dict(approved=True,reservation_recorded=True,provider_hard_deadline_epoch=time.time()+3600)
def settings(**kw):return dict(do_sample=False,max_new_tokens=5,until=[],per_answer_seconds=900,**kw)
def request(i,tokens):return dict(id=str(i),input_ids=tokens,decoded_input=Tokens().decode(tokens),seed=1234)

@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('removed',[0,2,4])
def test_real_lfm_batched_greedy_matches_single_with_padding(model,dtype,removed):
    from contextlib import nullcontext
    from src.mixed_domain_pruning.lfm_scoring import apply_lfm_pruning
    model=model.to(dtype=dtype)
    tok=Tokens(); rows=[request(0,[1,4,5,7]),request(1,[1,9]),request(2,[1,3,6])]
    backend=GreedyBatchBackend(model,tok,settings(),lease())
    context=apply_lfm_pruning(model.model,{2:tuple(range(removed)),3:tuple(range(removed))}) if removed else nullcontext()
    with context:
        batched=backend(rows);single=[backend([r])[0] for r in rows]
    assert [r['raw_output_ids'] for r in batched]==[r['raw_output_ids'] for r in single]
    assert [r['stop_reason'] for r in batched]==[r['stop_reason'] for r in single]

class ScriptedModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.p=torch.nn.Parameter(torch.zeros(1));self.eval()
        self.config=SimpleNamespace(max_position_embeddings=100)
        self.generation_config=SimpleNamespace(eos_token_id=2)
    def generate(self,input_ids,attention_mask,generation_config,stopping_criteria):
        seq=input_ids.clone();done=torch.zeros(len(seq),dtype=torch.bool)
        patterns=[[8,2,9,9,9],[7,6,5,4,3],[4,4,4,4,4]]
        for step in range(generation_config.max_new_tokens):
            nxt=torch.tensor([0 if done[i] else patterns[i][step] for i in range(len(seq))])
            seq=torch.cat([seq,nxt[:,None]],dim=1)
            done|=stopping_criteria(seq,None)
            if done.all():break
        return seq

def test_independent_eos_stop_and_length():
    s=settings();s['until']=['7 6']
    result=GreedyBatchBackend(ScriptedModel(),Tokens(),s,lease())([request(i,[1]) for i in range(3)])
    assert [x['stop_reason'] for x in result]==['eos','stop_sequence','length']
    assert [x['generated_tokens'] for x in result]==[2,2,5]
    assert result[1]['final_text']==''
    assert result[0]['raw_output_ids']==[8,2]

def test_time_cutoff_and_prompt_validation():
    ticks=iter([0,901,902,903,904,905])
    b=GreedyBatchBackend(ScriptedModel(),Tokens(),settings(),lease(),clock=lambda:next(ticks))
    assert b([request(0,[1])])[0]['stop_reason']=='time'
    with pytest.raises(ValueError):GreedyBatchBackend(ScriptedModel(),Tokens(),dict(do_sample=True),lease())
    with pytest.raises(ValueError):GreedyBatchBackend(ScriptedModel(),Tokens(),settings(),lease())([request(0,[1])|{'decoded_input':'wrong'}])

def test_timing_tail_stops_before_provider_deadline_and_preserves_partial():
    ticks=iter([0,0,11,12])
    short=dict(approved=True,reservation_recorded=True,provider_hard_deadline_epoch=70)
    saved=[]
    backend=GreedyBatchBackend(ScriptedModel(),Tokens(),settings(),short,
        clock=lambda:next(ticks),allow_budget_tail=True,on_result=lambda r,v:saved.append(v))
    result=backend([request(0,[1])])[0]
    assert result['stop_reason']=='budget_deadline'
    assert result['raw_output_ids']==[8]
    assert saved and saved[0]['stop_reason']=='budget_deadline'

def test_timing_tail_does_not_change_completed_generation():
    rows=[request(0,[1]),request(1,[1,4])]
    strict=GreedyBatchBackend(ScriptedModel(),Tokens(),settings(),lease())(rows)
    tail=GreedyBatchBackend(ScriptedModel(),Tokens(),settings(),lease(),allow_budget_tail=True)(rows)
    assert [r['raw_output_ids'] for r in tail]==[r['raw_output_ids'] for r in strict]
    assert [r['stop_reason'] for r in tail]==[r['stop_reason'] for r in strict]

def test_both_ratios_rank_ties_and_zero_observations():
    stats={'layers':{'2':{'counts':[0]+[1]*63,'sums':{'reap':[0]+[2]*63,'replaceability_only':[0]+[3]*63}}}}
    masks25=derive_masks(stats,.25);masks50=derive_masks(stats,.5)
    for method in masks25:
        assert masks25[method]['2']==list(range(16))
        assert masks50[method]['2']==list(range(32))

def test_ratio_cache_and_merge_separation(tmp_path):
    jobs=[]
    for ratio in (.25,.5):
        removed={'2':list(range(int(64*ratio)))}
        b=identity(model_id='lfm',revision='a'*40,domain='math',method='reap',
            mask_sha256=canonical_hash(removed),calibration_sha256='b'*64,protocol_sha256='c'*64,pruning_fraction=ratio)
        r=request(0,[1]);store=ResultStore(tmp_path/'answers',b)
        store.put(r,dict(stop_reason='length'))
        jobs.append(dict(binding=b,removed=removed,requests=[r],estimated_seconds_per_request=1))
    plan=seal_plan(jobs,workers=1)
    rows=merge(plan,tmp_path)['rows']
    assert len(rows)==2 and {r['pruning_fraction'] for r in rows}=={.25,.5}
    assert all(r['cutoffs']==1 for r in rows)

def test_upstream_yaml_never_imports_function(tmp_path):
    file=tmp_path/'task.yaml';file.write_text('task: test\nprocess_results: !function dangerous.execute\n')
    assert task_config(file)['process_results']=={'upstream_function':'dangerous.execute'}

def test_batched_resume_preserves_original_order(tmp_path):
    b=identity(model_id='lfm',revision='a'*40,domain='math',method='unpruned',mask_sha256=canonical_hash({}),calibration_sha256='b'*64,protocol_sha256='c'*64,pruning_fraction=0)
    store=ResultStore(tmp_path,b);rows=[request(0,[1]),request(1,[1,3,5])]
    backend=GreedyBatchBackend(ScriptedModel(),Tokens(),settings(),lease())
    first=run_requests(rows,store,backend,lease(),batch_size=2)
    backend.model.generate=lambda **kw:pytest.fail('Resume regenerated saved output')
    assert run_requests(rows,store,backend,lease(),batch_size=2)==first

def test_function_registration_requires_new_approval():
    from scripts.lfm_rauf_deployment import function_spec,validate_approval
    spec=function_spec()
    assert spec['retries']==0 and spec['startup_timeout']==600 and spec['single_use_containers']
    with pytest.raises(PermissionError):validate_approval({}, {}, spec,3.2012,10)
    approval=dict(approved=True,plan_sha256=canonical_hash({}),spec_sha256=canonical_hash(spec),reservation_id='test-only',reservation_recorded=True,
        tested_pushed_source=True,image_preexisting_verified=True,provider_limits_verified=True,live_state_checked=True,
        reserved_usd=15,approved_max_usd=15)
    assert validate_approval({},approval,spec,3.2012,10)<15
    with pytest.raises(PermissionError):validate_approval({},dict(approval,reserved_usd=1),spec,3.2012,10)

def test_coding_assembly_is_exact_and_execution_gate_closed():
    from scripts.lfm_rauf_grading import coding_case,grade
    request={'id':'fixture','example':{'raw':{'prompt':'def f():\n','test':'assert f()==1','entry_point':'f'}}}
    response={'stop_reason':'stop_sequence','final_text':'    return 1'}
    case=coding_case(request,response)
    assert case['code']=='def f():\n    return 1' and case['test']=='assert f()==1'
    with pytest.raises(RuntimeError):grade({'domain':'coding'},request,response,isolated=False)
    with pytest.raises(ValueError):coding_case(request,dict(response,stop_reason='length'))

def test_compact_hydration_checks_hash_and_slice(tmp_path):
    from scripts.plan_lfm_rauf_match import hydrate
    from src.mixed_domain_pruning.artifacts import save_checkpoint
    payload={'protocol_sha256':'a'*64,'requests':[{'id':'a'},{'id':'b'}]}
    digest=save_checkpoint(tmp_path/'input.json',payload)
    job={'binding':{'protocol_sha256':'a'*64},'requests_file':{'path':'input.json','sha256':digest},'request_slice':[1,2]}
    assert hydrate(job,tmp_path)['requests']==[{'id':'b'}]
    with pytest.raises(ValueError):hydrate(dict(job,request_slice=[0,3]),tmp_path)
    with pytest.raises(ValueError):hydrate(dict(job,requests_file={'path':'input.json','sha256':'b'*64}),tmp_path)

def test_official_instruction_aggregation_not_average_of_averages():
    from scripts.lfm_rauf_grading import aggregate_metrics
    grades=[{'grading_policy_sha256':'a','metrics':{'inst_level_strict_acc':[True]}},
            {'grading_policy_sha256':'a','metrics':{'inst_level_strict_acc':[False,False,False]}}]
    assert aggregate_metrics(grades)['metrics']['inst_level_strict_acc']==.25

def test_local_weight_manifest_cannot_skip_index_or_changed_bytes(tmp_path):
    from scripts.lfm_rauf_worker import verify_model_files
    import hashlib
    names=['config.json','tokenizer.json','tokenizer_config.json','model.safetensors']
    files={}
    for name in names:
        (tmp_path/name).write_bytes(b'fixed synthetic fixture, not model weights')
        files[name]=hashlib.sha256((tmp_path/name).read_bytes()).hexdigest()
    manifest={'revision':'a'*40,'files':files}
    verify_model_files(tmp_path,manifest,'a'*40)
    (tmp_path/'model.safetensors.index.json').write_text('{}')
    with pytest.raises(ValueError):verify_model_files(tmp_path,manifest,'a'*40)

def test_finished_rows_are_saved_before_a_later_batch_crash(tmp_path):
    class Interrupted(ScriptedModel):
        def generate(self,input_ids,attention_mask,generation_config,stopping_criteria):
            seq=torch.cat([input_ids,torch.tensor([[2],[7]])],dim=1)
            stopping_criteria(seq,None)
            raise RuntimeError('simulated provider interruption')
    b=identity(model_id='lfm',revision='a'*40,domain='math',method='unpruned',mask_sha256=canonical_hash({}),calibration_sha256='b'*64,protocol_sha256='c'*64,pruning_fraction=0)
    store=ResultStore(tmp_path,b);rows=[request(0,[1]),request(1,[1])]
    backend=GreedyBatchBackend(Interrupted(),Tokens(),settings(),lease(),on_result=store.put)
    with pytest.raises(RuntimeError):backend(rows)
    assert store.get(rows[0])['stop_reason']=='eos' and store.get(rows[1]) is None
