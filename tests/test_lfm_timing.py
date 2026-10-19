from pathlib import Path
from scripts.lfm_timing_worker import selected_jobs
from scripts.launch_lfm_timing import STUDY

def test_missing_timing_sensitivity_is_explicit_and_domain_specific():
    from scripts.summarize_lfm_timing import missing_condition_sensitivity
    jobs=[dict(job=dict(binding=dict(domain='math',method=m,pruning_fraction=r)))
          for m,r in [('unpruned',0),('reap',.5),('reap',.25)]]
    rows=[dict(domain='math',method='unpruned',ratio=0,batch8_seconds=10),
          dict(domain='math',method='reap',ratio=.5,batch8_seconds=20)]
    low,high,missing=missing_condition_sensitivity(jobs,rows,8)
    assert len(missing)==1 and missing[0]['ratio']==.25
    assert low[-1]['batch8_seconds']==10 and high[-1]['batch8_seconds']==20
    assert missing_condition_sensitivity(jobs,[],8) is None
    assert len(rows)==2

def test_complete_unpaired_block_can_support_only_its_own_batch_projection():
    import copy
    import pytest
    from scripts.summarize_lfm_timing import admitted_batch_rows
    binding=dict(mode='generation',domain='math',method='unpruned',pruning_fraction=0)
    requests=[dict(id=str(i),input_ids=[1]) for i in range(8)]
    jobs=[dict(job=dict(binding=binding),requests=requests)]
    block=dict(binding=binding,batch_size=8,request_ids=[r['id'] for r in requests],
        results=[dict(stop_reason='eos') for _ in range(8)],wall_seconds=10)
    blocks=[(block,Path('/evidence/timing_15_v6/recovered'))]
    rows=admitted_batch_rows(blocks,jobs,8,True)
    assert len(rows)==1 and rows[0]['batch8_seconds']==10
    assert 'batch1_seconds' not in rows[0]
    assert admitted_batch_rows(blocks,jobs,1,True)==[]
    wrong=copy.deepcopy(block);wrong['results'][0]['stop_reason']='budget_deadline'
    with pytest.raises(ValueError):admitted_batch_rows([(wrong,blocks[0][1])],jobs,8,True)
    wrong=copy.deepcopy(block);wrong['request_ids'][0]='unknown'
    with pytest.raises(ValueError):admitted_batch_rows([(wrong,blocks[0][1])],jobs,8,True)

def test_optimization_audit_does_not_conflate_batch_or_condition_changes():
    import copy
    import pytest
    from scripts.audit_lfm_timing_optimization import compare_blocks
    before=dict(binding={'condition':'a'},batch_size=8,request_ids=list(range(8)),
        results=[{'harness_sample':{'acc':1}}]*8,wall_seconds=20)
    after=copy.deepcopy(before)
    after.update(timing_variant='prepared_task_index',wall_seconds=10)
    assert compare_blocks(before,after)['exact_sample_matches']==8
    after['results'][0]={'harness_sample':{'acc':0}}
    assert compare_blocks(before,after)['exact_sample_matches']==7
    after['batch_size']=1
    with pytest.raises(ValueError):compare_blocks(before,after)
    after['batch_size']=8
    after['binding']={'condition':'b'}
    with pytest.raises(ValueError):compare_blocks(before,after)

def test_domain_cost_projection_counts_baseline_once_and_both_ratios():
    import pytest
    from scripts.summarize_lfm_timing import domain_projection_hours
    protocol={'domains':{'math':{'mode':'generation','full_questions':500}}}
    rows=[dict(domain='math',batch1_seconds=80,batch8_seconds=20) for _ in range(7)]
    row=domain_projection_hours(protocol,rows)[0]
    assert row['total_evaluations']==3500
    assert row['batch8_gpu_hours_before_margin_and_startup']==pytest.approx(8750/3600)
    with pytest.raises(ValueError):domain_projection_hours(protocol,rows[:-1])

def test_budget_censored_timing_block_cannot_enter_complete_pairs():
    import pytest
    from scripts.lfm_timing_worker import require_complete_timing_block
    require_complete_timing_block([{'stop_reason':'eos'}]*8)
    with pytest.raises(TimeoutError):require_complete_timing_block([{'stop_reason':'eos'}]*7)
    with pytest.raises(TimeoutError):
        require_complete_timing_block([{'stop_reason':'eos'}]*7+[{'stop_reason':'budget_deadline'}])

def test_optimized_resume_reuses_generation_but_remeasures_likelihood():
    import pytest
    from scripts.lfm_timing_worker import expected_timing_variant
    assert expected_timing_variant({'mode':'generation'},'optimized_resume')=='standard'
    assert expected_timing_variant({'mode':'likelihood'},'optimized_resume')=='prepared_task_index'
    assert expected_timing_variant({'mode':'generation'},'prepared_task_index') is None
    assert expected_timing_variant({'mode':'likelihood'},'standard')=='standard'
    with pytest.raises(ValueError):expected_timing_variant({'mode':'generation'},'unknown')

def test_provider_terminal_bound_requires_matching_identity_and_chronology(tmp_path):
    import pytest
    from scripts.launch_lfm_timing import terminal_bound_epoch
    from src.mixed_domain_pruning.artifacts import save_checkpoint
    ledger=dict(sandbox_id='sb-test',exit_code=1,created_epoch=100,terminal_observed_epoch=500)
    assert terminal_bound_epoch(ledger,tmp_path)==500
    evidence=dict(sandbox_id='sb-test',app_id='ap-RIGtQ0a0hndnWQ8Mw8p1vv',exit_code=1,
        source='Modal TaskGetInfo plus Sandbox.poll',started_at=110,finished_at=200,observed_epoch=550)
    digest=save_checkpoint(tmp_path/'provider_terminal.json',evidence)
    assert terminal_bound_epoch(ledger,tmp_path)==200
    evidence['finished_at']=501
    digest=save_checkpoint(tmp_path/'provider_terminal.json',evidence,expected_previous_sha256=digest)
    with pytest.raises(ValueError):terminal_bound_epoch(ledger,tmp_path)
    evidence.update(finished_at=200,sandbox_id='wrong')
    save_checkpoint(tmp_path/'provider_terminal.json',evidence,expected_previous_sha256=digest)
    with pytest.raises(ValueError):terminal_bound_epoch(ledger,tmp_path)

def test_timing_upload_source_is_frozen_before_create(tmp_path,monkeypatch):
    import hashlib
    import pytest
    import scripts.launch_lfm_timing as launch
    root=tmp_path/'repo';root.mkdir();(root/'a.py').write_text('original')
    monkeypatch.setattr(launch,'ROOT',root);monkeypatch.setattr(launch,'ATTEMPT',tmp_path/'attempt')
    source={'files':{'a.py':hashlib.sha256(b'original').hexdigest()}}
    staged=launch.freeze_source(source)
    (root/'a.py').write_text('later edit')
    assert (staged/'a.py').read_text()=='original'
    assert launch.freeze_source(source)==staged
    with pytest.raises(ValueError):launch.freeze_source({'files':{'a.py':'0'*64}})

def test_timing_schedule_uses_actual_worker_load_not_perfect_balance():
    import pytest
    from scripts.summarize_lfm_timing import schedule_hours
    binding=dict(domain='math',method='unpruned',pruning_fraction=0)
    plan={'assignments':[[dict(binding=binding,request_slice=[0,3])],
        [dict(binding=binding,request_slice=[3,8])]]}
    rows=[dict(domain='math',method='unpruned',ratio=0,batch8_seconds=16)]
    hours=schedule_hours(plan,rows,8,.1)
    assert hours==pytest.approx([6/3600*1.25+.1,10/3600*1.25+.1])
    assert max(hours)>sum(hours)/2

def test_timing_diagnostics_report_output_throughput_separately():
    from scripts.summarize_lfm_timing import paired_diagnostics
    def block(tokens,seconds):
        return dict(request_ids=['a'],peak_bytes=1,wall_seconds=seconds,
            results=[dict(final_text='a',generated_tokens=tokens,stop_reason='eos')])
    result=paired_diagnostics(block(10,10),block(20,5))
    assert result['token_throughput_ratio']==4
    assert result['end_to_end_tokens_per_second_batch8']==4
    assert result['correctness_graded'] is False


def test_timing_diagnostics_do_not_confuse_float_parity_with_choice():
    import pytest
    from scripts.summarize_lfm_timing import paired_diagnostics
    def block(scores):
        return dict(request_ids=['q'],peak_bytes=2**30,results=[dict(harness_sample={
            'resps':[[[s,False]] for s in scores],'acc':1.,'acc_norm':1.})])
    result=paired_diagnostics(block([-1,-2]),block([-1.1,-2.1]))
    assert result['unnormalized_choice_agreement']==1
    assert result['official_metric_counts']['acc']=={'batch1':1.,'batch8':1.}
    wrong=block([-1,-2]);wrong['request_ids']=['different']
    with pytest.raises(ValueError):paired_diagnostics(block([-1,-2]),wrong)

def test_timing_uses_frozen_subset_and_all_conditions():
    jobs=selected_jobs(STUDY)
    assert len(jobs)==49
    assert all(len(j['requests'])==8 for j in jobs)
    assert {j['job']['binding']['pruning_fraction'] for j in jobs}=={0,.25,.5}
    assert all(j['job']['binding']['method']=='unpruned' for j in jobs[:7])
    for j in jobs:
        if j['job']['binding']['mode']=='generation':
            assert j['job']['generation']['do_sample'] is False

def test_launcher_has_only_timing_entrypoint():
    code=Path('scripts/launch_lfm_timing.py').read_text()
    assert 'timeout=LIFETIME' in code and "permanent_envelope_usd=15" in code
    assert 'full_evaluation_authorized=False' in code
    assert code.count('modal.Sandbox.create(')==1
    assert 'from_registry' not in code and '.remote(' not in code

def test_harness_manifest_checks_without_git(tmp_path):
    import hashlib
    import pytest
    from src.mixed_domain_pruning.artifacts import save_checkpoint
    from src.mixed_domain_pruning.efficient_eval import HARNESS_COMMIT
    from scripts.efficient_harness_backend import verify_harness_manifest
    root=tmp_path/'harness';(root/'lm_eval').mkdir(parents=True)
    (root/'lm_eval/__init__.py').write_text('version=1')
    (root/'pyproject.toml').write_text('version="1"')
    files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    path=tmp_path/'manifest.json';digest=save_checkpoint(path,dict(commit=HARNESS_COMMIT,files=files))
    verify_harness_manifest(root,path,digest)
    with pytest.raises(ValueError):verify_harness_manifest(root,path,'0'*64)
    (root/'lm_eval/new.py').write_text('unexpected=True')
    with pytest.raises(ValueError):verify_harness_manifest(root,path,digest)

def test_worker_never_needs_modal_credentials():
    code=Path('scripts/lfm_timing_worker.py').read_text()
    assert 'modal.Volume' not in code
    assert 'VolumeV2Committer' in code and "TIMING_VOLUME_VERSION" in code

def test_retry_budget_preserves_prior_reservations(tmp_path,monkeypatch):
    import pytest
    import scripts.launch_lfm_timing as launch
    from src.mixed_domain_pruning.artifacts import save_checkpoint,read_checkpoint
    monkeypatch.setattr(launch,'STUDY',tmp_path);monkeypatch.setattr(launch,'ATTEMPT_NUMBER',2)
    save_checkpoint(tmp_path/'timing_15_v1/ledger.json',dict(compute_envelope_usd=5.45,sandbox_id='sb-test'))
    assert launch.reserve_retry(5.45)==pytest.approx(11.9)
    with pytest.raises(ValueError):launch.reserve_retry(5.45)
    monkeypatch.setattr(launch,'ATTEMPT_NUMBER',3)
    with pytest.raises(ValueError):launch.reserve_retry(5.45)
    assert read_checkpoint(tmp_path/'timing_15_budget.json')[0]['attempts']['1']['compute_reserved_usd']==5.45

def test_terminal_exposure_keeps_historical_reservations(tmp_path,monkeypatch):
    import pytest
    import scripts.launch_lfm_timing as launch
    from src.mixed_domain_pruning.artifacts import save_checkpoint,read_checkpoint
    monkeypatch.setattr(launch,'STUDY',tmp_path);monkeypatch.setattr(launch,'ATTEMPT_NUMBER',4)
    monkeypatch.setattr(launch,'ATTEMPT',tmp_path/'timing_15_v4')
    old=tmp_path/'timing_15_v1/ledger.json'
    digest=save_checkpoint(old,dict(status='terminal',exit_code=1,created_epoch=100,
        terminal_observed_epoch=160,compute_envelope_usd=5.45,sandbox_id='sb-terminal'))
    save_checkpoint(old.parent/'preflight.json',dict(rates=dict(gpu_hour_cost_a100_80gb=2.5,
        cpu_hour_cost_sandbox=.1419,mem_gib_hour_cost_sandbox=.024)))
    assert launch.reserve_after_verified_termination(5.45,4.6036)<7
    assert read_checkpoint(old)[1]==digest
    with pytest.raises(ValueError):launch.reserve_after_verified_termination(5.45,4.6036)
    monkeypatch.setattr(launch,'ATTEMPT_NUMBER',5)
    with pytest.raises(ValueError):launch.reserve_after_verified_termination(5.45,4.6036)

def test_frozen_baseline_has_no_pruning_hook():
    import pytest
    from src.mixed_domain_pruning.efficient_eval import condition_context
    jobs=selected_jobs(STUDY)
    for entry in jobs[:7]:
        job=entry['job']
        assert job['removed']=={}
        with condition_context(object(),job):pass
        wrong=dict(job,binding=dict(job['binding'],method='reap',pruning_fraction=.5))
        with pytest.raises(ValueError):
            with condition_context(object(),wrong):pass

def test_all_frozen_masks_on_tiny_full_layer_layout():
    from transformers import Lfm2MoeConfig,Lfm2MoeForCausalLM
    from src.mixed_domain_pruning.efficient_eval import condition_context
    config=Lfm2MoeConfig(vocab_size=32,hidden_size=16,intermediate_size=32,moe_intermediate_size=16,
        num_hidden_layers=40,num_dense_layers=2,num_experts=64,num_experts_per_tok=4,
        num_attention_heads=4,num_key_value_heads=2,bos_token_id=1,eos_token_id=2,pad_token_id=0,
        layer_types=['conv','conv','full_attention','conv']*10)
    model=Lfm2MoeForCausalLM(config).eval()
    for entry in selected_jobs(STUDY):
        with condition_context(model,entry['job']):pass
    assert not any(hasattr(m,'_mixed_domain_pruning_mask') for m in model.modules())
