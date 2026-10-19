from pathlib import Path
from scripts.lfm_timing_worker import selected_jobs
from scripts.launch_lfm_timing import STUDY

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
    assert 'timeout=4200' in code and "permanent_envelope_usd=15" in code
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
