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
    assert 'timeout=4200' in code and "permanent_reserved_usd=15" in code
    assert 'full_evaluation_authorized=False' in code
    assert code.count('modal.Sandbox.create(')==1
    assert 'from_registry' not in code and '.remote(' not in code
