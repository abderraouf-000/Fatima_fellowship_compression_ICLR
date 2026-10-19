from contextlib import contextmanager
import copy
import time
import pytest
from src.mixed_domain_pruning.efficient_eval import identity, ResultStore
from src.mixed_domain_pruning.calibration import canonical_hash
from src.mixed_domain_pruning.efficient_workflow import seal_plan, run_worker, merge, reserve_quote, likelihood_grades


def job(method='unpruned', count=3):
    removed = {} if method == 'unpruned' else {'0': [0,1]}
    return {'binding': identity(model_id='lfm', revision='a'*40, domain='math', method=method,
            mask_sha256=canonical_hash(removed),calibration_sha256='b'*64,protocol_sha256='c'*64),
            'removed': removed, 'estimated_seconds_per_request': 2,
            'requests': [{'id':str(i),'seed':1234+i,'input_ids':[1,2]} for i in range(count)]}


def lease(plan):
    return {'approved':True,'reservation_recorded':True,'provider_hard_deadline_epoch':time.time()+3600,
            'plan_sha256':canonical_hash(plan)}


def test_all_methods_resume_and_merge(tmp_path):
    jobs = [job(m) for m in ('unpruned','replaceability','reap','least_frequency')]
    plan = seal_plan(jobs, 3, 2); calls=[]; active=[]
    @contextmanager
    def mask(j):
        active.append(j['binding']['method'])
        try: yield
        finally: active.pop()
    def factory(j, s):
        def backend(batch):
            assert bool(active) == (j['binding']['method'] != 'unpruned')
            calls.extend(batch)
            return [{'stop_reason':'length' if r['id']=='1' else 'eos','raw_text':'answer'} for r in batch]
        return backend
    for i in range(3): run_worker(plan,i,tmp_path,lease(plan),factory,mask)
    assert len(calls)==12 and not active
    for i in range(3): run_worker(plan,i,tmp_path,lease(plan),factory,mask)
    assert len(calls)==12
    grades=[]
    for j in jobs:
        s=ResultStore(tmp_path/'answers',j['binding'])
        for r in j['requests']:
            grades.append(dict(binding_sha256=canonical_hash(j['binding']),request_sha256=canonical_hash(r),
                result_sha256=canonical_hash(s.get(r)),passed=True,strict_passed=False,grading_policy_sha256='d'*64))
    result=merge(plan,tmp_path,grades)
    assert len(result['rows'])==4
    for r in result['rows']:
        assert r['correct']==2 and r['cutoffs']==1 and r['missing']==0 and r['accuracy_full']==2/3
    broken=copy.deepcopy(grades);broken[0]['result_sha256']='bad'
    with pytest.raises(ValueError):merge(plan,tmp_path,broken)


def test_missing_pending_not_accuracy(tmp_path):
    j=job();p=seal_plan([j]);s=ResultStore(tmp_path/'answers',j['binding'])
    s.put(j['requests'][0],{'stop_reason':'eos'})
    r=merge(p,tmp_path)['rows'][0]
    assert r['missing']==2 and r['pending_grading']==1 and r['accuracy_full'] is None and r['accuracy_saved'] is None


def test_failed_worker_restores_and_saves_partial(tmp_path):
    p=seal_plan([job('reap')],1);calls=[];restored=[]
    @contextmanager
    def mask(j):
        try:yield
        finally:restored.append(True)
    def factory(j,s):
        def backend(batch):
            calls.append(1)
            if len(calls)>1:raise RuntimeError('bounded failure')
            return [{'stop_reason':'eos'}]
        return backend
    with pytest.raises(RuntimeError):run_worker(p,0,tmp_path,lease(p),factory,mask)
    assert restored==[True] and not (tmp_path/'worker-0.lock').exists()
    assert merge(p,tmp_path)['rows'][0]['saved']==1


def test_approval_and_exact_plan(tmp_path):
    p=seal_plan([job()],1);l=lease(p);l['approved']=False
    with pytest.raises(PermissionError):run_worker(p,0,tmp_path,l,None,None)
    l=lease(p);l['plan_sha256']='bad'
    with pytest.raises(ValueError):run_worker(p,0,tmp_path,l,None,None)
    assert not list(tmp_path.iterdir())


def test_balanced_assignment_and_validation():
    p=seal_plan([job(count=70)],7,2)
    assert p['estimated_worker_seconds']==[20]*7
    assert p['planned_responses']==70
    with pytest.raises(ValueError):seal_plan([job(),job()])
    j=job();j['removed']={'0':[1]}
    with pytest.raises(ValueError):seal_plan([j])
    with pytest.raises(ValueError):reserve_quote([float('nan')],1,0)
    q=reserve_quote([3600]*7,4.6036,20)
    assert q['maximum_total_usd']==pytest.approx(52.2252) and not q['completion_guaranteed']


def test_official_likelihood_metrics_are_not_letter_format(tmp_path):
    j=job(count=1);j['binding'].update(domain='science',mode='likelihood')
    j['requests']=[{'id':'q0','dataset_index':17}]
    p=seal_plan([j],1)
    s=ResultStore(tmp_path/'answers',j['binding'])
    s.put(j['requests'][0],{'stop_reason':'scored','harness_sample':{'doc_id':17,'acc':0,'acc_norm':1}})
    grades=likelihood_grades(p,tmp_path)
    r=merge(p,tmp_path,grades)['rows'][0]
    assert r['correct']==1 and r['strict_correct']==0
    with pytest.raises(ValueError):likelihood_grades(p,tmp_path,'made_up')
    with pytest.raises(ValueError):merge(p,tmp_path,grades+grades)
