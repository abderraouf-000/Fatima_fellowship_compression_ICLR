"""Provider-mocked launch checks. Never execute fixture or model-generated code."""
import copy
import json
from decimal import Decimal
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scripts import launch_lfm_pilot_code_grader as launcher
from scripts import lfm_pilot_code_grader as grader


def fixture_logs(job=None):
    job = job or launcher.fixture_job()
    statuses = ['passed', 'failed', 'failed', 'timeout']
    results = [{'case_id': case['case_id'], 'input_sha256': grader.digest(case),
                'status': status, 'passed': status == 'passed'}
               for case, status in zip(job['cases'], statuses)]
    rows = [{'kind': 'grading_start', 'implementation': grader.IMPLEMENTATION,
             'official_full_harness_reproduction': False, 'total_cases': 4}]
    rows += [{'kind': 'grading_result', **result} for result in results]
    rows += [{'kind': 'grading_complete', 'completed_cases': 4, 'total_cases': 4,
              'results_sha256': grader.digest(results), 'has_infrastructure_errors': False}]
    for row in rows:
        row['job_sha256'] = job['job_sha256']
    return rows


def encode(rows):
    return '\n'.join('LFM_CODE_GRADE ' + json.dumps({'schema_version': 1, 'payload': row,
                         'payload_sha256': grader.digest(row)}) for row in rows)


def test_bounded_cpu_quote_and_fixtures():
    quote = launcher.quote(launcher.VERIFIED_RATES)
    assert quote.gpu_count == 0 and quote.cpu_cores == quote.memory_gib == 1
    assert quote.max_runtime_seconds == 600 and quote.max_attempts == quote.max_containers == 1
    assert quote.storage_gib == 0 and quote.worst_case_usd() < Decimal('2')
    job = launcher.fixture_job()
    assert len(grader.validate_job(job)) == 4
    assert launcher.fixture_job() == job
    assert launcher.verify_log(job, encode(fixture_logs(job)))['fixtures_passed'] is True


@pytest.mark.parametrize('change', ['missing','duplicate','job','case','digest','boolean','aggregate','implementation'])
def test_log_rejects_incomplete_mismatched_or_forged_results(change):
    job = launcher.fixture_job()
    rows = fixture_logs(job)
    if change == 'missing': rows.pop(1)
    elif change == 'duplicate': rows.insert(1, copy.deepcopy(rows[1]))
    elif change == 'job': rows[1]['job_sha256'] = 'b' * 64
    elif change == 'case': rows[1]['case_id'] = 'other'
    elif change == 'digest': rows[1]['input_sha256'] = 'b' * 64
    elif change == 'boolean': rows[1]['passed'] = False
    elif change == 'aggregate': rows[-1]['results_sha256'] = 'b' * 64
    elif change == 'implementation': rows[0]['implementation'] = 'other'
    with pytest.raises(ValueError): launcher.verify_log(job, encode(rows))


def test_checksum_and_output_bounds():
    text = encode(fixture_logs())
    with pytest.raises(ValueError): launcher.verify_log(launcher.fixture_job(), text.replace('grading_start', 'grading_other'))
    with pytest.raises(ValueError): launcher.verify_log(launcher.fixture_job(), 'x' * (1024**2 + 1))


@pytest.mark.parametrize('status,terminated', [('reserved',False),('launched',False),('complete',False)])
def test_active_or_ambiguous_reservation_refuses_new_launch(status, terminated):
    snapshot = {'reservations': {'a': {'status': status, 'resources_terminated': terminated, 'config': {}}}}
    with pytest.raises(ValueError): launcher.verify_admission(snapshot, 'fixtures', launcher.fixture_job())


def test_semantic_duplicate_refused_even_after_termination():
    job = launcher.fixture_job()
    record = {'status': 'complete', 'resources_terminated': True,
              'config': {'stage': launcher.STAGES['fixtures'], 'semantic_job_sha256': job['job_sha256']}}
    with pytest.raises(ValueError, match='already reserved'):
        launcher.verify_admission({'reservations': {'a': record}}, 'fixtures', job)


def test_fixture_evidence_bound_to_exact_grader_sandbox_and_job(tmp_path):
    job = launcher.fixture_job()
    record = {'status':'complete','resources_terminated':True,'app_id':'ap-test','call_id':'sb-test',
              'config':{'stage':launcher.STAGES['fixtures'],'job':job,
                        'source_files':{launcher.GRADER_SOURCE:launcher.file_hash(launcher.ROOT/launcher.GRADER_SOURCE)}}}
    value = {'configuration_sha256':'a'*64,'app_id':'ap-test','sandbox_id':'sb-test',
             'exit_code':0,'stdout':encode(fixture_logs(job))}
    path = tmp_path/'fixture.json'
    path.write_text(json.dumps(value))
    snapshot = {'reservations':{'a'*64:record}}
    assert launcher.verify_fixture_evidence(path,snapshot)['fixtures_passed']
    record['config']['source_files'][launcher.GRADER_SOURCE] = 'b'*64
    with pytest.raises(ValueError): launcher.verify_fixture_evidence(path,snapshot)


def test_input_is_immutable_and_does_not_execute(tmp_path):
    job = launcher.fixture_job()
    path = launcher.persist_job(tmp_path,job)
    assert json.loads(path.read_text()) == job
    assert launcher.persist_job(tmp_path,job) == path
    path.write_text('{}')
    with pytest.raises(ValueError): launcher.persist_job(tmp_path,job)


def test_default_is_offline_and_launch_is_single_bounded_create(monkeypatch,tmp_path,capsys):
    calls = []
    monkeypatch.setattr(launcher,'read_authoritative_snapshot',lambda *a:{'reservations':{}})
    monkeypatch.setattr(launcher,'PREPARATION',tmp_path)
    monkeypatch.setattr(launcher.pilot_launcher,'assert_clean_pushed',lambda:calls.append('clean'))
    monkeypatch.setattr(launcher.subprocess,'run',lambda *a,**kw:calls.append('tests'))
    monkeypatch.setattr(launcher,'run_config',lambda *a:{'source':'frozen'})
    monkeypatch.setattr(launcher.pilot_launcher,'command_json',lambda args: [] if 'container' in args else launcher.VERIFIED_RATES)
    class Ledger:
        def __init__(self,*a): pass
        def snapshot(self): return {'reservations':{}}
        def reserve(self,*a,**kw):
            assert kw == {'resource_bounds_confirmed':True}
            calls.append('reserve'); return 'a'*64
        def record_launch(self,*a,**kw): calls.append(('record',kw))
    class Image:
        @staticmethod
        def from_id(value):
            assert value == launcher.IMAGE_ID
            return Image()
        def add_local_file(self,*a,**kw):
            assert kw == {'copy':False}
            return self
    class App:
        app_id='ap-test'
        @staticmethod
        def lookup(*a,**kw): return App()
        def get_dashboard_url(self): return 'https://modal.com/id/ap-test'
    def create(*args,**kw):
        assert 'reserve' in calls and 'tests' in calls
        assert kw['timeout'] == 600 and kw['cpu'] == (1,1) and kw['memory'] == (1024,1024)
        assert kw['gpu'] is None and kw['block_network'] is True
        assert kw['include_oidc_identity_token'] is False
        assert kw['secrets'] == [] and kw['volumes'] == {} and kw['network_file_systems'] == {}
        assert '--isolated-modal-sandbox' in args[2] and 'exec ' in args[2]
        calls.append('create')
        return SimpleNamespace(object_id='sb-test')
    monkeypatch.setattr(launcher,'BudgetLedger',Ledger)
    monkeypatch.setitem(sys.modules,'modal',SimpleNamespace(Image=Image,App=App,Sandbox=SimpleNamespace(create=create)))
    monkeypatch.setattr(sys,'argv',['launcher'])
    launcher.main()
    assert json.loads(capsys.readouterr().out)['cloud_resources_created'] is False
    assert not calls
    monkeypatch.setattr(sys,'argv',['launcher','--launch'])
    launcher.main()
    assert calls.count('create') == 1
    assert calls.index('reserve') < calls.index('create')
    assert json.loads(capsys.readouterr().out)['sandbox_id'] == 'sb-test'


def test_live_resources_block_before_reservation(monkeypatch,tmp_path):
    monkeypatch.setattr(launcher,'read_authoritative_snapshot',lambda *a:{'reservations':{}})
    monkeypatch.setattr(launcher,'run_config',lambda *a:{'source':'frozen'})
    monkeypatch.setattr(launcher.pilot_launcher,'assert_clean_pushed',lambda:None)
    monkeypatch.setattr(launcher.subprocess,'run',lambda *a,**kw:None)
    monkeypatch.setattr(launcher.pilot_launcher,'command_json',lambda *a:[{'id':'running'}])
    monkeypatch.setattr(launcher,'BudgetLedger',lambda *a:pytest.fail('must not reserve'))
    monkeypatch.setattr(sys,'argv',['launcher','--launch'])
    with pytest.raises(ValueError,match='Active containers'): launcher.main()
