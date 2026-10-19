"""Consolidate only validated offline evidence; never launch anything."""
import argparse
import hashlib
import importlib.metadata
from pathlib import Path
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash

def persist(path,payload):
    if path.exists():
        previous,digest=read_checkpoint(path)
        if previous==payload:return digest
        if path.name!='completion.json':raise ValueError('Previously frozen consolidation artifact changed')
        archive=path.with_name('completion_'+digest+'.json')
        if not archive.exists():save_checkpoint(archive,previous)
        return save_checkpoint(path,payload,expected_previous_sha256=digest)
    return save_checkpoint(path,payload)

def finalize(study,deps):
    study=Path(study)
    protocol,ph=read_checkpoint(study/'protocol.json')
    manifest,mh=read_checkpoint(study/'input_manifest.json')
    plan,plan_hash=read_checkpoint(study/'worker_plan.json')
    suites=ET.parse(study/'offline_tests_verified.xml').getroot().findall('testsuite')
    if not suites or any(int(s.get(k,'0')) for s in suites for k in ('errors','failures','skipped')):
        raise ValueError('All offline tests must pass, including upstream integration')
    coverage={};timing=[]
    for worker in plan['assignments']:
        for job in worker:
            b=job['binding'];key=(b['domain'],b['method'],b['pruning_fraction'])
            if b['protocol_sha256']!=ph:raise ValueError('Wrong protocol')
            a,z=job['request_slice'];indices=coverage.setdefault(key,set())
            if indices.intersection(range(a,z)):raise ValueError('Overlapping shard ownership')
            indices.update(range(a,z))
    for domain,spec in protocol['domains'].items():
        data,digest=read_checkpoint(study/'inputs'/(domain+'.json'))
        if digest!=manifest['domains'][domain]['sha256']:raise ValueError('Input changed')
        n=spec['full_questions']
        if len(data['requests'])!=n:raise ValueError('Partial split')
        # Prespecified short/long mix, never selected by score or generation outcome.
        ordered=sorted(range(n),key=lambda i:(len(data['requests'][i]['input_ids']),data['requests'][i]['id']))
        selected=ordered[:4]+ordered[-4:]
        timing.append(dict(domain=domain,input_sha256=digest,dataset_indices=selected,
            batch_sizes=[1,8],conditions=protocol['conditions'],purpose='timing/parity only; not benchmark accuracy'))
        for c in protocol['conditions']:
            if coverage[(domain,c['method'],c['pruning_fraction'])]!=set(range(n)):raise ValueError('Missing full coverage')
    lock={d.metadata['Name']:d.version for d in importlib.metadata.distributions(path=[deps])}
    persist(study/'offline_dependency_lock.json',dict(packages=lock,python=sys.version,
        torch=importlib.metadata.version('torch'),transformers=importlib.metadata.version('transformers'),
        note='Local integration overlay; provider Python3.12 compatibility and existing image remain pre-launch gates'))
    persist(study/'timing_requests.json',dict(protocol_sha256=ph,approved=False,requests=timing,
        selection='four shortest plus four longest frozen prompts per domain; no outcome selection',
        namespace='timing-only, separate batch1/batch8 cache; never merge into benchmark scores',
        deadline_policy='stop at approved resource lifetime; partial measurement is not a completion guarantee'))
    sources=['scripts/prepare_lfm_rauf_match.py','scripts/export_lfm_rauf_inputs.py','scripts/lfm_greedy_backend.py',
        'scripts/efficient_harness_backend.py','scripts/efficient_harness.py','scripts/plan_lfm_rauf_match.py',
        'scripts/lfm_rauf_deployment.py','scripts/lfm_rauf_worker.py','scripts/lfm_rauf_grading.py','scripts/quote_lfm_rauf_match.py',
        'src/mixed_domain_pruning/efficient_eval.py','src/mixed_domain_pruning/efficient_workflow.py']
    result=dict(created_ist=datetime.now(ZoneInfo('Asia/Kolkata')).isoformat(),
        status='offline_implementation_verified_not_paid_launch_ready',
        tests_passed=sum(int(s.get('tests')) for s in suites),test_seconds=sum(float(s.get('time')) for s in suites),
        protocol_sha256=ph,input_manifest_sha256=mh,worker_plan_sha256=plan_hash,
        full_questions=manifest['questions'],planned_responses=plan['planned_responses'],
        conditions_per_domain=7,baseline_runs_per_domain=1,old_answers_reused=0,
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources},
        paid_jobs=0,new_reservations=0,model_downloads=0,calibration_reruns=0,monitoring_resumed=False,
        remaining_launch_gates=['Pretrained BF16 memory, batch throughput and numerical/output parity unmeasured',
            'Compatible preexisting provider image/dependencies and model-cache contents must be verified',
            'Source must be reviewed, committed and pushed before a paid launch',
            'Fresh user approval, permanent reservation and provider lifecycle verification required',
            'Isolated CPU grading packaging must bind exact generated results before any paid grader'],
        preserved='Existing answers, calibration, masks, results, and all historical ledgers were read-only')
    persist(study/'completion.json',result)
    print(result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study');p.add_argument('--deps',required=True);a=p.parse_args();finalize(a.study,a.deps)
