"""Reference and four unchanged answers, original assertions, isolated CPU only."""
import argparse
import ast
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import launch_lfm_domains as base
from scripts import lfm_pilot_code_grader as supervisor
from scripts.lfm_skip_extraction import extract
from scripts.lfm_skip_grade import validate as validate_original
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash
KEY='cpu_diagnosis:reference_and_four_v1'
JOB=base.PREP/'cpu_diagnosis_job.json'
CPU=10; WALL=15; LIFETIME=1200

def assertions(test):
    tree=ast.parse(test)
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef) or tree.body[0].name!='check':
        raise ValueError('Unexpected original test structure')
    result=[]
    for statement in tree.body[0].body:
        if isinstance(statement,ast.Assert):
            original=ast.get_source_segment(test,statement)
            result.append({'assertion':original,'test':'def check(candidate):\n'+''.join('    '+line+'\n' for line in original.splitlines())})
        elif not (isinstance(statement,ast.Expr) and isinstance(statement.value,ast.Name) and statement.value.id=='print'):
            raise ValueError('Test setup requires explicit preservation')
    if len(result)!=11:raise ValueError('Expected frozen 11 assertions')
    return result

def build(original):
    validate_original(original)
    cases=[c for c in original['cases'] if c['response']['domain']=='coding']
    raw=cases[0]['example']['raw']
    programs=[{'method':'reference','code':raw['prompt']+raw['canonical_solution'],'response_sha256':None}]
    for case in cases:
        if case['example']['raw']!=raw:raise ValueError('Different tests')
        programs.append({'method':case['response']['condition'],'code':extract('coding',case['response']['parsed']['final_text']),'response_sha256':case['response_sha256']})
    for p in programs:p['code_sha256']=canonical_hash(p['code'])
    job={'kind':'cpu_diagnosis_v1','original_job_sha256':original['job_sha256'],'item_id':raw['task_id'],
        'original_test':raw['test'],'original_test_sha256':canonical_hash(raw['test']),
        'entry_point':raw['entry_point'],'programs':programs,'tests':assertions(raw['test']),
        'cpu_seconds_per_test':CPU,'wall_seconds_per_test':WALL,'memory_bytes':supervisor.ADDRESS_SPACE_BYTES}
    job['job_sha256']=canonical_hash(job)
    return job

def validate(job):
    if job['kind']!='cpu_diagnosis_v1' or job['job_sha256']!=canonical_hash({k:v for k,v in job.items() if k!='job_sha256'}):raise ValueError('Invalid job')
    if job['tests']!=assertions(job['original_test']) or canonical_hash(job['original_test'])!=job['original_test_sha256']:raise ValueError('Changed tests')
    if len(job['programs'])!=5 or {p['method'] for p in job['programs']}!={'reference','unpruned','replaceability','reap','least_frequency'}:raise ValueError('Wrong programs')
    if (job['cpu_seconds_per_test'],job['wall_seconds_per_test'],job['memory_bytes'])!=(CPU,WALL,256*1024**2):raise ValueError('Changed bounds')
    for p in job['programs']:
        if canonical_hash(p['code'])!=p['code_sha256']:raise ValueError('Changed code')

def prepare():
    job=build(read_checkpoint(base.PREP/'skip_grading_job.json')[0]);validate(job)
    save_checkpoint(JOB,job)
    print(json.dumps({'ready':True,'programs':5,'tests_each':11,'job_sha256':job['job_sha256']}))

def worker(path,deadline):
    uid,gid=supervisor.require_isolated_runtime(explicitly_requested=True)
    if not 60<deadline-time.time()<=LIFETIME:raise ValueError('Deadline invalid')
    job=read_checkpoint(path)[0];validate(job)
    supervisor.CPU_SECONDS=CPU;supervisor.WALL_SECONDS=WALL
    rows=[]
    for program in job['programs']:
        for index,test in enumerate(job['tests'],1):
            if deadline-time.time()<WALL+10:raise TimeoutError('Whole-job bound')
            case={'case_id':f"{program['method']}_{index}",'item_id':job['item_id'],
                'response_sha256':program['response_sha256'] or program['code_sha256'],
                'code':program['code'],'test':test['test'],'entry_point':job['entry_point']}
            outcome=supervisor.run_case(case,uid,gid)
            row={'method':program['method'],'test_index':index,'assertion_sha256':canonical_hash(test['assertion']),
                 'code_sha256':program['code_sha256'],'outcome':outcome}
            rows.append(row);supervisor.emit({'kind':'cpu_diagnosis_result','job_sha256':job['job_sha256'],**row})
    supervisor.emit({'kind':'cpu_diagnosis_complete','job_sha256':job['job_sha256'],'results':rows,'results_sha256':canonical_hash(rows)})
    return int(any(r['outcome']['passed'] is None for r in rows))

def launch():
    import modal
    source=base.verify_source();job=read_checkpoint(JOB)[0];validate(job)
    if job!=build(read_checkpoint(base.PREP/'skip_grading_job.json')[0]):raise ValueError('Source binding differs')
    rates=json.loads(subprocess.check_output([base.MODAL,'billing','rates','--json'],text=True))
    live=json.loads(subprocess.check_output([base.MODAL,'container','list','--json'],text=True))
    save_checkpoint(base.PREP/f'cpu_diagnosis_live_{time.time_ns()}.json',{'rates':rates,'containers':live})
    quote=replace(base.quote(rates,False),cpu_cores=1,memory_gib=4,max_runtime_seconds=LIFETIME,storage_gib=0)
    config={**source,'job_sha256':job['job_sha256'],'cpu':[1,1],'memory_mib':[4096,4096],'lifetime_seconds':LIFETIME,
        'no_network':True,'no_secrets':True,'no_volumes':True,'no_gpu':True,'no_retries':True}
    base.reserve(KEY,config,quote.worst_case_usd())
    image=modal.Image.from_id(base.IMAGE)
    for name in base.files():image=image.add_local_file(str(ROOT/name),f'/experiment/{name}',copy=False)
    image=image.add_local_file(str(JOB),'/inputs/job.json',copy=False)
    entry='set -eu\nif [ -x /.uv/.venv/bin/python ]; then P=/.uv/.venv/bin/python; else P=$(command -v python); fi\n'
    entry+=f'exec "$P" -B /experiment/scripts/lfm_cpu_diagnosis.py --worker /inputs/job.json --deadline {time.time()+1140}\n'
    try:
        app=modal.App.lookup(base.APP,create_if_missing=False)
        s=modal.Sandbox.create('/bin/bash','-c',entry,app=app,image=image,timeout=LIFETIME,cpu=(1,1),memory=(4096,4096),gpu=None,block_network=True,include_oidc_identity_token=False,secrets=[],volumes={},network_file_systems={},env={'PYTHONPATH':'/experiment','PYTHONDONTWRITEBYTECODE':'1','LFM_CODE_GRADER_ISOLATION':supervisor.RUNTIME_MARKER},workdir='/experiment')
        base.record(KEY,status='submitted',sandbox_id=s.object_id,app_id=app.app_id)
        print(json.dumps({'sandbox_id':s.object_id,'reserved_usd':str(quote.worst_case_usd())}))
    except BaseException as error:
        base.record(KEY,status='create_failed_or_ambiguous',error=repr(error));raise

def recover():
    import modal
    ledger=read_checkpoint(base.PREP/'new_study_ledger.json')[0]
    s=modal.Sandbox.from_id(ledger['reservations'][KEY]['sandbox_id']);code=s.poll()
    if code is None:print(json.dumps({'running':True}));return
    stdout,stderr=s.stdout.read(),s.stderr.read()
    dest=base.PREP/'cpu_diagnosis_recovered'/str(time.time_ns())
    save_checkpoint(dest/'logs.json',{'stdout':stdout,'stderr':stderr,'exit_code':code})
    job=read_checkpoint(JOB)[0];validate(job);rows=[];final=None
    for line in stdout.splitlines():
        if not line.startswith('LFM_CODE_GRADE '):continue
        e=json.loads(line.removeprefix('LFM_CODE_GRADE '));p=e['payload']
        if e['schema_version']!=1 or supervisor.digest(p)!=e['payload_sha256'] or p['job_sha256']!=job['job_sha256']:raise ValueError('Bad log identity/checksum')
        if final is not None:raise ValueError('Record after completion')
        if p['kind']=='cpu_diagnosis_result':rows.append({k:v for k,v in p.items() if k not in ('kind','job_sha256')})
        elif p['kind']=='cpu_diagnosis_complete':final=p
        else:raise ValueError('Unexpected record')
    if final is None or final['results']!=rows or canonical_hash(rows)!=final['results_sha256']:raise ValueError(f'Incomplete: logs at {dest}')
    expected={(p['method'],i): (p['code_sha256'],canonical_hash(t['assertion'])) for p in job['programs'] for i,t in enumerate(job['tests'],1)}
    actual={(r['method'],r['test_index']):(r['code_sha256'],r['assertion_sha256']) for r in rows}
    if len(rows)!=55 or actual!=expected:raise ValueError('Incomplete or altered pairs')
    report={'job_sha256':job['job_sha256'],'exit_code':code,'results':rows,'log_directory':str(dest),'cpu_seconds_per_test':CPU,'wall_seconds_per_test':WALL,'memory_bytes':job['memory_bytes']}
    save_checkpoint(dest/'verified.json',report)
    save_checkpoint(base.PREP/'cpu_diagnosis_verified.json',report)
    base.record(KEY,status='complete',exit_code=code,verified_results=str(dest/'verified.json'))
    print(json.dumps(report))

if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group();g.add_argument('--launch',action='store_true');g.add_argument('--recover',action='store_true');g.add_argument('--worker');p.add_argument('--deadline',type=float);a=p.parse_args()
    if a.worker:raise SystemExit(worker(a.worker,a.deadline))
    elif a.launch:launch()
    elif a.recover:recover()
    else:prepare()
