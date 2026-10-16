"""Full-study CPU grading. Offline by default; one permanent reservation only."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import launch_lfm_pilot_code_grader as old
from scripts import lfm_full_code_grader as grader
from scripts.lfm_full_grading_bundle import build_job
from src.mixed_domain_pruning.artifacts import read_checkpoint, save_checkpoint
from src.mixed_domain_pruning.budget import BudgetLedger, configuration_hash

PREP=old.PREPARATION
STAGE='lfm_full_humaneval_isolated_grading_v1'
APP='lfm-full-humaneval-grader'
IDENTITY='fdb879a4fb4488d52e8bdc3c58f9acf03569cd3adf6131ab7fdc744efd895c08'
CALIBRATION='ca26495d96352c867b5944dd53d54d73ca98eebec0993a4a741cb1c1def4e784'
PILOT='1a0871a4d39059634e22ecf2a11529e943242795fcaddea45bcc85a49e4489bd'
NEW_FILES=['scripts/launch_lfm_full_code_grader.py','scripts/lfm_full_code_grader.py',
    'scripts/lfm_full_grading_records.py','scripts/lfm_full_grading_bundle.py',
    'scripts/lfm_decoding_check.py','scripts/lfm_protocol_pilot.py','scripts/lfm_mixed_calibration.py',
    'scripts/lfm_bounded_canary.py','configs/lfm_humaneval_manifest.json',
    'tests/test_lfm_full_code_grader.py','tests/test_lfm_full_grading_records.py',
    'tests/test_lfm_full_grading_bundle.py','tests/test_lfm_full_code_grader_launcher.py']
FILES=sorted(set(old.FILES+NEW_FILES))


def admission(snapshot):
    for record in snapshot['reservations'].values():
        old.require_terminated(record)
        if record['config'].get('stage')==STAGE:
            raise ValueError('Full grading already reserved; recover, never resubmit')


def quote(rates):
    return replace(old.quote(rates),max_runtime_seconds=grader.MAX_LIFETIME_SECONDS,
        fixed_cost_usd='2', resource_bounds_reference=
        'One existing-image CPU Sandbox;4000s provider whole lifetime;hard1CPU/1GiB;'
        'block_network;no secrets,volumes,GPU,build,retry or cloud children;'
        'input<=4MiB,stdout<=8MiB;unprivileged per-case resource limits;permanent reservation.')


def prepare(snapshot):
    from transformers import AutoTokenizer,GenerationConfig
    manifest=json.loads((ROOT/'configs/lfm_humaneval_manifest.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained(manifest['model_id'],revision=manifest['model_revision'],
        local_files_only=True,trust_remote_code=False)
    job,report=build_job(PREP/'humaneval_full_02_stopped_artifacts'/IDENTITY,manifest,
        snapshot['reservations'][IDENTITY],read_checkpoint(PREP/'humaneval_full_02_launch.json')[0],
        read_checkpoint(PREP/'calibration_01_artifacts'/CALIBRATION/'model_config.json')[0]['model'],
        PREP/'pilot_02_stopped_artifacts'/PILOT/'masks.json',
        tokenizer=tokenizer,generation_factory=GenerationConfig)
    return {'job':job,'report':report}


def config_for(job,report,fixture):
    grader.validate_job(job)
    return dict(stage=STAGE,job=job,report=report,fixture_evidence=fixture,
        image_id=old.IMAGE_ID,lifetime_seconds=grader.MAX_LIFETIME_SECONDS,
        cpu=[1,1],memory_mib=[1024,1024],block_network=True,no_secrets=True,
        no_volumes=True,no_gpu=True,no_build=True,no_retries=True,
        source_files={f:old.file_hash(ROOT/f) for f in FILES},
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())


def persist_job(job):
    grader.validate_job(job)
    directory=PREP/'full_code_grader_jobs';directory.mkdir(exist_ok=True)
    path=directory/(job['job_sha256']+'.json')
    data=json.dumps(job,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()
    if len(data)>grader.MAX_INPUT_BYTES: raise ValueError('Job input too large')
    try:
        with path.open('xb') as f: f.write(data);f.flush();os.fsync(f.fileno())
    except FileExistsError:
        if path.read_bytes()!=data: raise ValueError('Existing job differs')
    return path


def recover(identity,snapshot):
    record=snapshot['reservations'][identity]
    if record['config'].get('stage')!=STAGE: raise ValueError('Wrong recovery stage')
    import modal
    sandbox=modal.Sandbox.from_id(record['call_id'])
    code=sandbox.poll()
    if code is None: return {'state':'running','sandbox_id':record['call_id']}
    stdout=sandbox.stdout.read()
    result={'exit_code':code,'stdout':stdout,'app_id':record['app_id'],
            'sandbox_id':record['call_id'],'configuration_sha256':identity,'billing_reconciled':False}
    try: result['results']=grader.verify_log(record['config']['job'],stdout)
    except (ValueError,KeyError,json.JSONDecodeError) as e:
        result['verification_error']=str(e);result['partial_preserved']=True
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    actions=p.add_mutually_exclusive_group()
    actions.add_argument('--launch',action='store_true')
    actions.add_argument('--prepare',action='store_true')
    actions.add_argument('--recover')
    args=p.parse_args()
    snapshot=old.read_authoritative_snapshot(PREP/'intake.json',PREP/'budget.json')
    if args.recover:
        print(json.dumps(recover(args.recover,snapshot)));return
    admission(snapshot)
    fixture=old.verify_fixture_evidence(PREP/'code_grader_fixture_completion.json',snapshot)
    if args.prepare:
        print(json.dumps(prepare(snapshot),ensure_ascii=False));return
    prepared=json.loads(subprocess.check_output([str(ROOT/'.venv-cpu/bin/python'),
        str(Path(__file__).resolve()),'--prepare'],cwd=ROOT,text=True))
    job,report=prepared['job'],prepared['report']
    config=config_for(job,report,fixture)
    if not args.launch:
        print(json.dumps({'state':'offline_ready','case_count':len(job['cases']),
            'omitted_pairs':len(report['omissions']),'job_sha256':job['job_sha256'],
            'estimated_reservation_usd':str(quote(old.VERIFIED_RATES).worst_case_usd()),
            'cloud_resources_created':False}));return
    old.pilot_launcher.assert_clean_pushed()
    tests=[f for f in FILES if f.startswith('tests/')]
    subprocess.run([str(ROOT/'.venv-cpu/bin/python'),'-m','pytest','-q',*tests],cwd=ROOT,check=True)
    old.pilot_launcher.assert_clean_pushed()
    if config!=config_for(job,report,fixture): raise ValueError('Sources changed during tests')
    if old.pilot_launcher.command_json([old.MODAL,'container','list','--json']):
        raise ValueError('Active containers exist; never interrupt them')
    cost=quote(old.pilot_launcher.command_json([old.MODAL,'billing','rates','--json']))
    ledger=BudgetLedger(PREP/'budget.json');admission(ledger.snapshot())
    path=persist_job(job)
    identity=ledger.reserve(config,cost,resource_bounds_confirmed=True)
    import modal
    image=modal.Image.from_id(old.IMAGE_ID)
    for name in ['lfm_full_code_grader.py','lfm_pilot_code_grader.py']:
        image=image.add_local_file(str(ROOT/'scripts'/name),'/inputs/scripts/'+name,copy=False)
    image=image.add_local_file(str(path),'/inputs/job.json',copy=False)
    app=modal.App.lookup(APP,create_if_missing=True)
    if not app.app_id: raise ValueError('Missing app identity; do not create Sandbox')
    deadline=time.time()+grader.MAX_LIFETIME_SECONDS-30
    entry=('set -eu\nif [ -x /.uv/.venv/bin/python ]; then GRADER_PY=/.uv/.venv/bin/python; '
        'else GRADER_PY=$(command -v python); fi\n'
        f'exec "$GRADER_PY" -I -B /inputs/scripts/lfm_full_code_grader.py --job /inputs/job.json '
        f'--deadline-epoch {deadline} --isolated-modal-sandbox\n')
    sandbox=modal.Sandbox.create('/bin/bash','-c',entry,app=app,image=image,
        name='lfm-full-grade-'+identity[:20],timeout=grader.MAX_LIFETIME_SECONDS,
        cpu=(1,1),memory=(1024,1024),gpu=None,block_network=True,
        include_oidc_identity_token=False,secrets=[],volumes={},network_file_systems={},
        env={'LFM_CODE_GRADER_ISOLATION':grader.pilot.RUNTIME_MARKER,'PYTHONDONTWRITEBYTECODE':'1'},workdir='/inputs')
    ledger.record_launch(identity,app_id=app.app_id,call_id=sandbox.object_id)
    evidence=dict(configuration_sha256=identity,app_id=app.app_id,sandbox_id=sandbox.object_id,
        dashboard_url=app.get_dashboard_url(),deadline_epoch=deadline,case_count=len(job['cases']),
        reserved_usd=str(cost.worst_case_usd()),state='launched')
    save_checkpoint(PREP/'full_code_grader_launch.json',evidence)
    print(json.dumps(evidence),flush=True)


if __name__=='__main__': main()
