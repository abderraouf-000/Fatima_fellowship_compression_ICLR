"""Explicitly authorized four-output decoding check. Offline by default."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import launch_lfm_protocol_pilot as base
from scripts.lfm_decoding_check import NATIVE
from src.mixed_domain_pruning.artifacts import read_checkpoint, save_checkpoint
from src.mixed_domain_pruning.budget import BudgetLedger

STAGE='lfm_checkpoint_decoding_four_output_check'
SKIP_STAGE='lfm_forced_reasoning_skip_four_output_check'
APP='lfm-decoding-check'
VOLUME='lfm-decoding-check-results-v2'
SECONDS=1800
FILES=base.FILES+['scripts/launch_lfm_decoding_check.py','scripts/lfm_decoding_check.py','tests/test_lfm_decoding_check.py']
OLD='1a0871a4d39059634e22ecf2a11529e943242795fcaddea45bcc85a49e4489bd'


def admission(snapshot, stage=STAGE):
    if any(v['status']!='complete' for v in snapshot['reservations'].values()):
        raise ValueError('Unreconciled reservation: do not launch')
    if any(v['config'].get('stage')==stage for v in snapshot['reservations'].values()):
        raise ValueError('This check was already reserved: no automatic retry')


def quote(rates):
    return replace(base.quote(rates),max_runtime_seconds=SECONDS,
        resource_bounds_reference='One existing-image A10080GB Sandbox,1800s provider whole lifetime,CPU4 hard,RAM96GiB hard; no retries/children/builds;4x2048tokens only; no code execution; result volume <0.1GiB retained at most31days; ephemeral cache;read-only calibration.')


def entry(output,calibration,deadline,skip_thinking=False):
    original=base.entry_command(output,calibration,deadline,False)
    setup=original[:original.index('exec ')]
    setup += '"$PILOT_PY" -B -m pytest --assert=plain -p no:cacheprovider -q /experiment/tests/test_lfm_decoding_check.py\n'
    flag=' --skip-thinking' if skip_thinking else ''
    return setup+f'exec "$PILOT_PY" -B /experiment/scripts/lfm_decoding_check.py --output {output} --calibration {calibration} --anchor {base.REMOTE_ANCHOR} --deadline {deadline}{flag}\n'


def main(launch=False,skip_thinking=False):
    stage=SKIP_STAGE if skip_thinking else STAGE
    app_name='lfm-reasoning-skip-check' if skip_thinking else APP
    volume_name='lfm-reasoning-skip-results-v2' if skip_thinking else VOLUME
    evidence_name='reasoning_skip_01' if skip_thinking else 'decoding_check_01'
    p=base.PREPARATION
    readiness=base.verify_readiness(p/'intake.json',p/'budget.json',p/'evaluation_pilot_proposal.json',base.MANIFEST,p/'calibration_01_expected_metadata.json')
    old=p/'pilot_02_stopped_artifacts'/OLD
    for name in ('prompts.json','masks.json'): read_checkpoint(old/name)
    rates=base.command_json([base.MODAL,'billing','rates','--json'])
    reservation=quote(rates)
    config={'stage':stage,'readiness':readiness,'native_generation':NATIVE,'max_new_tokens':2048,
        'reasoning_end_prefilled':skip_thinking,
        'item':'humaneval_0','seed':1234,'maximum_attempts':4,'pruning_ratio':0.5,
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'source_files':{name:base._hash(ROOT/name) for name in FILES},
        'old_artifacts':{name:base._hash(old/name) for name in ('prompts.json','masks.json')},
        'image':base.IMAGE_ID,'lifetime_seconds':SECONDS,'gpu':'A100-80GB','cpu':[4,4],
        'memory_mib':[65536,98304],'results_volume':volume_name,'automatic_retries':False,
        'user_authorization':('User requested skipping reasoning on failed cases, update Site first then start diagnostic' if skip_thinking else 'User: go ahead make sure the setting are correct hyperparams and everything else')}
    ledger=BudgetLedger(p/'budget.json')
    admission(ledger.snapshot(),stage)
    if not launch:
        print(json.dumps({'ready':True,'reserved_usd':str(reservation.worst_case_usd()),'config':config},indent=2));return
    base.assert_clean_pushed()
    subprocess.run([str(ROOT/'.venv-cpu/bin/python'),'-m','pytest','-q',*[f for f in FILES if f.startswith('tests/')]],cwd=ROOT,check=True)
    base.assert_clean_pushed()
    if any(base._hash(ROOT/f)!=h for f,h in config['source_files'].items()):raise ValueError('Source changed')
    if base.command_json([base.MODAL,'container','list','--json']):raise ValueError('Active containers: do not overlap')
    admission(ledger.snapshot(),stage)
    import modal
    cal=modal.Volume.from_name(readiness['calibration_volume'],create_if_missing=False,version=2);cal.hydrate()
    identity=ledger.reserve(config,reservation,resource_bounds_confirmed=True)
    configfile=p/f'decoding_check_{identity}.json'
    save_checkpoint(configfile,config)
    image=modal.Image.from_id(base.IMAGE_ID)
    for name in FILES:image=image.add_local_file(str(ROOT/name),'/experiment/'+name,copy=False)
    image=image.add_local_file(str(p/'calibration_01_expected_metadata.json'),base.REMOTE_ANCHOR,copy=False)
    image=image.add_local_file(str(configfile),'/experiment/check_launch_config.json',copy=False)
    for name in ('prompts.json','masks.json'):image=image.add_local_file(str(old/name),'/experiment/check_'+name,copy=False)
    app=modal.App.lookup(app_name,create_if_missing=True)
    if not app.app_id:raise ValueError('Missing app ID')
    volume=modal.Volume.from_name(volume_name,create_if_missing=True,version=2);volume.hydrate()
    deadline=time.time()+SECONDS-120
    output='/results/'+identity
    sandbox=modal.Sandbox.create('/bin/bash','-c',entry(output,'/calibration/'+readiness['calibration_subdirectory'],deadline,skip_thinking),
        app=app,name='lfm-decode-'+identity[:20],tags={'workflow':app_name,'configuration':identity},image=image,
        gpu='A100-80GB',timeout=SECONDS,cpu=(4,4),memory=(65536,98304),
        env={'PYTHONPATH':'/experiment','HF_HOME':'/tmp/lfm-decode-cache','HF_HUB_DISABLE_IMPLICIT_TOKEN':'1',
             'PYTHONDONTWRITEBYTECODE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'4'},
        volumes={'/calibration':cal.with_mount_options(read_only=True),'/results':volume},workdir='/experiment')
    ledger.record_launch(identity,app_id=app.app_id,call_id=sandbox.object_id)
    evidence={'state':'launched','app_id':app.app_id,'sandbox_id':sandbox.object_id,'configuration':identity,
        'reserved_usd':str(reservation.worst_case_usd()),'deadline_epoch':deadline,'results_volume':volume_name,
        'results_path':output,'dashboard_url':app.get_dashboard_url(),'maximum_attempts':4}
    save_checkpoint(p/(evidence_name+'_launch.json'),evidence)
    print(json.dumps(evidence,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true')
    parser.add_argument('--skip-thinking',action='store_true')
    args=parser.parse_args()
    main(args.launch,args.skip_thinking)
