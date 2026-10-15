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
FULL_STAGE='lfm_full_humaneval_forced_skip_50pct'
APP='lfm-decoding-check'
VOLUME='lfm-decoding-check-results-v2'
SECONDS=1800
FILES=base.FILES+['scripts/launch_lfm_decoding_check.py','scripts/lfm_decoding_check.py','tests/test_lfm_decoding_check.py']
OLD='1a0871a4d39059634e22ecf2a11529e943242795fcaddea45bcc85a49e4489bd'


FAILED_FULL='4206d8cd9b581a3d280aa1da2bd89f0840250e0ebb3f2e85ade7197ba5636768'

def admission(snapshot, stage=STAGE, retry_zero=False):
    if any(v['status']!='complete' for v in snapshot['reservations'].values()):
        raise ValueError('Unreconciled reservation: do not launch')
    previous={k:v for k,v in snapshot['reservations'].items() if v['config'].get('stage')==stage}
    if retry_zero:
        if stage != FULL_STAGE or set(previous) != {FAILED_FULL} or not previous[FAILED_FULL].get('resources_terminated'):
            raise ValueError('Only the reconciled zero-progress failed full attempt can be retried once')
    elif previous:
        raise ValueError('This check was already reserved: no automatic retry')


def quote(rates, seconds=SECONDS):
    return replace(base.quote(rates),max_runtime_seconds=seconds,
        resource_bounds_reference=f'One existing-image A10080GB Sandbox,{seconds}s provider whole lifetime,CPU4 hard,RAM96GiB hard; no retries/children/builds; bounded frozen question set x2048tokens; no code execution; result volume <0.1GiB retained at most31days; ephemeral cache;read-only calibration.')


def entry(output,calibration,deadline,skip_thinking=False,full=False):
    original=base.entry_command(output,calibration,deadline,False)
    setup=original[:original.index('exec ')]
    setup += '"$PILOT_PY" -B -m pytest --assert=plain -p no:cacheprovider -q /experiment/tests/test_lfm_decoding_check.py\n'
    if full:
        setup += '"$PILOT_PY" -B -m pytest --assert=plain -p no:cacheprovider -q /experiment/tests/test_lfm_full_humaneval.py\n'
    flag=' --skip-thinking' if skip_thinking else ''
    if full: flag+=' --full-humaneval'
    return setup+f'exec "$PILOT_PY" -B /experiment/scripts/lfm_decoding_check.py --output {output} --calibration {calibration} --anchor {base.REMOTE_ANCHOR} --deadline {deadline}{flag}\n'


def main(launch=False,skip_thinking=False,full=False,retry_zero=False):
    if full and not skip_thinking: raise ValueError('Full evaluation requires approved reasoning prefill')
    stage=FULL_STAGE if full else (SKIP_STAGE if skip_thinking else STAGE)
    app_name='lfm-humaneval-full' if full else ('lfm-reasoning-skip-check' if skip_thinking else APP)
    volume_name='lfm-humaneval-full-results-v2' if full else ('lfm-reasoning-skip-results-v2' if skip_thinking else VOLUME)
    evidence_name=('humaneval_full_02' if retry_zero else 'humaneval_full_01') if full else ('reasoning_skip_01' if skip_thinking else 'decoding_check_01')
    seconds=(18000 if retry_zero else 21600) if full else SECONDS
    files=FILES+(['configs/lfm_humaneval_manifest.json','tests/test_lfm_full_humaneval.py'] if full else [])
    p=base.PREPARATION
    if retry_zero:
        evidence=json.loads((p/'humaneval_full_01_failure.json').read_text())
        if not full or evidence.get('configuration') != FAILED_FULL or evidence.get('exit_code') != 1 or evidence.get('saved_outputs') != 0:
            raise ValueError('Missing verified zero-progress failure evidence')
    readiness=base.verify_readiness(p/'intake.json',p/'budget.json',p/'evaluation_pilot_proposal.json',base.MANIFEST,p/'calibration_01_expected_metadata.json')
    old=p/'pilot_02_stopped_artifacts'/OLD
    for name in ('prompts.json','masks.json'): read_checkpoint(old/name)
    rates=base.command_json([base.MODAL,'billing','rates','--json'])
    reservation=quote(rates,seconds)
    if full:
        from scripts.lfm_decoding_check import full_items
        full_items(json.loads((ROOT/'configs/lfm_humaneval_manifest.json').read_text()))
    config={'stage':stage,'readiness':readiness,'native_generation':NATIVE,'max_new_tokens':2048,
        'reasoning_end_prefilled':skip_thinking,
        'item':'all164HumanEval' if full else 'humaneval_0','seed':1234,'maximum_attempts':656 if full else 4,'pruning_ratio':0.5,
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'source_files':{name:base._hash(ROOT/name) for name in files},
        'old_artifacts':{name:base._hash(old/name) for name in ('prompts.json','masks.json')},
        'image':base.IMAGE_ID,'lifetime_seconds':seconds,'gpu':'A100-80GB','cpu':[4,4],
        'memory_mib':[65536,98304],'results_volume':volume_name,'automatic_retries':False,
        'user_authorization':('User authorized proceeding from verified previous experiment to matched evaluation; full HumanEval, same saved calibration and masks, reasoning skipped' if full else ('User requested skipping reasoning on failed cases, update Site first then start diagnostic' if skip_thinking else 'User: go ahead make sure the setting are correct hyperparams and everything else'))}
    ledger=BudgetLedger(p/'budget.json')
    config['retry_of']=FAILED_FULL if retry_zero else None
    admission(ledger.snapshot(),stage,retry_zero)
    if not launch:
        print(json.dumps({'ready':True,'reserved_usd':str(reservation.worst_case_usd()),'config':config},indent=2));return
    base.assert_clean_pushed()
    subprocess.run([str(ROOT/'.venv-cpu/bin/python'),'-m','pytest','-q',*[f for f in files if f.startswith('tests/')]],cwd=ROOT,check=True)
    base.assert_clean_pushed()
    if any(base._hash(ROOT/f)!=h for f,h in config['source_files'].items()):raise ValueError('Source changed')
    if base.command_json([base.MODAL,'container','list','--json']):raise ValueError('Active containers: do not overlap')
    admission(ledger.snapshot(),stage,retry_zero)
    if retry_zero:
        import modal
        prior=modal.Sandbox.from_id(ledger.snapshot()['reservations'][FAILED_FULL]['call_id'])
        if prior.poll()!=1: raise ValueError('Previous attempt termination changed')
        if base.command_json([base.MODAL,'volume','ls',volume_name,'--json']):
            raise ValueError('Prior volume not empty: cannot repeat attempted answers')
    import modal
    cal=modal.Volume.from_name(readiness['calibration_volume'],create_if_missing=False,version=2);cal.hydrate()
    identity=ledger.reserve(config,reservation,resource_bounds_confirmed=True)
    configfile=p/f'decoding_check_{identity}.json'
    save_checkpoint(configfile,config)
    image=modal.Image.from_id(base.IMAGE_ID)
    for name in files:image=image.add_local_file(str(ROOT/name),'/experiment/'+name,copy=False)
    image=image.add_local_file(str(p/'calibration_01_expected_metadata.json'),base.REMOTE_ANCHOR,copy=False)
    image=image.add_local_file(str(configfile),'/experiment/check_launch_config.json',copy=False)
    for name in ('prompts.json','masks.json'):image=image.add_local_file(str(old/name),'/experiment/check_'+name,copy=False)
    app=modal.App.lookup(app_name,create_if_missing=True)
    if not app.app_id:raise ValueError('Missing app ID')
    volume=modal.Volume.from_name(volume_name,create_if_missing=True,version=2);volume.hydrate()
    deadline=time.time()+seconds-120
    output='/results/'+identity
    sandbox=modal.Sandbox.create('/bin/bash','-c',entry(output,'/calibration/'+readiness['calibration_subdirectory'],deadline,skip_thinking,full),
        app=app,name='lfm-decode-'+identity[:20],tags={'workflow':app_name,'configuration':identity},image=image,
        gpu='A100-80GB',timeout=seconds,cpu=(4,4),memory=(65536,98304),
        env={'PYTHONPATH':'/experiment','HF_HOME':'/tmp/lfm-decode-cache','HF_HUB_DISABLE_IMPLICIT_TOKEN':'1',
             'PYTHONDONTWRITEBYTECODE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'4'},
        volumes={'/calibration':cal.with_mount_options(read_only=True),'/results':volume},workdir='/experiment')
    ledger.record_launch(identity,app_id=app.app_id,call_id=sandbox.object_id)
    evidence={'state':'launched','app_id':app.app_id,'sandbox_id':sandbox.object_id,'configuration':identity,
        'reserved_usd':str(reservation.worst_case_usd()),'deadline_epoch':deadline,'results_volume':volume_name,
        'results_path':output,'dashboard_url':app.get_dashboard_url(),'maximum_attempts':656 if full else 4,
        'whole_resource_lifetime_seconds':seconds}
    save_checkpoint(p/(evidence_name+'_launch.json'),evidence)
    print(json.dumps(evidence,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true')
    parser.add_argument('--skip-thinking',action='store_true')
    parser.add_argument('--full-humaneval',action='store_true')
    parser.add_argument('--retry-zero-progress',action='store_true')
    args=parser.parse_args()
    main(args.launch,args.skip_thinking,args.full_humaneval,args.retry_zero_progress)
