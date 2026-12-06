"""Explicitly bounded six-worker launch. No deployment occurs without --launch.

Requires a completed cloud preflight and explicit numeric budget. Reservations
are permanent even if a submit fails. A recorded/ambiguous launch is never repeated.
"""
import argparse,hashlib,json,subprocess,time
from decimal import Decimal
from pathlib import Path
from replication.protocol import DATASETS,SEEDS,atomic_json,inventory
from replication.quote import quote
ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/'replication_evidence'

def main():
 p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--recover-empty-deployment',action='store_true');p.add_argument('--cap-usd',type=Decimal);p.add_argument('--preflight',type=Path,required=True)
 a=p.parse_args();report=json.loads(a.preflight.read_text())
 if report.get('status')!='passed':raise ValueError('Cloud preflight did not pass')
 if set(report['tasks'])!=set(('humaneval','mbpp','gsm8k','minerva_math500','mathqa')):raise ValueError('Missing task')
 rates=json.loads(subprocess.check_output(['/Users/tausifiqbal/Library/Python/3.13/bin/modal','billing','rates','--json'],text=True))
 pricing=quote(rates)
 # An explicit allowance; not a claim that storage beyond this bound is prepaid.
 ancillary=Decimal('75.00')
 prep_records=[path for path in EVIDENCE.glob('*attempt_*.json') if path.name.startswith(('cpu_preflight','data_preflight','grader_package'))]
 preparation=sum((Decimal(json.loads(path.read_text())['reserved_usd']) for path in prep_records),Decimal(0))
 maximum=Decimal(pricing['compute_ceiling_usd'])+ancillary+preparation
 source={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for folder in ('src','replication') for f in sorted((ROOT/folder).rglob('*.py'))}
 plan={'preparation_reserved_usd':str(preparation),'storage_policy':{'maximum_new_gib':350,'days':31,'egress_allowance_gib':5},'pricing':pricing,'ancillary_hold_usd':str(ancillary),'maximum_reserved_usd':str(maximum),'rates':rates,'source':source,'preflight_sha256':hashlib.sha256(a.preflight.read_bytes()).hexdigest(),'jobs':inventory(),'status':'prepared'}
 if not a.launch:print(json.dumps({'pricing':pricing,'maximum_reserved_usd':str(maximum),'launch':False},indent=2));return
 if a.cap_usd is None or a.cap_usd<maximum:raise ValueError('Explicit cap below whole-attempt reservation')
 import modal
 # Reserve the entire attempt before any deployment or function submission.
 path=EVIDENCE/'gpu_launch_01.json'
 plan.update(status='reserved_before_submit',approved_cap_usd=str(a.cap_usd),reserved_at=time.time(),submissions={})
 if a.recover_empty_deployment:
  previous=json.loads(path.read_text())
  if previous.get('submissions') or previous.get('status')!='failed_or_ambiguous_do_not_relaunch' or previous.get('error')!="NotFoundError(\"Volume 'qwen-two-seed-results-20261206' not found in environment 'main'\")":
   raise ValueError('Recovery only permits the verified pre-submission volume failure')
  apps=json.loads(subprocess.check_output(['/Users/tausifiqbal/Library/Python/3.13/bin/modal','app','list','--json'],text=True))
  failed=[app for app in apps if app['app_id']=='ap-9xi8ibigfCF3gVMRI6T979']
  if len(failed)!=1 or failed[0]['state']!='stopped' or str(failed[0]['tasks'])!='0':raise ValueError('Original deployment not verified stopped')
  if Decimal(previous['maximum_reserved_usd'])!=maximum:raise ValueError('Reservation changed')
  snapshot=EVIDENCE/'gpu_launch_01_pre_submission_failure.json'
  with snapshot.open('x') as f:json.dump(previous,f,indent=2)
  plan['reservation_reused_before_any_submission']=True
  plan['reserved_at']=previous['reserved_at']
  plan['recovery_evidence']=failed
  atomic_json(path,plan)
 else:
  with path.open('x') as f:json.dump(plan,f,indent=2)
 modal.Volume.objects.create('qwen-two-seed-results-20261206',allow_existing=True)
 from replication.modal_job import app,run_group
 try:
  with app.run(detach=True):
   for calibration in DATASETS:
    for seed in SEEDS:
     key=f'{calibration}_{seed}'
     authorization={'status':'reserved_before_submit','calibration':calibration,'seed':seed,'source':source,'max_seconds':21600,'storage_policy':plan['storage_policy']}
     plan['submissions'][key]={'status':'submitting'};atomic_json(path,plan)
     call=run_group.spawn(calibration,seed,authorization)
     plan['submissions'][key]={'status':'submitted','call_id':call.object_id,'submitted_at':time.time()};atomic_json(path,plan)
     print(json.dumps({'worker':key,'call_id':call.object_id}),flush=True)
  plan['status']='submitted';atomic_json(path,plan)
 except BaseException as e:
  plan['status']='failed_or_ambiguous_do_not_relaunch';plan['error']=repr(e);atomic_json(path,plan);raise

if __name__=='__main__':main()
