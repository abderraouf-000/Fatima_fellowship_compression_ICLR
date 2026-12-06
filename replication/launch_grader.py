"""Bounded official-code grading with no network, secrets, volumes, or GPU."""
import argparse,hashlib,json,subprocess
from pathlib import Path
from decimal import Decimal
from replication.execution_spec import GRADER_TIMEOUT_SECONDS, GRADER_RESERVATION_USD
ROOT=Path(__file__).resolve().parents[1];EVIDENCE=ROOT/'replication_evidence'

def main():
 p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--cache-sha256',required=True);p.add_argument('--attempt',required=True);a=p.parse_args()
 if not a.attempt.replace('_','').isalnum():raise ValueError('Invalid attempt name')
 if hashlib.sha256(a.cache.read_bytes()).hexdigest()!=a.cache_sha256:raise ValueError('Cache checksum mismatch')
 bundle_hash=hashlib.sha256(a.bundle.read_bytes()).hexdigest()
 # GPU reservation and storage hold remain permanent; only consume the explicit
 # ancillary grading allowance. Reference fixtures already used three $1 slots.
 ledger=json.loads((EVIDENCE/'gpu_launch_01.json').read_text())
 if ledger.get('approved_cap_usd')!='230':raise ValueError('Missing approved phase cap')
 reserve_storage=Decimal('350')*Decimal('0.09')*Decimal(31)/Decimal(30)+Decimal('5')*Decimal('0.04')
 prior=[]
 for evidence in EVIDENCE.glob('*.json'):
  try:value=json.loads(evidence.read_text())
  except (ValueError,OSError):continue
  if isinstance(value,dict) and value.get('bundle_sha256') and value.get('cache_sha256') and 'reserved_usd' in value:
   prior.append(value)
 if any(x['bundle_sha256']==bundle_hash for x in prior):raise ValueError('Bundle already has a grading attempt; reconcile instead of retrying')
 spent=sum((Decimal(x['reserved_usd']) for x in prior),Decimal(0))
 if spent+Decimal(GRADER_RESERVATION_USD)+reserve_storage>Decimal(ledger['ancillary_hold_usd']):raise ValueError('Ancillary reservation would exceed approved hold')
 rates=json.loads(subprocess.check_output(['/Users/tausifiqbal/Library/Python/3.13/bin/modal','billing','rates','--json'],text=True))
 cost=(Decimal(rates['cpu_hour_cost_sandbox'])+4*Decimal(rates['mem_gib_hour_cost_sandbox']))*Decimal(GRADER_TIMEOUT_SECONDS)/3600
 if cost>Decimal(GRADER_RESERVATION_USD):raise ValueError('CPU grading exceeds attempt limit')
 record={'status':'reserved_before_create','reserved_usd':GRADER_RESERVATION_USD,'compute_ceiling_usd':str(cost),'seconds':GRADER_TIMEOUT_SECONDS,'cpu':[1,1],'memory_mib':[4096,4096],'grader_source_sha256':hashlib.sha256((ROOT/'replication/grade_saved.py').read_bytes()).hexdigest(),'prior_grading_reserved_usd':str(spent),'storage_egress_hold_usd':str(reserve_storage),'bundle_sha256':bundle_hash,'cache_sha256':a.cache_sha256,'network':False,'secrets':False,'volumes':False,'gpu':False}
 path=EVIDENCE/(a.attempt+'.json')
 with path.open('x') as f:json.dump(record,f,indent=2)
 import modal
 image=modal.Image.from_id('im-kkPBL08aPkFveTcQeaBiHv')
 image=image.add_local_file(str(a.bundle.resolve()),'/inputs/bundle.json',copy=False).add_local_file(str(a.cache.resolve()),'/inputs/cache.tar.gz',copy=False)
 image=image.add_local_file(str(ROOT/'replication/grade_saved.py'),'/inputs/grade_saved.py',copy=False)
 entry='import tarfile; tarfile.open("/inputs/cache.tar.gz").extractall("/prepared",filter="data")'
 command='set -eu; P=/.uv/.venv/bin/python; "$P" -c '+__import__('shlex').quote(entry)+'; exec "$P" /inputs/grade_saved.py --bundle /inputs/bundle.json --sha256 '+bundle_hash
 try:
  sb=modal.Sandbox.create('/bin/bash','-c',command,app=modal.App.lookup('qwen3-score-variation',create_if_missing=False),image=image,timeout=GRADER_TIMEOUT_SECONDS,cpu=(1,1),memory=(4096,4096),gpu=None,block_network=True,include_oidc_identity_token=False,secrets=[],volumes={},network_file_systems={},env={'HF_HOME':'/prepared/hf','HF_HUB_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','HF_ALLOW_CODE_EVAL':'1','QWEN_ISOLATED_CPU_GRADER':'no-network-no-secrets-no-volumes','PYTHONDONTWRITEBYTECODE':'1'})
  record.update(status='submitted',sandbox_id=sb.object_id);path.write_text(json.dumps(record,indent=2));print(json.dumps({'sandbox_id':sb.object_id,'reserved_usd':GRADER_RESERVATION_USD}))
 except BaseException as error:record.update(status='failed_or_ambiguous',error=repr(error));path.write_text(json.dumps(record,indent=2));raise
if __name__=='__main__':main()
