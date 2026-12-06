"""Bounded CPU data/import verification; no GPU or model downloads."""
import hashlib,json,subprocess,time
from pathlib import Path
from decimal import Decimal
ROOT=Path(__file__).resolve().parents[1];EVIDENCE=ROOT/'replication_evidence'

def main():
 import modal
 rates=json.loads(subprocess.check_output(['/Users/tausifiqbal/Library/Python/3.13/bin/modal','billing','rates','--json'],text=True))
 cost=(Decimal(rates['cpu_hour_cost_sandbox'])*2+Decimal(rates['mem_gib_hour_cost_sandbox'])*8)*Decimal(900)/3600
 record={'status':'reserved_before_create','reserved_usd':'2.00','compute_ceiling_usd':str(cost),'seconds':900,'cpu':[2,2],'memory_mib':[8192,8192],'gpu':False,'retries':False,'rates':rates,'source':{}}
 files=[p for directory in ('src','replication','tests') for p in (ROOT/directory).rglob('*.py')]
 for p in files:record['source'][str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
 path=EVIDENCE/'data_preflight_attempt_04.json'
 with path.open('x') as f:json.dump(record,f,indent=2)
 image=modal.Image.from_id('im-kkPBL08aPkFveTcQeaBiHv')
 for p in files:image=image.add_local_file(str(p),'/experiment/'+str(p.relative_to(ROOT)),copy=False)
 volume=modal.Volume.from_name('qwen-two-seed-prepared-20261206',create_if_missing=True)
 try:
  sb=modal.Sandbox.create('/bin/bash','-c','set -eu; P=/.uv/.venv/bin/python; "$P" -m ensurepip --upgrade; "$P" -m pip install --target /prepared/antlr411 --no-deps antlr4-python3-runtime==4.11.0; export PYTHONPATH=/prepared/antlr411:/prepared/runtime_v2:/experiment; "$P" -m unittest discover -s tests -p "test_*.py"; exec "$P" -m replication.data_preflight',app=modal.App.lookup('qwen3-score-variation',create_if_missing=False),image=image,timeout=900,cpu=(2,2),memory=(8192,8192),gpu=None,include_oidc_identity_token=False,secrets=[],volumes={'/prepared':volume},workdir='/experiment',env={'PYTHONPATH':'/experiment','HF_HOME':'/prepared/hf','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_DISABLE_TELEMETRY':'1','HF_ALLOW_CODE_EVAL':'1'})
  record.update(status='submitted',sandbox_id=sb.object_id);path.write_text(json.dumps(record,indent=2));print(json.dumps({'sandbox_id':sb.object_id,'reserved_usd':'2.00'}))
 except BaseException as e:record.update(status='failed_or_ambiguous',error=repr(e));path.write_text(json.dumps(record,indent=2));raise
if __name__=='__main__':main()
