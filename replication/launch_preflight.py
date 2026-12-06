"""One bounded, user-authorized CPU check; exclusive reservation prevents repeats."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/'replication_evidence'
MODAL='/Users/tausifiqbal/Library/Python/3.13/bin/modal'


def main():
    import modal
    EVIDENCE.mkdir(exist_ok=True)
    rates=json.loads(subprocess.check_output([MODAL,'billing','rates','--json'],text=True))
    from decimal import Decimal
    cost=(Decimal(rates['cpu_hour_cost_sandbox'])*2+Decimal(rates['mem_gib_hour_cost_sandbox'])*8)*Decimal(600)/3600
    if cost>Decimal('.75'):raise ValueError('Preflight exceeds cap')
    source=ROOT/'replication/cloud_preflight.py'
    record=dict(kind='cpu_preflight',reserved_usd='0.75',compute_ceiling_usd=str(cost),
        seconds=600,cpu=[2,2],memory_mib=[8192,8192],gpu=False,retries=False,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),rates=rates,
        status='reserved_before_create',created_at=time.time())
    path=EVIDENCE/'cpu_preflight_attempt_01.json'
    with path.open('x') as f:json.dump(record,f,indent=2)
    image=modal.Image.from_id('im-kkPBL08aPkFveTcQeaBiHv').add_local_file(str(source),'/checks/cloud_preflight.py',copy=False)
    try:
        sb=modal.Sandbox.create('/bin/bash','-c','if [ -x /.uv/.venv/bin/python ]; then exec /.uv/.venv/bin/python /checks/cloud_preflight.py; else exec python /checks/cloud_preflight.py; fi',
            app=modal.App.lookup('qwen3-score-variation',create_if_missing=False),image=image,
            timeout=600,cpu=(2,2),memory=(8192,8192),gpu=None,block_network=True,
            include_oidc_identity_token=False,secrets=[],volumes={'/cache':modal.Volume.from_name('qwen3-score-hf-cache',create_if_missing=False)})
        record.update(status='submitted',sandbox_id=sb.object_id)
        path.write_text(json.dumps(record,indent=2))
        print(json.dumps({'sandbox_id':sb.object_id,'cap_usd':'.75'}))
    except BaseException as e:
        record.update(status='failed_or_ambiguous',error=repr(e));path.write_text(json.dumps(record,indent=2));raise
if __name__=='__main__':main()
