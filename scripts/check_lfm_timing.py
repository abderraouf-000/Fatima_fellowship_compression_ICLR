"""Read-only provider status/recovery; no creates, executions or retries."""
import json
from pathlib import Path
import sys
import time
import subprocess
import asyncio
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.launch_lfm_timing import ATTEMPT
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash

async def provider_terminal_evidence(ledger,exit_code):
    """Read provider timestamps, never infer termination from worker logs."""
    from modal.client import _Client
    from modal_proto import api_pb2
    client=await _Client.from_env()
    sb=ledger['sandbox_id']
    task=await client.stub.SandboxGetTaskId(api_pb2.SandboxGetTaskIdRequest(sandbox_id=sb,timeout=5),retry=None,timeout=15)
    info=await client.stub.TaskGetInfo(api_pb2.TaskGetInfoRequest(task_id=task.task_id),retry=None,timeout=15)
    observed=time.time()
    if info.app_id!='ap-RIGtQ0a0hndnWQ8Mw8p1vv' or info.info.sandbox_id!=sb:
        raise ValueError('Provider terminal identity mismatch')
    if not ledger['created_epoch']<=info.info.started_at<=info.info.finished_at<=observed:
        raise ValueError('Provider terminal timestamps invalid')
    if exit_code is None:raise ValueError('Provider poll must confirm terminal status')
    return dict(sandbox_id=sb,task_id=task.task_id,app_id=info.app_id,
        started_at=info.info.started_at,finished_at=info.info.finished_at,
        observed_epoch=observed,exit_code=exit_code,source='Modal TaskGetInfo plus Sandbox.poll')

def check():
    import modal
    ledger,_=read_checkpoint(ATTEMPT/'ledger.json')
    if not ledger.get('sandbox_id'):raise ValueError('No confirmed sandbox identity; do not repeat launch')
    sb=modal.Sandbox.from_id(ledger['sandbox_id']);code=sb.poll()
    volume=modal.Volume.from_name(ledger['volume'],create_if_missing=False)
    out=ATTEMPT/'recovered';records={}
    def recover(entry):
        name=Path(entry.path).name
        if name!=entry.path.lstrip('/'):raise ValueError('Unexpected nested timing file')
        if (out/name).exists():obj,h=read_checkpoint(out/name)
        else:
            raw=b''.join(volume.read_file(entry.path));e=json.loads(raw)
            if e['schema_version']!=1 or canonical_hash(e['payload'])!=e['payload_sha256']:raise ValueError('Bad remote checksum')
            obj=e['payload'];h=save_checkpoint(out/name,obj)
        return name,h
    entries=[e for e in volume.iterdir('/') if e.path.endswith('.json')]
    with ThreadPoolExecutor(max_workers=4) as pool:
        records=dict(pool.map(recover,entries))
    status=dict(epoch=time.time(),sandbox_id=ledger['sandbox_id'],exit_code=code,files=records,
        pairs=sum(n.startswith('pair_') for n in records),loaded='loaded.json' in records,
        failed='failure.json' in records,complete='complete.json' in records)
    path=ATTEMPT/'latest_status.json'
    old=read_checkpoint(path)[1] if path.exists() else None
    save_checkpoint(path,status,expected_previous_sha256=old)
    if code is not None:
        terminal=ATTEMPT/'provider_terminal.json'
        if not terminal.exists():
            try:save_checkpoint(terminal,asyncio.run(provider_terminal_evidence(ledger,code)))
            except Exception as error:print('Provider timestamp unavailable; retain conservative observation bound:',repr(error))
        logs=ATTEMPT/'terminal_logs.json'
        if not logs.exists():save_checkpoint(logs,dict(stdout=sb.stdout.read(),stderr=sb.stderr.read(),exit_code=code))
        billing=ATTEMPT/'billing_initial.json'
        if not billing.exists():
            rows=json.loads(subprocess.check_output(['/Users/tausifiqbal/Library/Python/3.13/bin/modal','billing','report','--for','today','--resolution','h','--json'],text=True))
            save_checkpoint(billing,dict(observed_epoch=time.time(),rows=rows,note='Provider-reported app/hour usage, subject to late adjustments; not final invoice.'))
        ledger,digest=read_checkpoint(ATTEMPT/'ledger.json')
        if ledger.get('status')=='submitted':
            ledger.update(status='terminal',exit_code=code,recovered_files=records,terminal_observed_epoch=time.time())
            save_checkpoint(ATTEMPT/'ledger.json',ledger,expected_previous_sha256=digest)
    print(json.dumps({k:v for k,v in status.items() if k!='files'}))
    if status['failed']:print(read_checkpoint(out/'failure.json')[0])
    return status

if __name__=='__main__':check()
