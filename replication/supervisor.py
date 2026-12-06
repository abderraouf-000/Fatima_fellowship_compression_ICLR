"""Single worker supervisor with deadline, durable logs, and no automatic retries."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
from replication.protocol import inventory,atomic_json

def run_group(calibration,seed,deadline,root='/outputs/qwen-two-seed-20261206/receipts'):
    records=[r for r in inventory() if r['calibration']==calibration and r['seed']==seed]
    if len(records)!=16:raise ValueError('Unknown group')
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    for row in records:
        identity=row['identity']
        if (root/(identity+'.complete.json')).exists():
            # Do not trust arbitrary completion files to skip scientific work.
            receipt=json.loads((root/(identity+'.complete.json')).read_text())
            if receipt.get('identity')!=identity or receipt.get('status')!='complete':raise ValueError('Bad completion')
            import hashlib
            for artifact in receipt['artifacts']:
                if hashlib.sha256(Path(artifact['path']).read_bytes()).hexdigest()!=artifact['sha256']:raise ValueError('Changed completion artifact')
            continue
        if (root/(identity+'.started.json')).exists():raise RuntimeError('Interrupted attempt requires reconciliation')
        remaining=deadline-time.time()
        if remaining<120:raise TimeoutError('Whole-worker deadline exhausted')
        with (root/(identity+'.log')).open('x') as log:
            proc=subprocess.Popen([sys.executable,'-m','replication.worker','--identity',identity,'--receipts',str(root),'--deadline',str(deadline)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:code=proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                raise TimeoutError('Whole-worker deadline exhausted; partial output retained')
        if code:raise RuntimeError(f'Operation failed: {identity}, exit {code}; no retry')
    atomic_json(root/f'{calibration}_{seed}.complete.json',{'status':'generation_complete','identities':[r['identity'] for r in records],'grading':'coding_pending'})
