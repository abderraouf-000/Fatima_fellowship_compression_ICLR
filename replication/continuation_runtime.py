"""Approved continuation entrypoint; original scientific modules stay unchanged."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from replication.continuation_admission import archive_interrupted, classify
from replication.protocol import inventory


def admit_and_archive(manifest, key, root, approved_interrupted):
    root = Path(root)
    group = manifest['groups'][key]
    calibration, seed = key.rsplit('_', 1)
    rows = [r for r in inventory() if r['calibration']==calibration and r['seed']==int(seed)]
    files = {}
    for row in rows:
        identity = row['identity']
        complete = root/(identity+'.complete.json')
        paths = [complete] if complete.exists() else list(root.glob(identity+'.*'))
        files.update({p.name:p.read_bytes() for p in paths if p.is_file()})
    actual = classify(rows, files, manifest['provider_states'][key]['state'])
    if actual != group:
        raise ValueError('Continuation frontier changed since admission')
    # All completed artifacts must remain identical, not only their receipts.
    for item in group['completed']:
        receipt = json.loads(files[item['identity']+'.complete.json'])
        for artifact in receipt['artifacts']:
            path = Path(artifact['path'])
            if path.stat().st_size != artifact['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest()!=artifact['sha256']:
                raise ValueError('Completed artifact changed; refusing continuation')
    archive_interrupted(root, group, 'continuation_02', approved_interrupted)


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--sha256',required=True)
    p.add_argument('--group',required=True);p.add_argument('--deadline',type=float,required=True)
    p.add_argument('--approve-interrupted',action='store_true');a=p.parse_args()
    if os.environ.get('QWEN_REPLICATION_GPU_WORKER')!='authorized-cloud-worker':
        raise RuntimeError('Cloud execution only')
    raw=Path(a.manifest).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=a.sha256:raise ValueError('Manifest changed')
    manifest=json.loads(raw)
    if manifest['status']!='frozen_pending_approval':raise ValueError('Unfrozen continuation')
    root=Path('/outputs/qwen-two-seed-20261206/receipts')
    admit_and_archive(manifest,a.group,root,a.approve_interrupted)
    calibration,seed=a.group.rsplit('_',1)
    from replication.supervisor import run_group
    run_group(calibration,int(seed),a.deadline,root)


if __name__=='__main__':main()
