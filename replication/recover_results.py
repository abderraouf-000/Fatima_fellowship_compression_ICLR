"""Read-only, checksum-verified recovery of completed evaluation outputs."""
import hashlib,json
from pathlib import Path
from replication.protocol import inventory,atomic_json
ROOT=Path(__file__).resolve().parents[1]

def main():
 import modal,argparse
 parser=argparse.ArgumentParser();parser.add_argument('--identity',action='append');args=parser.parse_args()
 selected=set(args.identity or [])
 if selected-set(r['identity'] for r in inventory() if r['kind']=='evaluation'):raise ValueError('Unknown evaluation identity')
 volume=modal.Volume.from_name('qwen-two-seed-results-20261206',create_if_missing=False)
 output=ROOT/'replication_evidence/recovered';recovered=[]
 for row in inventory():
  if row['kind']!='evaluation' or selected and row['identity'] not in selected:continue
  identity=row['identity'];dest=output/identity
  if (dest/'verified.json').exists():continue
  prefix='qwen-two-seed-20261206/receipts/'+identity
  try:raw=b''.join(volume.read_file(prefix+'.complete.json'))
  except (modal.exception.NotFoundError, FileNotFoundError):continue
  receipt=json.loads(raw)
  if receipt['identity']!=identity or receipt['status']!='complete':raise ValueError('Receipt mismatch')
  expected={identity+'.samples.json',identity+'.masks.json'}
  if {Path(a['path']).name for a in receipt['artifacts']}!=expected:raise ValueError('Unexpected artifacts')
  dest.mkdir(parents=True,exist_ok=True)
  for artifact in receipt['artifacts']:
   path=artifact['path']
   if not path.startswith('/outputs/'+prefix):raise ValueError('Unexpected artifact path')
   data=b''.join(volume.read_file(path.removeprefix('/outputs/')))
   if len(data)!=artifact['bytes'] or hashlib.sha256(data).hexdigest()!=artifact['sha256']:raise ValueError('Artifact checksum mismatch')
   target=dest/Path(path).name
   if target.exists():
    if target.read_bytes()!=data:raise ValueError('Existing saved artifact changed')
   else:
    with target.open('xb') as f:f.write(data)
  atomic_json(dest/'verified.json',{'operation':row,'receipt':receipt,'receipt_sha256':hashlib.sha256(raw).hexdigest()})
  recovered.append({'identity':identity,'calibration':row['calibration'],'seed':row['seed'],'method':row['config']['pruning_strategy'],'task':row['config']['eval_task']})
 print(json.dumps(recovered,indent=2))
if __name__=='__main__':main()
