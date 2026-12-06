"""One read-only snapshot. Invoke every five minutes in the active chat, no scheduler."""
import json,time
from pathlib import Path
from replication.protocol import inventory,atomic_json
from replication.progress import summarize
ROOT=Path(__file__).resolve().parents[1]

def main():
 import modal
 ledger=json.loads((ROOT/'replication_evidence/gpu_launch_01.json').read_text())
 phase='original'
 for continuation_path in sorted((ROOT/'replication_evidence').glob('gpu_continuation_*.json')):
  continuation=json.loads(continuation_path.read_text())
  # Keep original launch evidence immutable; follow only the new recorded IDs.
  ledger=dict(ledger,submissions={**ledger['submissions'],**continuation.get('submissions',{})})
  phase=continuation.get('attempt_label',continuation_path.stem.removeprefix('gpu_'))
 volume=modal.Volume.from_name('qwen-two-seed-results-20261206',create_if_missing=False)
 report={'checked_at':time.time(),'execution_phase':phase,'workers':{}}
 previous_path=ROOT/'replication_evidence/latest_progress.json'
 previous=json.loads(previous_path.read_text()).get('workers',{}) if previous_path.exists() else {}
 for key,attempt in ledger['submissions'].items():
  if 'call_id' not in attempt:report['workers'][key]={'state':'ambiguous_submission'};continue
  calibration,seed=key.rsplit('_',1);seed=int(seed)
  records=[r for r in inventory() if r['calibration']==calibration and r['seed']==seed]
  old=previous.get(key,{})
  confirmed=old.get('completed_operations',0) if old.get('call_id')==attempt['call_id'] else 0
  if not isinstance(confirmed,int) or not 0<=confirmed<=len(records):raise ValueError('Invalid prior progress')
  done=confirmed;current=None
  # Completed receipts are immutable; recovery verifies their artifact hashes.
  for row in records[confirmed:]:
   prefix='qwen-two-seed-20261206/receipts/'+row['identity']
   try:
    status=json.loads(b''.join(volume.read_file(prefix+'.status.json')))
   except (modal.exception.NotFoundError, FileNotFoundError):
    current={'state':'not_yet_visible','kind':row['kind']};break
   if status.get('status')=='complete':done+=1;continue
   current={'state':status.get('status'),'kind':row['kind'],'identity':row['identity']}
   if status.get('status')=='failed':current['error']=status.get('error');break
   try:
    log=b''.join(volume.read_file(prefix+'.log')).decode(errors='replace')
    current['progress']=summarize(log,time.time()-status['started'])
   except (modal.exception.NotFoundError, FileNotFoundError):pass
   break
  function_state='active';function_error=None
  try:
   modal.FunctionCall.from_id(attempt['call_id']).get(timeout=0)
   function_state='complete'
  except TimeoutError:pass
  except Exception as error:
   function_state='failed';function_error=repr(error)
   current=dict(current or {},state='failed',function_error=function_error)
  report['workers'][key]={'completed_operations':done,'total_operations':16,'current':current,'call_id':attempt['call_id'],'function_state':function_state,'function_error':function_error}
 atomic_json(ROOT/'replication_evidence/latest_progress.json',report)
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
