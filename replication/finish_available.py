"""Recover completed tasks and optionally submit each ungraded coding bundle once.

No GPU operations. The existing isolated grader enforces the approved ancillary
budget before every submission. Existing attempts are collected, never retried.
"""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
from replication.protocol import inventory,atomic_json
from replication.coding_bundle import build
ROOT=Path(__file__).resolve().parents[1];E=ROOT/'replication_evidence'
CACHE_SHA='5bfbb9446c4b7a90b580f54dcc7a02e1d0edea43bba9365e6014f39ab5c6d516'

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--launch-graders',action='store_true');a=parser.parse_args()
 status=json.loads((E/'latest_progress.json').read_text());rows=inventory();ready=[]
 for group,v in status['workers'].items():
  calibration,seed=group.rsplit('_',1)
  group_rows=[r for r in rows if r['calibration']==calibration and r['seed']==int(seed)]
  if not 0<=v['completed_operations']<=len(group_rows):raise ValueError('Invalid completion count')
  ready.extend(r for r in group_rows[:v['completed_operations']] if r['kind']=='evaluation')
 missing=[r['identity'] for r in ready if not (E/'recovered'/r['identity']/'verified.json').exists()]
 if missing:
  command=[sys.executable,'-m','replication.recover_results']
  for identity in missing:command+=['--identity',identity]
  subprocess.run(command,cwd=ROOT,check=True)
 for row in ready:
  identity=row['identity'];folder=E/'recovered'/identity
  if not (folder/'verified.json').exists():continue
  verified=json.loads((folder/'verified.json').read_text())
  if verified['operation']!=row:raise ValueError('Recovered operation mismatch')
  for artifact in verified['receipt']['artifacts']:
   if hashlib.sha256((folder/Path(artifact['path']).name).read_bytes()).hexdigest()!=artifact['sha256']:raise ValueError('Recovered artifact changed')
  task=row['config']['eval_task']
  if task not in ('humaneval','mbpp'):continue
  bundle=folder/'grading_bundle.json'
  if not bundle.exists():build(folder/(identity+'.samples.json'),identity,task,'create_test' if task=='humaneval' else 'none',bundle)
  digest=hashlib.sha256(bundle.read_bytes()).hexdigest();attempts=[]
  for path in E.glob('*.json'):
   try:record=json.loads(path.read_text())
   except (ValueError,OSError):continue
   if isinstance(record,dict) and record.get('bundle_sha256')==digest and 'reserved_usd' in record:attempts.append((path,record))
  if len(attempts)>1:raise ValueError('Multiple grading attempts need reconciliation')
  if not attempts:
   print('READY_FOR_GRADING',row['calibration'],row['seed'],row['config']['pruning_strategy'],task,flush=True)
   if not a.launch_graders:continue
   subprocess.run([sys.executable,'-m','replication.launch_grader','--bundle',str(bundle),'--cache',str(E/'grader/coding_grader_cache.tar.gz'),'--cache-sha256',CACHE_SHA,'--attempt','grade_'+identity[:20]+'_01'],cwd=ROOT,check=True)
   path=E/('grade_'+identity[:20]+'_01.json');attempts=[(path,json.loads(path.read_text()))]
  path,record=attempts[0]
  result_path=path.with_suffix('.results.json')
  if result_path.exists():continue
  if 'sandbox_id' not in record:print('REQUIRES_RECONCILIATION',path.name,flush=True);continue
  import modal
  sandbox=modal.Sandbox.from_id(record['sandbox_id']);exit_code=sandbox.poll()
  if exit_code is None:continue
  stdout=sandbox.stdout.read();stderr=sandbox.stderr.read()
  path.with_suffix('.stdout.txt').write_text(stdout);path.with_suffix('.stderr.txt').write_text(stderr)
  record.update(status='completed' if exit_code==0 else 'failed',exit_code=exit_code);atomic_json(path,record)
  if exit_code:print('GRADER_FAILED',path.name,stderr[-1000:],flush=True);continue
  results=[json.loads(line.split('=',1)[1]) for line in stdout.splitlines() if line.startswith('QWEN_GRADES_JSON=')]
  if not results or any(r!=results[0] for r in results):raise ValueError('Missing/conflicting grader result')
  result=results[0]
  expected=json.loads(bundle.read_text())['samples']
  if result['identity']!=identity or result['bundle_sha256']!=digest:raise ValueError('Grader identity mismatch')
  if len(result['samples'])!=len(expected) or {r['doc_id'] for r in result['samples']}!={r['doc_id'] for r in expected}:raise ValueError('Graded coverage mismatch')
  atomic_json(result_path,result)
  print('GRADED',row['calibration'],row['seed'],row['config']['pruning_strategy'],task,result['metrics'],flush=True)
if __name__=='__main__':main()
