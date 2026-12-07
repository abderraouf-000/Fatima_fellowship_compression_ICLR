"""25% phase recovery, strict admission and reporting; never execute answers.

Cloud reads are explicit. CPU grading is delegated to the separately bounded
launcher. Every artifact belongs to the new ratio namespace; 50% answers are
never accepted as 25% results.
"""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time

from replication.frozen_tasks import TASK_SETTINGS
from replication.grade_saved import normalized
from replication.protocol import atomic_json, COMMIT, MODEL, MODEL_REVISION, digest
from replication.consolidate_results import (METRIC_COLUMNS, METHOD_LABELS, CALIBRATION_LABELS,
    finite_score, verify_aggregation, verify_coding_binding, record_configuration_mask)
from replication.ratio25_protocol import (PHASE, OUTPUT_ROOT, EVIDENCE_SUBDIR,
    inventory, calibration_refs, receipt_root, group_root)

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT/'replication_evidence'/EVIDENCE_SUBDIR
RESULT_VOLUME = 'qwen-two-seed-results-20261206'
EGRESS_LIMIT_BYTES = 20*1024**3
MAX_RECEIPT_BYTES = 128*1024
MAX_ARTIFACT_BYTES = 128*1024**2
VOLUME_READ_ATTEMPTS = 5  # Pinned Modal SDK read_block retry ceiling.


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value,indent=2,allow_nan=False)+'\n').encode()


def write_once(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=data:raise ValueError('Existing evidence differs: '+str(path))
        return
    with path.open('xb') as handle:handle.write(data)


@contextmanager
def phase_lock(evidence, name):
    evidence=Path(evidence);evidence.mkdir(parents=True,exist_ok=True)
    with (evidence/('.'+name+'.lock')).open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)


class BoundedReader:
    """Reserve every read's maximum bytes permanently before starting that read.

    Failed/ambiguous reads retain their reservation. This conservative accounting
    bounds cumulative recovery transfer even if the local process is interrupted.
    """
    def __init__(self, volume, evidence=EVIDENCE):
        self.volume=volume;self.evidence=Path(evidence)

    def reserve(self, name, maximum_bytes):
        if type(maximum_bytes) is not int or maximum_bytes<=0:raise ValueError('Invalid read bound')
        with phase_lock(self.evidence,'egress'):
            path=self.evidence/'egress.json'
            ledger=json.loads(path.read_bytes()) if path.exists() else {'phase':PHASE,'limit_bytes':EGRESS_LIMIT_BYTES,'reserved_bytes':0,'reads':[]}
            if ledger['phase']!=PHASE or ledger['limit_bytes']!=EGRESS_LIMIT_BYTES:raise ValueError('Egress ledger mismatch')
            if (type(ledger.get('reserved_bytes')) is not int or not 0<=ledger['reserved_bytes']<=EGRESS_LIMIT_BYTES
                    or any(type(item.get('maximum_bytes')) is not int or item['maximum_bytes']<=0 for item in ledger['reads'])
                    or sum(item['maximum_bytes'] for item in ledger['reads'])!=ledger['reserved_bytes']):
                raise ValueError('Egress reservations were changed or refunded')
            if ledger['reserved_bytes']+maximum_bytes>EGRESS_LIMIT_BYTES:raise ValueError('Cumulative 20 GiB recovery bound would be exceeded')
            ledger['reserved_bytes']+=maximum_bytes
            ledger['reads'].append({'name':name,'maximum_bytes':maximum_bytes,'reserved_at':time.time()})
            atomic_json(path,ledger)

    def read(self, name, maximum_bytes):
        # Volume.read_file prefetches blob blocks and may retry each block five
        # times. Check metadata first, then book that entire transfer exposure.
        entries=self.volume.listdir(name,recursive=False)
        if not entries:raise FileNotFoundError(name)
        if (len(entries)!=1 or entries[0].path.lstrip('/')!=name.lstrip('/')
                or int(entries[0].type)!=1 or type(entries[0].size) is not int
                or not 0<=entries[0].size<=maximum_bytes):
            raise ValueError('Remote file metadata exceeds permitted recovery scope or size')
        self.reserve(name,maximum_bytes*VOLUME_READ_ATTEMPTS)
        chunks=[];received=0
        for chunk in self.volume.read_file(name):
            received+=len(chunk)
            if received>maximum_bytes:raise ValueError('Remote artifact exceeds declared read bound')
            chunks.append(chunk)
        return b''.join(chunks)


def missing_exception(error):
    return isinstance(error,FileNotFoundError) or type(error).__name__=='NotFoundError'


def validate_receipt(receipt,row):
    identity=row['identity'];root=str(receipt_root(row['calibration'],row['seed']))
    expected={root+'/'+identity+'.samples.json',root+'/'+identity+'.masks.json'}
    fields={'identity':identity,'status':'complete','phase':PHASE,'pruning_ratio':.25,
            'calibration_identity':row['calibration_identity'],
            'calibration_receipt_sha256':row['calibration_receipt_sha256']}
    if any(receipt.get(k)!=v for k,v in fields.items()):raise ValueError('25% completion identity or calibration binding mismatch')
    artifacts=receipt.get('artifacts',[])
    if len(artifacts)!=2 or {a.get('path') for a in artifacts}!=expected:raise ValueError('Unexpected 25% artifact paths')
    for artifact in artifacts:
        if type(artifact.get('bytes')) is not int or not 0<artifact['bytes']<=MAX_ARTIFACT_BYTES:raise ValueError('Invalid artifact byte count')
        if not isinstance(artifact.get('sha256'),str) or len(artifact['sha256'])!=64:raise ValueError('Missing artifact digest')
    verification=receipt.get('calibration_verification_sha256')
    if not isinstance(verification,str) or len(verification)!=64:raise ValueError('Missing calibration verification binding')
    return artifacts


def validate_calibration_verification(raw,row):
    value=json.loads(raw)
    fields={'status':'complete_verified','calibration_identity':row['calibration_identity'],
            'calibration_receipt_sha256':row['calibration_receipt_sha256'],
            'calibration_artifacts_sha256':row['calibration_artifacts_sha256']}
    if any(value.get(k)!=v for k,v in fields.items()):raise ValueError('Calibration verification provenance mismatch')
    ref=calibration_refs()[f"{row['calibration']}_{row['seed']}"]
    states=value.get('file_states',[])
    actual={(r['path'],r['bytes']) for r in states};expected={(r['path'],r['bytes']) for r in ref['artifacts']}
    if len(states)!=len(expected) or actual!=expected:raise ValueError('Calibration verification artifact inventory changed')
    return value


def validate_layers(mask,identity):
    if mask.get('identity')!=identity or mask.get('pruning_ratio')!=.25 or set(mask.get('layers',{}))!={str(i) for i in range(48)}:
        raise ValueError('25% mask identity or layer coverage mismatch')
    for ids in mask['layers'].values():
        if not isinstance(ids,list) or len(ids)!=32 or len(set(ids))!=32 or any(type(x) is not int or not 0<=x<128 for x in ids):
            raise ValueError('25% masks must drop32 unique experts per layer')
    return {str(i):sorted(mask['layers'][str(i)]) for i in range(48)}


def validate_saved(saved,task):
    if normalized(saved['replication_original_configs'][task])!=normalized(TASK_SETTINGS[task]['config']):raise ValueError('Saved task settings changed')
    count=TASK_SETTINGS[task]['count']
    if saved['n-samples'][task]['effective']!=count:raise ValueError('Incomplete benchmark split')
    samples=saved['samples'][task]
    filters={'strict-match','flexible-extract'} if task=='gsm8k' else ({'create_test'} if task=='humaneval' else {'none'})
    if {s['filter'] for s in samples}!=filters:raise ValueError('Saved result filter mismatch')
    for name in filters:
        values=[s for s in samples if s['filter']==name]
        if len(values)!=count or {s['doc_id'] for s in values}!=set(range(count)):raise ValueError('Duplicate or missing benchmark documents')
    return count


def validate_local(row,evidence=EVIDENCE):
    evidence=Path(evidence);identity=row['identity'];folder=evidence/'recovered'/identity
    verified=json.loads((folder/'verified.json').read_bytes())
    if verified['operation']!=row:raise ValueError('Recovered operation differs from frozen25% inventory')
    raw=(folder/'receipt.json').read_bytes()
    if sha(raw)!=verified['receipt_sha256'] or json.loads(raw)!=verified['receipt']:raise ValueError('Receipt changed after recovery')
    artifacts=validate_receipt(verified['receipt'],row);loaded={}
    for a in artifacts:
        data=(folder/Path(a['path']).name).read_bytes()
        if len(data)!=a['bytes'] or sha(data)!=a['sha256']:raise ValueError('Recovered artifact checksum mismatch')
        loaded[Path(a['path']).name]=json.loads(data)
    verification=(evidence/'calibration_verifications'/f"{row['calibration']}_{row['seed']}.json").read_bytes()
    if sha(verification)!=verified['receipt']['calibration_verification_sha256']:raise ValueError('Calibration verification checksum mismatch')
    validate_calibration_verification(verification,row)
    layers=validate_layers(loaded[identity+'.masks.json'],identity)
    saved=loaded[identity+'.samples.json'];validate_saved(saved,row['config']['eval_task'])
    return verified,saved,layers


def recover(volume,evidence=EVIDENCE,selected=None):
    evidence=Path(evidence);rows=inventory();known={r['identity'] for r in rows}
    if selected and set(selected)-known:raise ValueError('Unknown25% recovery identity')
    reader=BoundedReader(volume,evidence);recovered=[]
    for row in rows:
        identity=row['identity']
        if selected and identity not in selected:continue
        folder=evidence/'recovered'/identity
        if (folder/'verified.json').exists():validate_local(row,evidence);continue
        prefix=str(receipt_root(row['calibration'],row['seed'])).removeprefix('/outputs/')+'/'+identity
        try:raw=reader.read(prefix+'.complete.json',MAX_RECEIPT_BYTES)
        except Exception as error:
            if missing_exception(error):continue
            raise
        receipt=json.loads(raw);artifacts=validate_receipt(receipt,row)
        verification_target=evidence/'calibration_verifications'/f"{row['calibration']}_{row['seed']}.json"
        if verification_target.exists():verification=verification_target.read_bytes()
        else:
            remote=str(group_root(row['calibration'],row['seed'])).removeprefix('/outputs/')+'/calibration_verification.json'
            verification=reader.read(remote,MAX_RECEIPT_BYTES)
        if sha(verification)!=receipt['calibration_verification_sha256']:raise ValueError('Remote calibration verification checksum mismatch')
        validate_calibration_verification(verification,row);write_once(verification_target,verification)
        for artifact in artifacts:
            path=folder/Path(artifact['path']).name
            data=path.read_bytes() if path.exists() else reader.read(artifact['path'].removeprefix('/outputs/'),artifact['bytes'])
            if len(data)!=artifact['bytes'] or sha(data)!=artifact['sha256']:raise ValueError('Remote artifact checksum mismatch')
            write_once(path,data)
        write_once(folder/'receipt.json',raw)
        write_once(folder/'verified.json',json_bytes({'operation':row,'receipt':receipt,'receipt_sha256':sha(raw)}))
        validate_local(row,evidence);recovered.append(identity)
    return recovered


def validate_execution(value,key,ledger):
    if (value.get('phase')!=PHASE or value.get('group')!=key
            or value.get('manifest_sha256')!=ledger.get('manifest_sha256')
            or value.get('provider_execution_seconds')!=43200
            or value.get('status') not in ('running','generation_complete','failed')):
        raise ValueError('Worker execution identity or lifetime differs from launch')
    return value


def check(volume,evidence=EVIDENCE):
    import modal
    evidence=Path(evidence);ledger=json.loads((evidence/'launch.json').read_bytes())
    if ledger.get('phase')!=PHASE:raise ValueError('Foreign phase launch ledger')
    reader=BoundedReader(volume,evidence);rows=inventory();workers={}
    for group,attempt in ledger.get('submissions',{}).items():
        calibration,seed=group.rsplit('_',1);seed=int(seed)
        selected=[r for r in rows if r['calibration']==calibration and r['seed']==seed]
        if len(selected)!=15:raise ValueError('Unknown worker group')
        if not attempt.get('call_id'):
            workers[group]={'function_state':'ambiguous_submission','completed_operations':0};continue
        execution=None
        try:
            execution=validate_execution(json.loads(reader.read(PHASE+'/executions/'+group+'.json',MAX_RECEIPT_BYTES)),group,ledger)
        except Exception as error:
            if not missing_exception(error):raise
        done=0;current=None
        for row in selected:
            prefix=str(receipt_root(calibration,seed)).removeprefix('/outputs/')+'/'+row['identity']
            try:status=json.loads(reader.read(prefix+'.status.json',MAX_RECEIPT_BYTES))
            except Exception as error:
                if missing_exception(error):current={'state':'not_yet_visible','identity':row['identity']};break
                raise
            if status.get('identity')!=row['identity'] or status.get('phase')!=PHASE or status.get('status') not in ('loading','failed','complete'):
                raise ValueError('Operation progress identity or phase mismatch')
            if status.get('status')=='complete':validate_receipt(status,row);done+=1;continue
            current={'state':status.get('status'),'identity':row['identity'],'task':row['config']['eval_task'],'method':row['config']['pruning_strategy']};break
        state='active';error=None
        returned=None
        try:returned=modal.FunctionCall.from_id(attempt['call_id']).get(timeout=0)
        except TimeoutError:pass
        except Exception as exc:state='failed';error=repr(exc)
        else:
            validate_execution(returned,group,ledger)
            if returned['status']!='generation_complete':raise ValueError('Function returned without generation completion')
            if execution is None or execution['status']!='generation_complete':raise ValueError('Completed function lacks matching persisted execution receipt')
            state='complete'
        workers[group]={'completed_operations':done,'total_operations':15,'current':current,'execution':execution,'function_state':state,'function_error':error,'call_id':attempt['call_id']}
    report={'phase':PHASE,'checked_at':time.time(),'workers':workers}
    atomic_json(evidence/'latest_progress.json',report);return report


def build_coding_bundle(identity,evidence=EVIDENCE):
    from replication.coding_bundle import build
    evidence=Path(evidence);rows={r['identity']:r for r in inventory()}
    if identity not in rows:raise ValueError('Unknown25% coding identity')
    row=rows[identity];task=row['config']['eval_task']
    if task not in ('humaneval','mbpp'):raise ValueError('Not a coding evaluation')
    _,saved,_=validate_local(row,evidence);folder=evidence/'recovered'/identity
    source=folder/(identity+'.samples.json');bundle=folder/'grading_bundle.json'
    if not bundle.exists():build(source,identity,task,'create_test' if task=='humaneval' else 'none',bundle)
    verify_coding_binding(json.loads(bundle.read_bytes()),saved,identity,task,sha(source.read_bytes()))
    return bundle


def report(evidence=EVIDENCE):
    evidence=Path(evidence);output=[];masks={};coding_count=0
    for row in inventory():
        identity=row['identity'];task=row['config']['eval_task'];folder=evidence/'recovered'/identity
        result={'identity':identity,'calibration':row['calibration'],'seed':row['seed'],'method':row['config']['pruning_strategy'],'task':task,'pruning_ratio':.25,'status':'not_recovered','metrics':None}
        output.append(result)
        if not (folder/'verified.json').exists():continue
        _,saved,layers=validate_local(row,evidence)
        record_configuration_mask(masks,(row['calibration'],row['seed'],row['config']['pruning_strategy']),task,layers)
        result.update(status='grading_pending',questions=TASK_SETTINGS[task]['count'])
        grade=None
        if task in ('humaneval','mbpp'):
            path=evidence/'graders'/(identity+'.results.json')
            if not path.exists():continue
            bundle=build_coding_bundle(identity,evidence);grade=json.loads(path.read_bytes())
            if grade['identity']!=identity or grade['bundle_sha256']!=sha(bundle.read_bytes()):raise ValueError('Foreign coding grade bundle')
            attempt=json.loads((evidence/'graders'/(identity+'.json')).read_bytes())
            from replication.ratio25_launch_grader import CACHE_SHA,validate_phase
            launch=validate_phase(evidence)
            if (attempt.get('phase')!=PHASE or attempt.get('identity')!=identity
                    or attempt.get('status')!='completed' or attempt.get('exit_code')!=0
                    or attempt.get('bundle_sha256')!=grade['bundle_sha256']
                    or attempt.get('cache_sha256')!=CACHE_SHA
                    or attempt.get('grader_source_sha256')!=launch.get('source',{}).get('replication/grade_saved.py')
                    or attempt.get('pushed_commit')!=launch.get('pushed_commit')
                    or attempt.get('reserved_usd')!='0.26' or attempt.get('seconds')!=3600
                    or attempt.get('cpu')!=[1,1] or attempt.get('memory_mib')!=[4096,4096]
                    or attempt.get('automatic_retries')!=0 or not attempt.get('sandbox_id')
                    or any(attempt.get(k) is not False for k in ('network','secrets','volumes','gpu'))):
                raise ValueError('CPU grading provenance or isolation mismatch')
            count=TASK_SETTINGS[task]['count']
            if len(grade['samples'])!=count or {s['doc_id'] for s in grade['samples']}!=set(range(count)):raise ValueError('Grading coverage mismatch')
            result['metrics']=grade['metrics'];coding_count+=1
        else:result['metrics']={k:v for k,v in saved['results'][task].items() if ',' in k and 'stderr' not in k}
        expected={metric for _,name,metric in METRIC_COLUMNS if name==task}
        if set(result['metrics'])!=expected:raise ValueError('Official metric variants changed')
        verify_aggregation(result,saved,grade);result['status']='graded'
    value={'phase':PHASE,'checked_at':time.time(),'expected_evaluations':90,'graded':sum(r['status']=='graded' for r in output),'coding_graded':coding_count,'expected_coding_grades':36,'policy':'Official frozen metrics; missing/pending answers are separate from incorrect answers.','results':output}
    atomic_json(evidence/'score_snapshot.json',value);return value


def finalize(output_dir,evidence=EVIDENCE):
    evidence=Path(evidence).resolve();target=Path(output_dir).resolve()
    if target.exists():raise FileExistsError('Final directory already exists')
    if not target.is_relative_to(evidence):raise ValueError('Final directory must be under new25% evidence')
    snapshot=report(evidence);expected={r['identity'] for r in inventory()}
    if snapshot['graded']!=90 or snapshot['coding_graded']!=36 or {r['identity'] for r in snapshot['results']}!=expected:raise ValueError('Final25% consolidation requires90graded evaluations and36coding grades')
    progress=json.loads((evidence/'latest_progress.json').read_bytes())
    groups={f"{r['calibration']}_{r['seed']}" for r in inventory()}
    if progress.get('phase')!=PHASE or set(progress['workers'])!=groups or any(w['function_state']!='complete' or w['completed_operations']!=15 for w in progress['workers'].values()):raise ValueError('All six GPU workers must be terminal and complete')
    launch=json.loads((evidence/'launch.json').read_bytes())
    for key,worker in progress['workers'].items():
        status=validate_execution(worker['execution'],key,launch)
        if status['status']!='generation_complete':raise ValueError('Worker lacks completed execution evidence')
    table=[];lookup={(r['calibration'],r['seed'],r['method'],r['task']):r for r in snapshot['results']}
    masks={};inputs={}
    for row in inventory():
        identity=row['identity'];folder=evidence/'recovered'/identity
        _,_,layers=validate_local(row,evidence)
        record_configuration_mask(masks,(row['calibration'],row['seed'],row['config']['pruning_strategy']),row['config']['eval_task'],layers)
        for p in folder.glob('*.json'):inputs[str(p.relative_to(evidence))]={'sha256':sha(p.read_bytes()),'bytes':p.stat().st_size}
    if len(masks)!=18 or any(len(v['tasks'])!=5 for v in masks.values()):raise ValueError('Mask coverage is incomplete')
    for calibration,seed,method in masks:
        record={'Calibration':CALIBRATION_LABELS[calibration],'Seed':seed,'Method':METHOD_LABELS[method],'Pruning (%)':25}
        for name,task,metric in METRIC_COLUMNS:record[name]=100*finite_score(lookup[calibration,seed,method,task]['metrics'][metric])
        table.append(record)
    for path in [evidence/'launch.json',evidence/'preflight.json',evidence/'latest_progress.json',*sorted((evidence/'graders').glob('*.json')),*sorted((evidence/'calibration_verifications').glob('*.json'))]:
        inputs[str(path.relative_to(evidence))]={'sha256':sha(path.read_bytes()),'bytes':path.stat().st_size}
    result={'status':'complete_verified','verified_at_utc':datetime.now(timezone.utc).isoformat(),'scope':{'phase':PHASE,'model':MODEL,'model_revision':MODEL_REVISION,'scientific_source_commit':COMMIT,'pruning_ratio':.25,'evaluations':90,'configurations':18,'coding_grades':36,'calibration_reruns':0},'policy':snapshot['policy'],'results':snapshot['results'],'configuration_table_percent':table,'mask_consistency':[{'calibration':k[0],'seed':k[1],'method':k[2],'mask_sha256':digest(v['layers']),'dropped_experts_per_layer':32,'benchmarks':5} for k,v in masks.items()],'input_files':inputs,'limitations':['25% pruning, seeds1005/1006 only. No new baseline or historical answers are added.','Metrics are official frozen variants; no cross-benchmark aggregate winner is inferred.']}
    for name,record in inputs.items():
        raw=(evidence/name).read_bytes()
        if len(raw)!=record['bytes'] or sha(raw)!=record['sha256']:raise ValueError('Input changed during consolidation')
    target.mkdir(parents=False,exist_ok=False);write_once(target/'final_results.json',json_bytes(result))
    with (target/'results.csv').open('x',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    write_once(target/'SHA256SUMS.json',json_bytes({p.name:{'sha256':sha(p.read_bytes()),'bytes':p.stat().st_size} for p in [target/'final_results.json',target/'results.csv']}))
    return {'status':'complete_verified','evaluations':90,'coding_grades':36,'output_dir':str(target)}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');parser.add_argument('--recover',action='store_true');parser.add_argument('--grade',action='store_true');parser.add_argument('--report',action='store_true');parser.add_argument('--finalize',type=Path);args=parser.parse_args()
    if args.check or args.recover:
        import modal
        volume=modal.Volume.from_name(RESULT_VOLUME,create_if_missing=False)
        if args.check:print(json.dumps(check(volume)))
        if args.recover:print(json.dumps({'recovered':recover(volume)}))
    if args.grade:
        from replication.ratio25_launch_grader import collect,submit
        collect()
        for row in inventory():
            if row['config']['eval_task'] in ('humaneval','mbpp') and (EVIDENCE/'recovered'/row['identity']/'verified.json').exists():
                submit(row['identity'])
    if args.report:
        value=report();print(json.dumps({k:v for k,v in value.items() if k!='results'}))
    if args.finalize:print(json.dumps(finalize(args.finalize)))


if __name__=='__main__':main()
