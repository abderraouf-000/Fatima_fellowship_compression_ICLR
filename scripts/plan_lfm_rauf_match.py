"""Compact full-study shard plan; inputs stay single-copy and hash-bound."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash

def build(study,workers=7,shard_size=32):
    study=Path(study);protocol,ph=read_checkpoint(study/'protocol.json')
    if not 1<=workers<=7 or shard_size<=0:raise ValueError('Invalid bounds')
    assignments=[[] for _ in range(workers)];loads=[0]*workers;seen=set();shards=[]
    for path in sorted((study/'jobs').glob('*.json')):
        job,_=read_checkpoint(path);source=job['requests_file'];domain=job['binding']['domain']
        payload,digest=read_checkpoint(study/'inputs'/(domain+'.json'))
        if digest!=source['sha256'] or payload['protocol_sha256']!=ph:raise ValueError('Input identity mismatch')
        if job['binding']['protocol_sha256']!=ph:raise ValueError('Job protocol mismatch')
        key=(domain,job['binding']['method'],job['binding']['pruning_fraction'])
        if key in seen:raise ValueError('Duplicate condition')
        seen.add(key)
        for start in range(0,len(payload['requests']),shard_size):
            part=dict(job);part['requests_file']=dict(path='inputs/'+domain+'.json',sha256=digest)
            part['request_slice']=[start,min(start+shard_size,len(payload['requests']))]
            part['shard_id']=canonical_hash(part)
            shards.append(part)
    expected={(d,c['method'],c['pruning_fraction']) for d in protocol['domains'] for c in protocol['conditions']}
    if seen!=expected:raise ValueError('Full domain/condition coverage required')
    for shard in sorted(shards,key=lambda j:(-(j['request_slice'][1]-j['request_slice'][0])*j['estimated_seconds_per_request'],j['shard_id'])):
        owner=min(range(workers),key=lambda i:(loads[i],i));assignments[owner].append(shard)
        loads[owner]+=(shard['request_slice'][1]-shard['request_slice'][0])*shard['estimated_seconds_per_request']
    plan=dict(schema=2,protocol_sha256=ph,assignments=assignments,planned_responses=protocol['planned_answers'],
        paid_launch_authorized=False,automatic_retries=False,scheduling_weights_note='Conservative weights, NOT a runtime prediction')
    save_checkpoint(study/'worker_plan.json',plan)
    return plan

def hydrate(job,input_root):
    if 'requests' in job:return job
    if input_root is None:raise ValueError('Explicit frozen input root required')
    root=Path(input_root).resolve();path=(root/job['requests_file']['path']).resolve()
    if not path.is_relative_to(root):raise ValueError('Input path outside frozen root')
    data,digest=read_checkpoint(path)
    if digest!=job['requests_file']['sha256'] or data['protocol_sha256']!=job['binding']['protocol_sha256']:
        raise ValueError('Changed frozen request file')
    a,b=job['request_slice']
    if not 0<=a<b<=len(data['requests']):raise ValueError('Invalid request slice')
    return dict(job,requests=data['requests'][a:b])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study');a=p.parse_args();plan=build(a.study)
    print({'planned':plan['planned_responses'],'workers':len(plan['assignments']),'paid':False})
