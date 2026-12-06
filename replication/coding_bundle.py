"""Bind saved official samples to one task/filter without executing any program."""
import hashlib,json
from pathlib import Path
from replication.protocol import atomic_json

def build(saved_path,identity,task,filter_name,output):
    source=Path(saved_path);raw=source.read_bytes();result=json.loads(raw)
    if task not in ('humaneval','mbpp'):raise ValueError('Not a coding task')
    samples=[s for s in result['samples'][task] if s['filter']==filter_name]
    if not samples:raise ValueError('No samples for requested filter')
    ids=[s['doc_id'] for s in samples]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate coding samples')
    count=result['n-samples'][task]['effective']
    if len(samples)!=count:raise ValueError('Incomplete task coverage')
    target=Path(output)
    if target.exists():raise FileExistsError(target)
    bundle={'identity':identity,'task':task,'filter':filter_name,'task_config':result['replication_original_configs'][task],
            'source_sha256':hashlib.sha256(raw).hexdigest(),'samples':samples}
    atomic_json(target,bundle)
    return hashlib.sha256(target.read_bytes()).hexdigest()
