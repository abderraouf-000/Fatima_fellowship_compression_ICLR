"""Replay official coding metrics on hash-bound saved samples, isolated CPU only."""
import hashlib,json,os,re
from pathlib import Path


def normalized(value):
    text=json.dumps(value,sort_keys=True,default=str)
    return re.sub(r' at 0x[0-9a-fA-F]+>', '>', text)


def grade(bundle_path, expected_sha256):
    if os.environ.get('QWEN_ISOLATED_CPU_GRADER')!='no-network-no-secrets-no-volumes':
        raise RuntimeError('Coding grading requires the isolated CPU launcher')
    raw=Path(bundle_path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:raise ValueError('Bundle checksum mismatch')
    bundle=json.loads(raw)
    from lm_eval.tasks import TaskManager,get_task_dict
    task_name=bundle['task']
    if task_name not in ('humaneval','mbpp'):raise ValueError('Not a coding task')
    tasks=get_task_dict([task_name],task_manager=TaskManager())
    task=tasks[task_name]
    if normalized(task.dump_config())!=normalized(bundle['task_config']):raise ValueError('Task configuration mismatch')
    # Inputs and tests are the original saved task documents, never model-written tests.
    per_sample=[];values={}
    for sample in bundle['samples']:
        original=task.eval_docs[sample['doc_id']]
        if normalized(original)!=normalized(sample['doc']):raise ValueError('Original benchmark document mismatch')
        result=task.process_results(original,sample['filtered_resps'])
        per_sample.append({'doc_id':sample['doc_id'],'metrics':result})
        for metric,value in result.items():values.setdefault(metric,[]).append(value)
    aggregate=task.aggregation()
    return {'identity':bundle['identity'],'bundle_sha256':expected_sha256,'metrics':{key:aggregate[key](value) for key,value in values.items()},'samples':per_sample}

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--bundle',required=True);parser.add_argument('--sha256',required=True)
    args=parser.parse_args();print('QWEN_GRADES_JSON='+json.dumps(grade(args.bundle,args.sha256),default=str))
