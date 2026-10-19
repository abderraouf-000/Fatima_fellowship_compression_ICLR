"""One timing-only worker. No deployment, calibration or generated-code execution."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash

def expected_timing_variant(binding,run_variant):
    if run_variant not in ('standard','prepared_task_index','optimized_resume'):
        raise ValueError('Unknown timing variant')
    if binding['mode']=='likelihood':
        return 'standard' if run_variant=='standard' else 'prepared_task_index'
    return None if run_variant=='prepared_task_index' else 'standard'

def require_complete_timing_block(results):
    if len(results)!=8 or any(r.get('stop_reason')=='budget_deadline' for r in results):
        raise TimeoutError('Timing budget ended; raw partials saved, incomplete block excluded')

def selected_jobs(study):
    study=Path(study);selection,_=read_checkpoint(study/'timing_requests.json')
    specs={x['domain']:x for x in selection['requests']}
    domains=['commonsense','science','math','entity_extraction','tool_calling','coding','instruction_following']
    conditions=[('unpruned',0),('replaceability',.5),('reap',.5),('least_frequency',.5),
                ('replaceability',.25),('reap',.25),('least_frequency',.25)]
    jobs={}
    for path in (study/'jobs').glob('*.json'):
        j,_=read_checkpoint(path);b=j['binding'];jobs[b['domain'],b['method'],b['pruning_fraction']]=j
    result=[]
    inputs={d:read_checkpoint(study/'inputs'/(d+'.json')) for d in domains}
    for method,ratio in conditions:
        for domain in domains:
            job=jobs[domain,method,ratio];data,digest=inputs[domain]
            if digest!=specs[domain]['input_sha256'] or digest!=job['requests_file']['sha256']:
                raise ValueError('Frozen timing input changed')
            requests=[data['requests'][i] for i in specs[domain]['dataset_indices']]
            if len(requests)!=8 or len({r['id'] for r in requests})!=8:raise ValueError('Expected eight distinct frozen prompts')
            result.append(dict(job=job,requests=requests))
    return result

def run():
    import importlib.metadata as md
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from huggingface_hub import snapshot_download,HfApi
    from scripts.efficient_harness_backend import verify_harness,matched_choices
    from scripts.lfm_greedy_backend import GreedyBatchBackend
    from src.mixed_domain_pruning.efficient_eval import condition_context,require_time
    from scripts.lfm_bounded_canary import VolumeV2Committer
    volume=VolumeV2Committer('/results',verified_version=int(os.environ['TIMING_VOLUME_VERSION']))
    out=Path('/results');study=Path('/study');began=time.time()
    deadline=float(os.environ['TIMING_DEADLINE'])
    lease=dict(approved=True,reservation_recorded=True,provider_hard_deadline_epoch=deadline)
    def save(name,payload):
        save_checkpoint(out/(name+'.json'),payload);volume.commit();print(name,flush=True)
    source,_=read_checkpoint('/study/source.json')
    for name,expected in source['files'].items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('Uploaded runtime source mismatch: '+name)
    verify_harness('/harness')
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    save('started',dict(epoch=began,deadline=deadline,device=torch.cuda.get_device_name(),
        packages={n:md.version(n) for n in ('torch','transformers','datasets','pyarrow','accelerate')},
        source=source,runtime_source_verified=True))
    jobs=selected_jobs(study);binding=jobs[0]['job']['binding']
    variant=os.environ.get('LFM_TIMING_VARIANT','standard')
    if variant not in ('standard','prepared_task_index','optimized_resume'):raise ValueError('Unknown timing variant')
    if variant=='optimized_resume':
        jobs.sort(key=lambda item: item['job']['binding']['mode']!='likelihood')
    finished,digest=read_checkpoint(study/'completed_timing_bindings.json')
    if digest!=os.environ['TIMING_COMPLETED_SHA256']:raise ValueError('Changed resume manifest')
    skipped=set(finished['completed'])
    if not skipped<={canonical_hash(x['job']['binding']) for x in jobs}:raise ValueError('Unknown resume identity')
    repo,revision=binding['model_id'],binding['revision']
    require_time(lease,1200 if variant=='standard' else 300)
    info=HfApi(token=False).model_info(repo,revision=revision,files_metadata=True)
    if info.sha!=revision:raise ValueError('Model revision mismatch')
    root=Path(snapshot_download(repo,revision=revision,token=False,cache_dir='/tmp/timing-hf',
        allow_patterns=['*.json','*.jinja','*.safetensors','*.model'],max_workers=4))
    hashes={}
    for f in info.siblings:
        p=root/f.rfilename
        if not p.is_file():continue
        digest=hashlib.sha256()
        with p.open('rb') as handle:
            for chunk in iter(lambda:handle.read(8*1024**2),b''):digest.update(chunk)
        hashes[f.rfilename]=digest.hexdigest()
        if f.lfs and digest.hexdigest()!=f.lfs.sha256:raise ValueError('Downloaded LFS hash mismatch')
    if not any(x.endswith('.safetensors') for x in hashes):raise ValueError('Missing weights')
    save('model_files',dict(revision=revision,files=hashes,download_verify_seconds=time.time()-began))
    tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    load_start=time.time()
    model=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,trust_remote_code=False,
        dtype=torch.bfloat16,device_map='cuda:0',low_cpu_mem_usage=True).eval()
    torch.cuda.synchronize()
    save('loaded',dict(load_seconds=time.time()-load_start,allocated_bytes=torch.cuda.memory_allocated(),
        elapsed_since_start=time.time()-began))
    # No network datasets, inference services or executable generated outputs.
    os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_DATASETS_OFFLINE']='1'
    completed=[]
    for item in jobs:
        j=item['job'];b=j['binding'];requests=sorted(item['requests'],key=lambda r:(-len(r['input_ids']),r['id']))
        job_variant=expected_timing_variant(b,variant)
        if job_variant is None:continue
        if canonical_hash(b) in skipped:continue
        if canonical_hash(json.loads((root/'config.json').read_text()))!=j['model_config_sha256']:
            raise ValueError('Model config changed')
        if canonical_hash(tokenizer.chat_template)!=j['chat_template_sha256']:raise ValueError('Tokenizer changed')
        pair={}
        for batch in (8,1):
            # MC likelihood has no autoregressive 900-second answer to reserve.
            # Provider lifetime still bounds the entire process in either mode.
            require_time(lease,30)
            key=canonical_hash(dict(binding=b,batch=batch,requests=requests))
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
            results=[]
            with condition_context(model,j):
                def persist(r,result):
                    path=out/(key+'_'+canonical_hash(r)+'.json')
                    if not path.exists():save_checkpoint(path,dict(binding=b,batch_size=batch,request=r,result=result));volume.commit()
                if b['mode']=='generation':
                    backend=GreedyBatchBackend(model,tokenizer,j['generation'],lease,on_result=persist,allow_budget_tail=True)
                    for offset in range(0,8,batch):results.extend(backend(requests[offset:offset+batch]))
                else:
                    results=matched_choices(model,tokenizer,domain=b['domain'],requests=requests,harness_root='/harness',batch_size=batch,
                        prepared_task_index=job_variant=='prepared_task_index')
                    for r,result in zip(requests,results):persist(r,result)
                require_complete_timing_block(results)
                require_time(lease,0)
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            record=dict(binding=b,timing_variant=job_variant,batch_size=batch,request_ids=[r['id'] for r in requests],
                wall_seconds=elapsed,peak_bytes=torch.cuda.max_memory_allocated(),results=results,
                includes_checkpoint_and_wrapper_overhead=True)
            save(key,record);pair[batch]=record;completed.append(key)
        if b['mode']=='generation':
            parity=[a['raw_output_ids']==c['raw_output_ids'] for a,c in zip(pair[1]['results'],pair[8]['results'])]
        else:
            parity=[a['harness_sample']['resps']==c['harness_sample']['resps'] for a,c in zip(pair[1]['results'],pair[8]['results'])]
        save('pair_'+canonical_hash(b),dict(binding=b,timing_variant=job_variant,speedup=pair[1]['wall_seconds']/pair[8]['wall_seconds'],
            exact_parity=parity,batch1_seconds=pair[1]['wall_seconds'],batch8_seconds=pair[8]['wall_seconds'],
            note='Likelihood exact float equality is diagnostic, not tolerance-based correctness'))
    save('complete',dict(completed=completed,elapsed=time.time()-began))

if __name__=='__main__':
    try:run()
    except BaseException as error:
        try:
            from scripts.lfm_bounded_canary import VolumeV2Committer
            save_checkpoint('/results/failure.json',dict(error=repr(error),epoch=time.time()))
            VolumeV2Committer('/results',verified_version=int(os.environ['TIMING_VOLUME_VERSION'])).commit()
        finally:raise
