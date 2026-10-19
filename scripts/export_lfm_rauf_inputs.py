"""Export full pinned evaluation rows and upstream prompts; no model weights.

HumanEval task utility is deliberately never imported (it executes code at import).
Official prompt construction uses ConfigurableTask with grading disabled here.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash
from src.mixed_domain_pruning.efficient_eval import identity
from scripts.prepare_lfm_rauf_match import TASK_FILES,task_config

def prompt_task(domain, harness, rows):
    """Actual upstream task prompt machinery over an in-memory pinned dataset."""
    import datasets
    from lm_eval.api.task import ConfigurableTask
    config=task_config(Path(harness)/'lm_eval/tasks'/TASK_FILES[domain])
    # These overrides affect grading only; prompt fields remain official.
    if config['output_type']=='generate_until':
        config.update(metric_list=[{'metric':'acc','aggregation':'mean','higher_is_better':True}],
            process_results=lambda doc,result: {},filter_list=None,unsafe_code=False)
    config.pop('process_docs',None)
    if domain=='math':
        # Static sample literals, not eval/exec or generated programs.
        tree=ast.parse((Path(harness)/'lm_eval/tasks/minerva_math/utils.py').read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='list_fewshot_samples')
        samples=ast.literal_eval(next(n.value for n in fn.body if isinstance(n,ast.Return)))
        config['fewshot_config']['samples']=samples
        config['doc_to_text']=lambda doc: 'Problem:\n'+doc['problem']+'\n\nSolution:'
    elif domain=='commonsense':
        # Official preprocessing imported from its pinned, non-executing utility.
        from lm_eval.tasks.hellaswag.utils import process_docs
        rows=process_docs(datasets.Dataset.from_list(rows)).to_list()
    split=config.get('test_split') or config.get('validation_split')
    if not config.get('num_fewshot'):
        config['training_split']=None
        if split!='validation': config['validation_split']=None
    class LocalTask(ConfigurableTask):
        def download(self,*args,**kwargs):
            self.dataset=datasets.DatasetDict({split:datasets.Dataset.from_list(rows)})
    task=LocalTask(config=config)
    task.set_fewshot_seed(1234)
    return task,rows

def fetch_rows(source):
    from scripts.lfm_domain_data import source as read_source, download, GORILLA
    if source['dataset']!='BFCL_v4_simple_python':
        rows,evidence=read_source(source['dataset'],source['revision'],source['file'])
        if evidence['sha256']!=source['sha256']: raise ValueError('Pinned dataset bytes changed')
        return rows
    base=f'https://raw.githubusercontent.com/ShishirPatil/gorilla/{GORILLA}/berkeley-function-call-leaderboard/bfcl_eval/data/'
    raw=download(base+'BFCL_v4_simple_python.json',32*1024**2)
    gold=download(base+'possible_answer/BFCL_v4_simple_python.json',32*1024**2)
    if hashlib.sha256(raw).hexdigest()!=source['sha256'] or hashlib.sha256(gold).hexdigest()!=source['gold_sha256']:
        raise ValueError('Pinned BFCL bytes changed')
    answers={r['id']:r['ground_truth'] for r in map(json.loads,gold.splitlines())}
    rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
    for row in rows:row['ground_truth']=answers[row['id']]
    return rows

def export(study,harness,tokenizer_path):
    from transformers import AutoTokenizer
    from scripts.lfm_domain_data import format_row
    study=Path(study);protocol,protocol_hash=read_checkpoint(study/'protocol.json')
    reuse,_=read_checkpoint(study/'reuse_inventory.json')
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
    model_config=json.loads((Path(tokenizer_path)/'config.json').read_text())
    manifest={}; jobs=[]
    for domain,spec in protocol['domains'].items():
        path=study/'inputs'/(domain+'.json')
        if path.exists():
            payload,digest=read_checkpoint(path)
            if payload['protocol_sha256']!=protocol_hash: raise ValueError('Export belongs to another protocol')
        else:
            rows=fetch_rows(spec['evaluation_source'])
            if len(rows)!=spec['full_questions']:raise ValueError('Full split count changed')
            task,processed=prompt_task(domain,harness,rows) if domain in TASK_FILES else (None,rows)
            requests=[]
            for i,(row,doc) in enumerate(zip(rows,processed)):
                example=format_row(domain,row,i)
                prompt=task.fewshot_context(doc,spec['num_fewshot'],apply_chat_template=False) if task else example['prompt']
                if not isinstance(prompt,str): raise ValueError('Expected single plain prompt')
                ids=tokenizer(prompt,add_special_tokens=False)['input_ids']
                if spec['generation'] and len(ids)+spec['generation']['max_new_tokens']>model_config['max_position_embeddings']:
                    raise ValueError('Prompt exceeds model context; no truncation allowed')
                requests.append(dict(id=example['id'],dataset_index=i,index=i,seed=1234,
                    input_ids=ids,decoded_input=tokenizer.decode(ids,skip_special_tokens=False),
                    example=example,example_sha256=canonical_hash(example),upstream_doc=doc))
            if len({r['id'] for r in requests})!=len(rows): raise ValueError('Duplicate dataset identity')
            payload=dict(domain=domain,protocol_sha256=protocol_hash,source=spec['evaluation_source'],requests=requests)
            digest=save_checkpoint(path,payload)
        manifest[domain]=dict(path=str(path),sha256=digest,questions=len(payload['requests']))
        masks,_=read_checkpoint(study/'masks'/(domain+'.json'))
        for condition in protocol['conditions']:
            method,ratio=condition['method'],condition['pruning_fraction']
            removed={} if method=='unpruned' else masks['masks'][str(ratio)][method]
            b=identity(model_id=protocol['model_id'],revision=protocol['model_revision'],domain=domain,method=method,
                mask_sha256=canonical_hash(removed),calibration_sha256=reuse[domain]['verified_source_hashes']['statistics'],
                protocol_sha256=protocol_hash,pruning_fraction=ratio)
            jobs.append(dict(binding=b,removed=removed,requests=payload['requests'],family='lfm',
                calibration_model_id=protocol['model_id'],matched_greedy=True,generation=spec['generation'],
                model_config_sha256=canonical_hash(model_config),chat_template_sha256=canonical_hash(tokenizer.chat_template),
                dataset_revision=spec['evaluation_source']['revision'],batch_size=8,
                estimated_seconds_per_request=900 if spec['mode']=='generation' else 10))
    save_checkpoint(study/'input_manifest.json',dict(domains=manifest,protocol_sha256=protocol_hash,
        questions=sum(x['questions'] for x in manifest.values()),planned_answers=protocol['planned_answers']))
    # Store compact per-domain jobs separately: avoid a single 7x repeated full dataset.
    for job in jobs:
        compact={k:v for k,v in job.items() if k!='requests'}
        compact['requests_file']=manifest[job['binding']['domain']]
        save_checkpoint(study/'jobs'/(canonical_hash(job['binding'])+'.json'),compact)
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',required=True);p.add_argument('--harness',required=True);p.add_argument('--tokenizer',required=True)
    a=p.parse_args(); print(json.dumps(export(a.study,a.harness,a.tokenizer),indent=2))
