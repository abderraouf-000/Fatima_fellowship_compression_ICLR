"""Rauf-style HFLM/evaluator bridge; caller loads model once, switches masks.

No Modal APIs, credential handling, model downloads, or program execution here.
MC tasks use their upstream prompts and metrics, not the old generated letters.
"""
from pathlib import Path
import json
import subprocess
import time
import os
import hashlib

from src.mixed_domain_pruning.efficient_eval import HARNESS_COMMIT, require_time

TASKS = {'commonsense': 'hellaswag', 'science': 'arc_challenge'}
TASK_FILES = {'commonsense': 'hellaswag/hellaswag.yaml', 'science': 'arc/arc_challenge.yaml'}


def matched_choices(model, tokenizer, *, domain, requests, harness_root, batch_size, prepared_task_index=True):
    """Official evaluator on already verified local rows, no dataset fetching.

    Fresh wrapper/task per shard prevents cross-mask cache reuse. Official local
    document indices are explicitly mapped back to the frozen full-split IDs.
    """
    verify_harness(harness_root)
    from lm_eval import evaluator
    from lm_eval.tasks import TaskManager
    from lm_eval.models.huggingface import HFLM
    from scripts.export_lfm_rauf_inputs import prompt_task
    task,docs=prompt_task(domain,harness_root,[r['example']['raw'] for r in requests])
    for request,doc in zip(requests,docs):
        prompt=task.fewshot_context(doc,0,apply_chat_template=False)
        ids=tokenizer(prompt,add_special_tokens=False)['input_ids']
        if ids!=request['input_ids']: raise ValueError('Upstream prompt changed after export')
    lm=HFLM(pretrained=model,tokenizer=tokenizer,batch_size=batch_size,trust_remote_code=False)
    result=evaluator.simple_evaluate(model=lm,tasks=[task],num_fewshot=0,
        task_manager=TaskManager(include_defaults=not prepared_task_index),
        random_seed=0,numpy_random_seed=1234,torch_random_seed=1234,fewshot_random_seed=1234,
        apply_chat_template=False,confirm_run_unsafe_code=False,bootstrap_iters=0,
        log_samples=True,cache_requests=False)
    samples=result['samples'][TASKS[domain]]
    indexed={s['doc_id']:s for s in samples}
    if len(indexed)!=len(samples) or set(indexed)!=set(range(len(requests))):
        raise ValueError('Official evaluator returned incomplete/duplicate coverage')
    output=[]
    for i,r in enumerate(requests):
        # Upstream uses tuples in arguments/responses; checkpoints are JSON.
        # Canonicalize before returning so immutable-cache equality survives resume.
        sample=json.loads(json.dumps(dict(indexed[i],doc_id=r['dataset_index']),allow_nan=False))
        output.append(dict(harness_sample=sample,stop_reason='scored'))
    return output


def context_limit(config):
    """Read native text configuration, including Gemma's nested text config."""
    text_config = getattr(config, 'text_config', config)
    limit = getattr(text_config, 'max_position_embeddings', None)
    if type(limit) is not int or limit <= 0:
        raise ValueError('Missing verified text context limit')
    return limit


def verify_harness_manifest(root,path,expected_hash):
    from src.mixed_domain_pruning.artifacts import read_checkpoint
    root=Path(root).resolve();manifest,digest=read_checkpoint(path)
    if digest!=expected_hash or manifest.get('commit')!=HARNESS_COMMIT:
        raise ValueError('Unapproved harness manifest')
    files=manifest.get('files',{})
    if 'lm_eval/__init__.py' not in files or 'pyproject.toml' not in files:
        raise ValueError('Incomplete harness manifest')
    for name,sha in files.items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
            raise ValueError('Harness source changed: '+name)
    actual={str(p.relative_to(root)) for p in (root/'lm_eval').rglob('*') if p.suffix in ('.py','.yaml')}
    if not actual<=files.keys():raise ValueError('Unexpected executable/task harness source')

def verify_harness(root):
    root = Path(root).resolve()
    if os.environ.get('LFM_HARNESS_MANIFEST'):
        verify_harness_manifest(root,os.environ['LFM_HARNESS_MANIFEST'],os.environ.get('LFM_HARNESS_MANIFEST_SHA256'))
    else:
        sha = subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
        dirty = subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=root,text=True)
        if sha != HARNESS_COMMIT or dirty:
            raise ValueError('Use the exact clean pinned harness checkout')
    import lm_eval
    if root not in Path(lm_eval.__file__).resolve().parents:
        raise ValueError('Imported harness is not the verified checkout')


def choice_call_options(domain, dataset_revision, indices, cache_path, batch_size=4, harness_root=None):
    if domain not in TASKS or not indices or len(indices)!=len(set(indices)):
        raise ValueError('Only explicit unique MC sample indices allowed')
    if any(type(i) is not int or i < 0 for i in indices):
        raise ValueError('Invalid sample index')
    if len(dataset_revision)!=40 or any(c not in '0123456789abcdef' for c in dataset_revision):
        raise ValueError('Pin dataset revision')
    if type(batch_size) is not int or not 1<=batch_size<=16:
        raise ValueError('Bound batch size; no automatic OOM probing')
    task=TASKS[domain]
    # A dict with only task/name does NOT inherit the registered task at this pin.
    # Explicitly include its official YAML so prompts, splits and metrics survive.
    task_file = Path(harness_root or '.')/'lm_eval/tasks'/TASK_FILES[domain]
    return dict(tasks=[{'include':str(task_file),'task':task,'dataset_kwargs':{'revision':dataset_revision}}],
                samples={task:indices}, limit=None, num_fewshot=None,
                batch_size=batch_size, random_seed=0, numpy_random_seed=1234,
                torch_random_seed=1234, fewshot_random_seed=1234,
                apply_chat_template=False, confirm_run_unsafe_code=False,
                use_cache=str(cache_path), cache_requests=False, log_samples=True,
                bootstrap_iters=0)


def standard_choices(model, tokenizer, *, domain, dataset_revision, indices,
                     store, lease, harness_root, batch_size=4):
    """Call upstream evaluator under caller's model-specific mask context.

    Save raw per-document outputs; combine shard counts, not unweighted means.
    Bootstrap is deferred to the CPU summary, not repeated on every GPU shard.
    """
    require_time(lease, 900)
    verify_harness(harness_root)
    if store.binding['mode']!='likelihood' or store.binding['domain']!=domain:
        raise ValueError('Wrong result namespace')
    from lm_eval.models.huggingface import HFLM
    from lm_eval import evaluator
    # A fresh wrapper prevents in-memory likelihood reuse across changed masks.
    lm=HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size, trust_remote_code=False)
    store.root.mkdir(parents=True, exist_ok=True)
    opts=choice_call_options(domain,dataset_revision,indices,store.root/'likelihood',batch_size,Path(harness_root).resolve())
    return evaluator.simple_evaluate(model=lm,**opts)


class HFGenerationBackend:
    """Preserve existing sampled generation semantics, with fixed RNG per item.

    Caller renders and seals model-specific prompts before this stage. Gemma
    prompts must use its native enable_thinking=False template, not LFM tags.
    """
    def __init__(self, model, tokenizer, generation_config, lease):
        self.model=model;self.tokenizer=tokenizer;self.config=generation_config;self.lease=lease

    def __call__(self, requests):
        if len(requests)!=1:
            raise ValueError('Keep batch-one RNG semantics for existing sampled answers')
        require_time(self.lease,900)
        import torch
        from transformers import StoppingCriteria,StoppingCriteriaList
        from scripts.lfm_protocol_pilot import isolated_generation_defaults
        request=requests[0];ids=request['input_ids']
        if not ids or any(type(t)is not int or t<0 for t in ids):raise ValueError('Invalid prompt tokens')
        if len(ids)+self.config.max_new_tokens>context_limit(self.model.config):
            raise ValueError('No silent context truncation')
        if self.tokenizer.decode(ids,skip_special_tokens=False)!=request['decoded_input']:
            raise ValueError('Changed input tokens')
        torch.manual_seed(request['seed']);torch.cuda.manual_seed_all(request['seed'])
        began=time.monotonic();deadline=self.lease['provider_hard_deadline_epoch']-60
        class Bound(StoppingCriteria):
            stopped_time=False
            def __call__(self,input_ids,scores,**kwargs):
                self.stopped_time=time.monotonic()-began>=900 or time.time()>=deadline
                return self.stopped_time
        bound=Bound()
        inputs=torch.tensor([ids],device=self.model.device)
        with torch.inference_mode(),isolated_generation_defaults(self.model,self.config):
            output=self.model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                generation_config=self.config,stopping_criteria=StoppingCriteriaList([bound]))
        tokens=output[0,len(ids):].tolist()
        eos=self.config.eos_token_id
        eos=eos if isinstance(eos,list) else [eos]
        stop='eos' if tokens and tokens[-1] in eos else ('time' if bound.stopped_time else 'length')
        return [dict(output_ids=tokens,output_tokens=len(tokens),stop_reason=stop,
                     raw_text=self.tokenizer.decode(tokens,skip_special_tokens=False),
                     elapsed_seconds=time.monotonic()-began)]
