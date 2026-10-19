"""Offline reference/protocol/mask preparation. Never creates provider resources.

Inputs: original verified 7-domain artifacts, Rauf result files, clean harness.
Outputs: NEW immutable checkpoints; existing study files are read-only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.mixed_domain_pruning.artifacts import read_checkpoint, save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash
from src.mixed_domain_pruning.efficient_eval import HARNESS_COMMIT, MODES

TASK_FILES={'math':'minerva_math/minerva_math500.yaml','coding':'humaneval/humaneval.yaml',
    'instruction_following':'ifeval/ifeval.yaml','commonsense':'hellaswag/hellaswag.yaml',
    'science':'arc/arc_challenge.yaml'}
COUNTS=dict(math=500,coding=164,commonsense=10042,science=1172,
    instruction_following=541,entity_extraction=3453,tool_calling=400)

class SafeTaskLoader(yaml.SafeLoader): pass
SafeTaskLoader.add_constructor('!function', lambda loader,node: {'upstream_function':loader.construct_scalar(node)})

def task_config(path):
    """Read official settings WITHOUT importing task code (HumanEval is unsafe)."""
    path=Path(path)
    config=yaml.load(path.read_text(), Loader=SafeTaskLoader)
    includes=config.pop('include',[])
    if isinstance(includes,str): includes=[includes]
    result={}
    for name in includes: result.update(task_config(path.parent/name))
    result.update(config)
    return result

def derive_masks(statistics, ratio):
    if ratio not in (.25,.5): raise ValueError('Frozen ratios are 25% and 50%')
    result={method:{} for method in ('replaceability','reap','least_frequency')}
    for layer,values in statistics['layers'].items():
        counts=values['counts']
        if len(counts)!=64 or any(n<0 for n in counts): raise ValueError('Invalid expert counts')
        for method,signal in [('replaceability','replaceability_only'),('reap','reap'),('least_frequency',None)]:
            scores=counts if signal is None else [s/n if n else 0.0 for s,n in zip(values['sums'][signal],counts)]
            result[method][layer]=sorted(range(64),key=lambda i:(scores[i],i))[:int(64*ratio)]
    return result

def reference(harness, downloads):
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=harness,text=True).strip()
    if sha!=HARNESS_COMMIT: raise ValueError('Wrong harness revision')
    observed=[]
    for method in ('replaceability_unnormalized','least_frequency','replaceability_score','reap_score'):
        file=Path(downloads)/f'gsm8k_results_pruned_layer_all_ratio0.25_{method}_calibration1256__Hitterspruned_not_normalized_subspace_explainability_Non-Iterative_1.json'
        raw=file.read_bytes(); obj=json.loads(raw)
        observed.append(dict(file=str(file),file_sha256=hashlib.sha256(raw).hexdigest(),method=method,
            config=obj['config'],task=obj['configs']['gsm8k'],counts=obj['n-samples'],results=obj['results'],
            context_max_length=obj['max_length'],lm_eval_version=obj['lm_eval_version'],
            transformers_version=obj['transformers_version'],git_hash=obj['git_hash']))
    resolved={d:task_config(Path(harness)/'lm_eval/tasks'/f) for d,f in TASK_FILES.items()}
    backend=(Path(harness)/'lm_eval/models/huggingface.py').read_text()
    if 'def max_gen_toks(self) -> int:\n        return 256' not in backend:
        raise ValueError('Review changed HFLM output default')
    return dict(observed=observed,official_task_configs=resolved,harness_commit=sha,
        harness_version='0.4.14.dev0',hflm_default_max_new_tokens=256,
        harness_source_files={str(p.relative_to(harness)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(harness)/'lm_eval').rglob('*') if p.is_file() and p.suffix in ('.py','.yaml')},
        unknowns=['Historical Qwen result/runtime/bill','Historical exact harness commit/output default'],
        checked_in_qwen=dict(commit='35e44a83d5b957fa7a3be79b8d3be98831d1c485',batch_size=8,
            dtype='float16',task='minerva_math500',methods=['hope_score_add','reap_score'],ratio=.25,
            calibration='saved CodeAlpaca 512',provider='Modal Function'))

def prepare(base, harness, downloads, output):
    from scripts.lfm_domain_bundle import verify_scoring
    base,output=Path(base),Path(output)
    if output.exists(): raise ValueError('Use a new output folder; never overwrite')
    ref=reference(harness,downloads)
    save_checkpoint(output/'reference.json',ref)
    snapshot=base/'recovered/1792266625930219000'
    domains={}; inventories={}
    conditions=[dict(method='unpruned',pruning_fraction=0)] + [dict(method=m,pruning_fraction=r)
        for r in (.25,.5) for m in ('replaceability','reap','least_frequency')]
    for domain in MODES:
        directory=snapshot/domain
        records={}; hashes={}
        for name in ('model','protocol','statistics','masks'):
            records[name],hashes[name]=read_checkpoint(directory/(name+'.json'))
        prepared,ph=read_checkpoint(base/'prepared'/(domain+'.json'))
        verify_scoring(records['model']['config'],records['statistics'],records['masks'],prepared,records['protocol'])
        masks={str(r):derive_masks(records['statistics'],r) for r in (.25,.5)}
        if masks['0.5']!=records['masks']['masks']: raise ValueError('Old 50% masks differ')
        mask_digest=save_checkpoint(output/'masks'/(domain+'.json'),dict(masks=masks,
            statistics_sha256=hashes['statistics'],prepared_sha256=ph,model_sha256=hashes['model']))
        official=ref['official_task_configs'].get(domain)
        generation=None
        if MODES[domain]=='generation':
            g=official.get('generation_kwargs',{}) if official else {}
            generation=dict(do_sample=False,max_new_tokens=g.get('max_gen_toks',256),
                until=g.get('until',[]),per_answer_seconds=900,repetition_penalty=1.0)
        domains[domain]=dict(mode=MODES[domain],full_questions=COUNTS[domain],
            evaluation_source=prepared['evaluation_source'],official_task=official,
            generation=generation,prompt_policy='official plain completion; no chat template' if official else 'existing domain prompt; plain completion; no chat template',
            num_fewshot=(official.get('num_fewshot') or 0) if official else 0,
            custom_adapter=not bool(official),masks_sha256=mask_digest,
            condition_masks=[dict(**c,mask_sha256=canonical_hash({} if c['method']=='unpruned'
                else masks[str(c['pruning_fraction'])][c['method']])) for c in conditions])
        inventories[domain]=dict(source_directory=str(directory),verified_source_hashes=hashes,
            prepared_sha256=ph,calibration_reused=True,calibration_tokens=526336,
            old_50_percent_masks_exact=True,new_25_percent_masks_from_saved_statistics=True,
            unobserved_experts_by_layer={k:[i for i,n in enumerate(v['counts']) if n==0] for k,v in records['statistics']['layers'].items() if 0 in v['counts']},
            unobserved_policy='Zero conditional mean, matching saved ranking and Rauf zero-initialized means; report as calibration coverage limitation',
            old_answers_reusable=False,old_grades_reusable=False,
            reason='New greedy/plain-prompt/task-limit or likelihood protocol; no silent score merge')
    protocol=dict(study='lfm_rauf_matched_v1',paid_launch_authorized=False,
        model_id=prepared['model_id'],model_revision=prepared['model_revision'],dtype='bfloat16',
        harness_commit=HARNESS_COMMIT,conditions=conditions,domains=domains,
        planned_answers=sum(COUNTS.values())*7,calibration_reused_tokens=526336*7,
        generation_batch_size=8,likelihood_batch_size=8,
        grading='official metrics; coding isolated CPU only; completed correct final passes; cutoffs fail; missing separate',
        custom_generation_limit_note='256 is explicit new custom-adapter policy using HFLM default, not a historical Rauf claim',
        formula=dict(reap='selected-token mean of norm(c)',replaceability='selected-token mean of norm(c)^2*(1-cos(c,y-c)^2)',frequency='selected-token count',tie_break='ascending expert index'),
        historical_differences=['BF16 not FP16','512 calibration blocks not 1256','LFM native routing not OLMoE/Qwen','New pinned harness','Seven domains, both ratios, baseline included'])
    save_checkpoint(output/'protocol.json',protocol)
    save_checkpoint(output/'reuse_inventory.json',inventories)
    return protocol

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--harness',required=True)
    p.add_argument('--downloads',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    result=prepare(a.base,a.harness,a.downloads,a.output)
    print(json.dumps({'domains':len(result['domains']),'conditions':len(result['conditions']),
        'planned_answers':result['planned_answers'],'paid_launch_authorized':False}))
