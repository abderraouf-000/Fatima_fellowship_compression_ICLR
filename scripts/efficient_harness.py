"""Offline plan/merge/quote CLI. Worker API accepts already-loaded models.

No provider creation, model downloads, generated-code execution or auto retries.
Usage: python scripts/efficient_harness.py --help
"""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.mixed_domain_pruning.artifacts import read_checkpoint, save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash
from src.mixed_domain_pruning.efficient_eval import pruning_context
from src.mixed_domain_pruning.efficient_workflow import seal_plan, merge, reserve_quote, run_worker, likelihood_grades


def execute_loaded(model, tokenizer, family, plan, worker, root, lease, *, harness_root, commit=lambda: None, input_root=None):
    """Run one preassigned worker inside an approved provider-bounded resource.

    The caller must verify local model file hashes and hard provider limits.
    This API cannot provision anything. Approved leases bind the exact plan.
    """
    from transformers import GenerationConfig
    from scripts.lfm_protocol_pilot import fresh_generation_config
    from scripts.efficient_harness_backend import HFGenerationBackend, standard_choices, TASKS
    if model.training: raise ValueError('Use eval model')
    jobs = plan['assignments'][worker]
    for job in jobs:
        b = job['binding']
        if getattr(model.config, '_commit_hash', None) != b['revision']:
            raise ValueError('Loaded model revision mismatch')
        if job['family'] != family: raise ValueError('Loaded model family mismatch')
        if job.get('matched_greedy'):
            import torch
            # Export binds original config bytes semantically. HF adds default
            # fields on load, so compare normalized architecture separately.
            cfg_path=Path(model.config._name_or_path)/'config.json'
            if not cfg_path.is_file():raise ValueError('Matched worker requires preexisting local model files')
            source_config=json.loads(cfg_path.read_text())
            if canonical_hash(source_config)!=job['model_config_sha256']:raise ValueError('Model config source changed')
            expected=model.config.__class__.from_dict(source_config).to_dict()
            actual=model.config.to_dict()
            for key in ('_name_or_path','_commit_hash','transformers_version','dtype','torch_dtype'):
                expected.pop(key,None);actual.pop(key,None)
            if expected!=actual or next(model.parameters()).dtype!=torch.bfloat16:
                raise ValueError('Matched architecture/BF16 mismatch')
        elif job['model_config_sha256'] != canonical_hash(model.config.to_dict()):
            raise ValueError('Loaded model architecture/config mismatch')
        if job['chat_template_sha256'] != canonical_hash(tokenizer.chat_template):
            raise ValueError('Changed tokenizer template')
    def mask_factory(job):
        return pruning_context(model, family, job['removed'],
            calibration_model_id=job['calibration_model_id'], model_id=job['binding']['model_id'])
    def backend_factory(job, store):
        if job['binding']['mode'] == 'generation':
            if job.get('matched_greedy'):
                from scripts.lfm_greedy_backend import GreedyBatchBackend
                return GreedyBatchBackend(model,tokenizer,job['generation'],lease,on_result=store.put)
            config = fresh_generation_config(model.generation_config, GenerationConfig)
            for name, value in job['generation'].items(): setattr(config, name, value)
            return HFGenerationBackend(model, tokenizer, config, lease)
        def choices(requests):
            if job.get('matched_greedy'):
                from scripts.efficient_harness_backend import matched_choices
                return matched_choices(model,tokenizer,domain=job['binding']['domain'],requests=requests,
                    harness_root=harness_root,batch_size=job.get('batch_size',8))
            result = standard_choices(model, tokenizer, domain=job['binding']['domain'],
                dataset_revision=job['dataset_revision'], indices=[r['dataset_index'] for r in requests],
                store=store, lease=lease, harness_root=harness_root, batch_size=job.get('batch_size',4))
            samples = result['samples'][TASKS[job['binding']['domain']]]
            by_id = {}
            for sample in samples:
                if sample['doc_id'] in by_id: raise ValueError('Multiple filters require explicit handling')
                by_id[sample['doc_id']] = sample
            if set(by_id) != {r['dataset_index'] for r in requests}: raise ValueError('Harness coverage mismatch')
            return [dict(harness_sample=json.loads(json.dumps(by_id[r['dataset_index']],allow_nan=False)), stop_reason='scored') for r in requests]
        return choices
    return run_worker(plan, worker, root, lease, backend_factory, mask_factory, commit, input_root=input_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('plan'); p.add_argument('jobs'); p.add_argument('output'); p.add_argument('--workers',type=int,default=7)
    p.add_argument('--shard-size',type=int,default=16)
    p = sub.add_parser('merge'); p.add_argument('plan'); p.add_argument('answers'); p.add_argument('output'); p.add_argument('--grades')
    p.add_argument('--input-root')
    p = sub.add_parser('likelihood-grades'); p.add_argument('plan'); p.add_argument('answers'); p.add_argument('output')
    p.add_argument('--input-root')
    p.add_argument('--metric',choices=['acc','acc_norm'],default='acc_norm')
    p = sub.add_parser('quote'); p.add_argument('--worker-hours',type=float,nargs='+',required=True)
    p.add_argument('--hourly-rate',type=float,required=True); p.add_argument('--ancillary-cap',type=float,required=True)
    args = parser.parse_args()
    if args.command == 'plan':
        result = seal_plan(read_checkpoint(args.jobs)[0]['jobs'], args.workers, args.shard_size)
        save_checkpoint(args.output, result)
        print(json.dumps({k:v for k,v in result.items() if k!='assignments'},indent=2))
    elif args.command == 'merge':
        grades = read_checkpoint(args.grades)[0]['grades'] if args.grades else []
        result = merge(read_checkpoint(args.plan)[0], args.answers, grades,input_root=args.input_root)
        save_checkpoint(args.output,result); print(json.dumps(result,indent=2))
    elif args.command == 'likelihood-grades':
        grades=likelihood_grades(read_checkpoint(args.plan)[0],args.answers,args.metric,input_root=args.input_root)
        save_checkpoint(args.output,{'grades':grades});print(json.dumps({'graded':len(grades),'metric':args.metric}))
    else:
        print(json.dumps(reserve_quote([h*3600 for h in args.worker_hours],args.hourly_rate,args.ancillary_cap),indent=2))


if __name__ == '__main__': main()
