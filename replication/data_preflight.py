"""Prepare datasets and resolve official task configuration without loading weights."""
import importlib
import json
import os
from pathlib import Path
import traceback


def main():
    report={'imports':{},'calibration_data':{},'tasks':{},'status':'checking'}
    out=Path('/prepared/preflight.json');out.parent.mkdir(parents=True,exist_ok=True)
    def save():out.write_text(json.dumps(report,indent=2,default=str));print('PREFLIGHT_PROGRESS='+json.dumps(report,default=str),flush=True)
    for module in ('src.RL_experiment_runner','src.adapters.QwenMoEAdapter','src.eval','lm_eval'):
        try:importlib.import_module(module);report['imports'][module]='ok'
        except Exception as error:report['imports'][module]={'error':repr(error),'traceback':traceback.format_exc()}
        save()
    from datasets import load_dataset
    specs=[('codealpaca','sahil2801/CodeAlpaca-20k',None),('tulu_math','allenai/tulu-3-sft-personas-math',None),('alpaca','tatsu-lab/alpaca',None),('gsm8k','openai/gsm8k','main')]
    for key,dataset,config in specs:
        try:
            ds=load_dataset(dataset,*([config] if config else []),split='train')
            report['calibration_data'][key]={'rows':len(ds),'fingerprint':ds._fingerprint,'columns':ds.column_names,'cache_files':ds.cache_files}
        except Exception as error:report['calibration_data'][key]={'error':repr(error)}
        save()
    from lm_eval.tasks import TaskManager,get_task_dict
    manager=TaskManager()
    for name in ('humaneval','mbpp','gsm8k','minerva_math500','mathqa'):
        try:
            tasks=get_task_dict([name],task_manager=manager)
            for key,task in tasks.items():
                if not hasattr(task,'eval_docs'):continue
                report['tasks'][key]={'count':len(task.eval_docs),'config':task.dump_config(),'output_type':task.OUTPUT_TYPE}
        except Exception as error:report['tasks'][name]={'error':repr(error),'traceback':traceback.format_exc()}
        save()
    errors=[v for group in ('imports','calibration_data','tasks') for v in report[group].values() if isinstance(v,dict) and 'error' in v]
    report['status']='passed' if not errors else 'failed';save()
    print('QWEN_DATA_PREFLIGHT_FINAL='+json.dumps(report,default=str),flush=True)
    if errors:raise SystemExit(1)
if __name__=='__main__':main()
