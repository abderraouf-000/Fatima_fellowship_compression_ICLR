"""Read-only cloud checks. Does not install packages, load weights, or run inference."""
import importlib.metadata as md
import json
from pathlib import Path
import sys


def check(cache='/cache'):
    snapshot=Path(cache)/'hub/models--Qwen--Qwen3-30B-A3B/snapshots/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39'
    versions={}
    for name in ('torch','transformers','datasets','lm_eval','accelerate','optuna','matplotlib','seaborn','psutil'):
        try:versions[name]=md.version(name)
        except md.PackageNotFoundError:versions[name]=None
    index=snapshot/'model.safetensors.index.json'
    shards=[]
    if index.is_file():
        for name in sorted(set(json.loads(index.read_text())['weight_map'].values())):
            path=snapshot/name
            shards.append({'name':name,'exists':path.is_file(),'bytes':path.stat().st_size if path.is_file() else None})
    result={'python':sys.version,'versions':versions,'snapshot':str(snapshot),'shards':shards,
            'weights_present':len(shards)==16 and all(s['exists'] and s['bytes']>0 for s in shards),
            'datasets':[p.name for p in (Path(cache)/'datasets').glob('*') if p.is_dir()],
            'weights_loaded':False,'packages_installed':False,'gpu_used':False}
    print('QWEN_PREFLIGHT_JSON='+json.dumps(result),flush=True)
    return result

if __name__=='__main__':check()
