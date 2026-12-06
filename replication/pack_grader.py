"""Package only public coding benchmark caches; exclude model weights and calibration."""
import hashlib,json,tarfile
from pathlib import Path
from lm_eval.tasks import TaskManager,get_task_dict
from replication.protocol import atomic_json
root=Path('/prepared');hf=root/'hf';archive=root/'coding_grader_cache.tar.gz'
paths=[]
for folder,names in [('datasets',('openai___openai_humaneval','google-research-datasets___mbpp')),('hub',('datasets--openai--openai_humaneval','datasets--google-research-datasets--mbpp'))]:
 for name in names:
  p=hf/folder/name
  if not p.exists():raise FileNotFoundError(p)
  paths.append(p)
paths.append(hf/'modules')
with tarfile.open(archive,'w:gz') as tar:
 for p in paths:tar.add(p,arcname=str(p.relative_to(root)))
fixtures=[]
for name,task in get_task_dict(['humaneval','mbpp'],task_manager=TaskManager()).items():
 doc=task.eval_docs[0]
 answer=doc['canonical_solution'] if name=='humaneval' else doc['code']
 bundle={'identity':'official_reference_fixture_'+name,'task':name,'task_config':task.dump_config(),'samples':[{'doc_id':0,'doc':doc,'filtered_resps':[[doc['prompt']+answer]] if name=='humaneval' else [answer]}]}
 path=root/(name+'_reference_bundle.json');atomic_json(path,bundle);fixtures.append({'task':name,'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
manifest={'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'bytes':archive.stat().st_size,'fixtures':fixtures}
atomic_json(root/'coding_grader_cache_manifest.json',manifest);print('GRADER_PACKAGE='+json.dumps(manifest),flush=True)
