"""Deployment definition only. Import/deploy through the reserved launcher, not directly."""
import os
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1]
app=modal.App('qwen-two-seed-50-20261206')
image=modal.Image.from_id('im-kkPBL08aPkFveTcQeaBiHv')
for directory in ('src','replication'):
 for path in sorted((ROOT/directory).rglob('*.py')):
  image=image.add_local_file(str(path),'/experiment/'+str(path.relative_to(ROOT)),copy=False)
cache=modal.Volume.from_name('qwen3-score-hf-cache',create_if_missing=False)
prepared=modal.Volume.from_name('qwen-two-seed-prepared-20261206',create_if_missing=False)
# The creation of the new output volume is deferred to an explicitly reserved launch.
outputs=modal.Volume.from_name('qwen-two-seed-results-20261206',create_if_missing=False)

@app.function(image=image,gpu='A100-80GB',cpu=(4,4),memory=(131072,131072),
 timeout=21600,startup_timeout=600,retries=0,max_containers=6,min_containers=0,
 scaledown_window=2,volumes={'/model-cache':cache,'/prepared':prepared,'/outputs':outputs},
 secrets=[])
def run_group(calibration: str,seed: int,authorization: dict):
 import hashlib,json,subprocess,sys,threading,time
 from pathlib import Path
 if authorization.get('status')!='reserved_before_submit':raise ValueError('Missing reservation')
 if authorization.get('calibration')!=calibration or authorization.get('seed')!=seed:raise ValueError('Reservation identity mismatch')
 if authorization.get('max_seconds')!=21600:raise ValueError('Wrong lifetime reservation')
 if authorization.get('storage_policy')!={'maximum_new_gib':350,'days':31,'egress_allowance_gib':5}:raise ValueError('Missing storage policy')
 if not authorization.get('source'):raise ValueError('Missing runtime source hashes')
 for name,expected in authorization['source'].items():
  if hashlib.sha256((Path('/experiment')/name).read_bytes()).hexdigest()!=expected:
   raise ValueError('Runtime source mismatch: '+name)
 # Provider timeout is the outer lifetime bound; internal deadline leaves a saving margin.
 deadline=time.time()+21500
 env=dict(os.environ,PYTHONPATH='/prepared/antlr411:/prepared/runtime_v2:/experiment',HF_HOME='/prepared/hf',
  HF_DATASETS_CACHE='/prepared/hf/datasets',HF_MODULES_CACHE='/prepared/hf/modules',
  HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_ALLOW_CODE_EVAL='1',
  QWEN_REPLICATION_GPU_WORKER='authorized-cloud-worker',PYTHONDONTWRITEBYTECODE='1')
 # No image builds, installs, model downloads or automatic children on Modal.
 # One local subprocess invokes the upstream experiment, then exits.
 stop=threading.Event()
 def flush():
  while not stop.wait(300):outputs.commit()
 thread=threading.Thread(target=flush,daemon=True);thread.start()
 try:
  script='from replication.supervisor import run_group; run_group('+repr(calibration)+','+repr(seed)+','+repr(deadline)+')'
  subprocess.run(['/.uv/.venv/bin/python','-u','-c',script],cwd='/experiment',env=env,check=True,timeout=21500)
 finally:
  stop.set();outputs.commit()
 return {'calibration':calibration,'seed':seed,'generation':'complete','coding_grading':'pending'}
