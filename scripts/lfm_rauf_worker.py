"""One approved Function worker using ONLY preexisting, hash-verified model files.

This module has no Modal app, decorator, image builder or dispatch entrypoint.
"""
import hashlib
from pathlib import Path
from src.mixed_domain_pruning.calibration import canonical_hash
from src.mixed_domain_pruning.efficient_eval import require_time

def verify_model_files(directory,manifest,revision):
    root=Path(directory).resolve()
    if manifest.get('revision')!=revision or not manifest.get('files'):
        raise ValueError('Pinned model-file manifest required')
    names=set(manifest['files'])
    if not {'config.json','tokenizer.json','tokenizer_config.json'}<=names or not any(n.endswith('.safetensors') for n in names):
        raise ValueError('Incomplete local pretrained model manifest')
    relevant={'.safetensors','.json','.jinja','.model','.txt'}
    actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.suffix in relevant}
    if not actual<=names or any(root.rglob('*.bin')):raise ValueError('Unlisted model/config/tokenizer file or pickle weights')
    for name,expected in manifest['files'].items():
        path=root/name
        if Path(name).is_absolute() or '..' in Path(name).parts or not path.is_file():raise ValueError('Invalid local model path')
        digest=hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda:handle.read(8*1024**2),b''):digest.update(chunk)
        if digest.hexdigest()!=expected:raise ValueError('Local model file changed: '+name)

def worker(plan,worker_index,input_root,result_root,model_root,model_manifest,lease,harness_root,commit):
    """Provider must enforce approved Function specification around this call."""
    require_time(lease,900)
    if lease.get('plan_sha256')!=canonical_hash(plan):raise PermissionError('Wrong plan approval')
    if lease.get('model_manifest_sha256')!=canonical_hash(model_manifest):raise PermissionError('Unapproved weights')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('No pretrained local CPU fallback')
    jobs=plan['assignments'][worker_index]
    revisions={j['binding']['revision'] for j in jobs}
    if len(revisions)!=1:raise ValueError('One pinned model per resident worker')
    revision=next(iter(revisions))
    verify_model_files(model_root,model_manifest,revision)
    require_time(lease,900)
    from transformers import AutoTokenizer,AutoModelForCausalLM
    tokenizer=AutoTokenizer.from_pretrained(model_root,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(model_root,local_files_only=True,trust_remote_code=False,
        dtype=torch.bfloat16,device_map='cuda:0',low_cpu_mem_usage=True).eval()
    # Identity is assigned only after whole-file verification, never from a name alone.
    model.config._commit_hash=revision
    from scripts.efficient_harness import execute_loaded
    return execute_loaded(model,tokenizer,'lfm',plan,worker_index,result_root,lease,
        harness_root=harness_root,input_root=input_root,commit=commit)
