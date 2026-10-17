"""Strict small diagnostic admission plus one separately reserved isolated CPU job."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import launch_lfm_domains as base
from scripts.lfm_skip_matched import skip_prompt,parse_skipped
from scripts.lfm_skip_grade import validate
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash,token_hash

KEY='skip_grade:coding_tool_v1'

def prepare():
    from transformers import AutoTokenizer
    recovery=read_checkpoint(base.PREP/'skip_latest_recovery.json')[0]
    if recovery['exit_code']!=0:raise ValueError('Generation not successfully terminated')
    directory=Path(recovery['directory'])
    manifest=read_checkpoint(base.PREP/'skip_matched_manifest.json')[0]
    if read_checkpoint(directory/'manifest.json')[0]!=manifest:raise ValueError('Manifest mismatch')
    state=read_checkpoint(directory/'status.json')[0]
    if state['phase']!='generation_complete' or state['completed_responses']!=8:raise ValueError('Incomplete diagnostic')
    config=json.loads((ROOT/'configs/lfm_seven_domains_screen.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained(config['model_id'],revision=config['model_revision'],local_files_only=True,trust_remote_code=False)
    generation=read_checkpoint(directory/'generation.json')[0]
    for k in ('max_new_tokens','do_sample','temperature','top_k','top_p','repetition_penalty'):
        if generation[k]!=config['generation'][k]:raise ValueError('Changed decoding setting')
    eos=generation['eos_token_id'];eos=eos if isinstance(eos,list) else [eos]
    cases=[]
    for domain,frozen in manifest['domains'].items():
        prepared=read_checkpoint(base.PREP/'prepared'/f'{domain}.json')[0]
        if canonical_hash(prepared)!=frozen['prepared_sha256']:raise ValueError('Changed source data')
        example=prepared['evaluation'][0]['example']
        native,rendered=skip_prompt(tokenizer,example)
        ids=tokenizer(rendered,add_special_tokens=False)['input_ids']
        prompt=read_checkpoint(directory/f'prompt_{domain}.json')[0]
        if prompt!={'example':example,'native':native,'rendered':rendered,'input_ids':ids,'reasoning_end_prefilled':True}:raise ValueError('Input prompt mismatch')
        for condition in manifest['conditions']:
            r,digest=read_checkpoint(directory/f'response_{domain}_{condition}.json')
            expected={'domain':domain,'condition':condition,'item_id':example['id'],'seed':1234,
                'prepared_sha256':frozen['prepared_sha256'],'masks_sha256':frozen['masks_sha256'],
                'example_sha256':frozen['example_sha256'],'input_token_sha256':token_hash(ids),
                'reasoning_end_prefilled':True,'extraction_boundary_source':'input_prefill'}
            if any(r[k]!=v for k,v in expected.items()):raise ValueError('Response provenance mismatch')
            tokens=r['output_ids'];stop=r['stop_reason']
            if not tokens or len(tokens)!=r['output_tokens'] or len(tokens)>8192 or stop not in ('eos','length','time'):raise ValueError('Invalid generation length/stop')
            if (tokens[-1] in eos)!=(stop=='eos') or (stop=='length' and len(tokens)!=8192):raise ValueError('Stop reason mismatch')
            if tokenizer.decode(tokens,skip_special_tokens=False)!=r['raw_text'] or parse_skipped(r['raw_text'],stop)!=r['parsed']:raise ValueError('Raw/parsed text differs from tokens')
            cases.append({'example':example,'response':r,'response_sha256':digest})
    job={'kind':'skip_matched_correctness_v1','manifest_sha256':canonical_hash(manifest),'cases':cases,'recovery':recovery}
    job['job_sha256']=canonical_hash(job);validate(job)
    path=base.PREP/'skip_grading_job.json'
    if path.exists():
        if read_checkpoint(path)[0]!=job:raise ValueError('Existing grading job differs')
    else:save_checkpoint(path,job)
    print(json.dumps({'ready':True,'cases':len(cases),'job_sha256':job['job_sha256']}))


def launch(extract_wrappers=False):
    import modal
    source=base.verify_source()
    job=read_checkpoint(base.PREP/'skip_grading_job.json')[0];validate(job)
    ledger=read_checkpoint(base.PREP/'new_study_ledger.json')[0]
    if modal.Sandbox.from_id(ledger['reservations']['skip_matched:coding_tool_v1']['sandbox_id']).poll()!=0:raise ValueError('Generation still active/failed')
    rates=json.loads(subprocess.check_output([base.MODAL,'billing','rates','--json'],text=True))
    live=json.loads(subprocess.check_output([base.MODAL,'container','list','--json'],text=True))
    save_checkpoint(base.PREP/f'skip_grade_live_{int(time.time())}.json',{'rates':rates,'containers':live})
    quote=replace(base.quote(rates,False),cpu_cores=1,memory_gib=4,max_runtime_seconds=600,storage_gib=0)
    key=KEY if not extract_wrappers else 'skip_grade:wrapper_extraction_v1'
    config={'stage':'skip_correctness','extract_wrappers':extract_wrappers,'job_sha256':job['job_sha256'],**source,'lifetime_seconds':600,'cpu':[1,1],'memory_mib':[4096,4096],'no_network':True,'no_secrets':True,'no_volumes':True,'no_gpu':True,'no_retries':True}
    base.reserve(key,config,quote.worst_case_usd())
    image=modal.Image.from_id(base.IMAGE)
    for name in base.files():image=image.add_local_file(str(ROOT/name),f'/experiment/{name}',copy=False)
    # Worker consumes the envelope payload via a fixed trusted entrypoint.
    image=image.add_local_file(str(base.PREP/'skip_grading_job.json'),'/inputs/job-envelope.json',copy=False)
    deadline=time.time()+570
    entry='set -eu\nif [ -x /.uv/.venv/bin/python ]; then P=/.uv/.venv/bin/python; else P=$(command -v python); fi\n'
    entry+='"$P" -c '+"'import json; from pathlib import Path; p=json.loads(Path(\"/inputs/job-envelope.json\").read_text()); Path(\"/tmp/job.json\").write_text(json.dumps(p[\"payload\"]))'"+'\n'
    entry+=f'exec "$P" -B /experiment/scripts/lfm_skip_grade.py --job /tmp/job.json --deadline {deadline} --isolated-modal-sandbox'+(' --extract-wrappers' if extract_wrappers else '')+'\n'
    from scripts.lfm_pilot_code_grader import RUNTIME_MARKER
    app=modal.App.lookup(base.APP,create_if_missing=False)
    try:
        s=modal.Sandbox.create('/bin/bash','-c',entry,app=app,image=image,timeout=600,cpu=(1,1),memory=(4096,4096),gpu=None,block_network=True,include_oidc_identity_token=False,secrets=[],volumes={},network_file_systems={},env={'PYTHONPATH':'/experiment','PYTHONDONTWRITEBYTECODE':'1','LFM_CODE_GRADER_ISOLATION':RUNTIME_MARKER},workdir='/experiment')
        base.record(key,status='submitted',sandbox_id=s.object_id,app_id=app.app_id)
        print(json.dumps({'sandbox_id':s.object_id,'reserved_usd':str(quote.worst_case_usd())}))
    except BaseException as error:
        base.record(key,status='create_failed_or_ambiguous',error=repr(error));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--extract-wrappers',action='store_true');a=p.parse_args()
    launch(a.extract_wrappers) if a.launch else prepare()
