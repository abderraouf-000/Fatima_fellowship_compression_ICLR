"""Offline domain grading supervisor. Never permits host execution fallback.

Launcher must enforce a network-blocked, no-secrets/no-volumes CPU sandbox,
hard resource limits and <=3600-second provider lifetime. No cloud calls here.
"""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.lfm_pilot_code_grader import require_isolated_runtime
from src.mixed_domain_pruning.calibration import canonical_hash

MAX_BYTES = 16*1024**2
CONDITIONS = {'unpruned','replaceability','reap','least_frequency'}
DOMAINS = {'math','coding','commonsense','science','instruction_following','entity_extraction','tool_calling'}


def validate_bundle(bundle):
    payload = {k:v for k,v in bundle.items() if k != 'bundle_sha256'}
    if bundle.get('schema') not in ('lfm_domain_grading_v1','lfm_seven_skip_grading_v1') or canonical_hash(payload) != bundle.get('bundle_sha256'):
        raise ValueError('Invalid sealed grading bundle')
    if bundle['schema'] == 'lfm_seven_skip_grading_v1':
        from scripts.lfm_domain_bundle import SKIP_PHASE_SHA256
        if bundle.get('phase_manifest_sha256') != SKIP_PHASE_SHA256:
            raise ValueError('Wrong frozen skip phase')
    if bundle['domain'] not in DOMAINS or len(bundle['cases']) != 128:
        raise ValueError('Incomplete or unknown domain')
    seen = set()
    examples = {}
    for case in bundle['cases']:
        ex, response = case['example'], case['response']
        if canonical_hash(ex) != case['example_sha256'] or canonical_hash(response) != case['response_sha256']:
            raise ValueError('Case checksum mismatch')
        index, condition = response['question_index'], response['condition']
        if type(index) is not int or not 0 <= index < 32 or condition not in CONDITIONS or (index,condition) in seen:
            raise ValueError('Duplicate or invalid pair')
        seen.add((index,condition))
        if (response['domain'] != bundle['domain'] or response['item_id'] != ex['id']
                or response['prepared_sha256'] != bundle['prepared_sha256']):
            raise ValueError('Case identity mismatch')
        if index in examples and examples[index] != case['example_sha256']:
            raise ValueError('Conditions use different questions/tests')
        examples[index] = case['example_sha256']
    return bundle['cases']


def bounded_noncode(domain, case, uid, gid, *, extract_wrappers=False):
    """Parse untrusted text in an unprivileged, resource-limited subprocess."""
    def limits():
        import resource
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CPU,(10,10))
        resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
        resource.setrlimit(resource.RLIMIT_FSIZE,(65536,65536))
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        os.setgroups([]); os.setgid(gid); os.setuid(uid)
    source = ('import json,sys,resource\n'
              'resource.setrlimit(resource.RLIMIT_NPROC,(0,0))\n'
              f'sys.path.insert(0,{str(ROOT)!r})\n'
              'from scripts.lfm_domain_grading import score\n'
              'x=json.load(sys.stdin)\n'
              'strict=score(x["domain"],x["example"],x["response"])\n'
              + ('from scripts.lfm_skip_extraction import extracted_case\n'
                 'try:\n'
                 ' c=extracted_case(x)\n'
                 ' result=score(x["domain"],c["example"],c["response"])\n'
                 'except (ValueError,SyntaxError,TypeError,RecursionError):\n'
                 ' result={"passed":False,"reason":"invalid_wrapper_extraction"}\n'
                 'result["strict_format_outcome"]=strict\n' if extract_wrappers else 'result=strict\n')
              + 'print(json.dumps(result))\n')
    env = {'PATH':'/usr/bin:/bin','PYTHONHASHSEED':'1234',
           'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
           'PYTHONPATH':os.environ.get('PYTHONPATH',''),
           'NLTK_DATA':os.environ.get('NLTK_DATA','/opt/nltk_data')}
    with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
        os.chmod(directory,0o755)
        process = subprocess.Popen([sys.executable,'-c',source],stdin=subprocess.PIPE,
                                   stdout=output,stderr=errors,cwd=directory,
                                   env=env,preexec_fn=limits)
        try:
            process.communicate(json.dumps({'domain':domain,**case}).encode(),timeout=15)
        except subprocess.TimeoutExpired:
            try: os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            process.wait()
            return {'passed':None,'reason':'grader_timeout'}
        output.seek(0); data = output.read(65537)
        if process.returncode != 0 or len(data)>65536:
            errors.seek(0); detail=errors.read(65536).decode('utf8',errors='replace')
            return {'passed':None,'reason':'grader_process_error','exit_code':process.returncode,'stderr_tail':detail[-4096:]}
        try: result=json.loads(data)
        except ValueError: return {'passed':None,'reason':'grader_invalid_output'}
        if not isinstance(result,dict) or type(result.get('passed')) is not bool:
            return {'passed':None,'reason':'grader_invalid_result'}
        return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',required=True)
    parser.add_argument('--deadline-epoch',required=True,type=float)
    parser.add_argument('--isolated-modal-sandbox',action='store_true')
    args=parser.parse_args()
    uid,gid=require_isolated_runtime(explicitly_requested=args.isolated_modal_sandbox)
    if not math.isfinite(args.deadline_epoch) or not 30 < args.deadline_epoch-time.time() <= 3600:
        raise ValueError('Bounded whole-resource deadline required')
    with open(args.bundle,'rb') as handle: data=handle.read(MAX_BYTES+1)
    if len(data)>MAX_BYTES: raise ValueError('Bundle too large')
    bundle=json.loads(data); cases=validate_bundle(bundle)
    results=[]
    def emit(kind,**fields):
        print(json.dumps({'kind':kind,'bundle_sha256':bundle['bundle_sha256'],**fields}),flush=True)
    emit('grading_start',domain=bundle['domain'],cases=128)
    for case in cases:
        if args.deadline_epoch-time.time()<30:
            emit('grading_stopped_deadline',completed=len(results)); return 2
        if bundle['domain']=='coding':
            from scripts.lfm_domain_grading import score
            outcome=score('coding',case['example'],case['response'],isolated_code=True)
        else: outcome=bounded_noncode(bundle['domain'],case,uid,gid,
            extract_wrappers=bundle['schema']=='lfm_seven_skip_grading_v1' and bundle['domain']=='tool_calling')
        record={'response_sha256':case['response_sha256'],'example_sha256':case['example_sha256'],'outcome':outcome}
        results.append(record); emit('grading_result',**record)
    errors=any(r['outcome']['passed'] is None for r in results)
    emit('grading_complete',completed=len(results),results_sha256=canonical_hash(results),infrastructure_errors=errors)
    return int(errors)


if __name__=='__main__': raise SystemExit(main())
