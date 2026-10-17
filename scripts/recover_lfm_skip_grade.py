"""Recover and verify isolated diagnostic grading logs; never execute answers."""
import json
import argparse
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.launch_lfm_domains import PREP, record
from src.mixed_domain_pruning.artifacts import read_checkpoint, save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash
from scripts.lfm_pilot_code_grader import digest as log_digest

def main():
    import modal
    p=argparse.ArgumentParser();p.add_argument('--extract-wrappers',action='store_true');a=p.parse_args()
    ledger = read_checkpoint(PREP / 'new_study_ledger.json')[0]
    key = 'skip_grade:wrapper_extraction_v1' if a.extract_wrappers else 'skip_grade:coding_tool_v1'
    sandbox = modal.Sandbox.from_id(ledger['reservations'][key]['sandbox_id'])
    exit_code = sandbox.poll()
    if exit_code is None:
        print(json.dumps({'running': True})); return
    stdout, stderr = sandbox.stdout.read(), sandbox.stderr.read()
    destination = PREP / 'skip_grade_recovered' / str(time.time_ns())
    save_checkpoint(destination / 'logs.json', {'stdout': stdout, 'stderr': stderr, 'exit_code': exit_code})
    job = read_checkpoint(PREP / 'skip_grading_job.json')[0]
    rows = []; final = None
    for line in stdout.splitlines():
        if not line.startswith('LFM_CODE_GRADE '): continue
        envelope = json.loads(line.removeprefix('LFM_CODE_GRADE '))
        p = envelope['payload']
        if envelope['schema_version'] != 1 or log_digest(p) != envelope['payload_sha256'] or p['job_sha256'] != job['job_sha256']:
            raise ValueError('Invalid grading log identity/checksum')
        if final is not None: raise ValueError('Records after completion')
        if p['kind'] == 'skip_grade_result':
            rows.append({k: v for k, v in p.items() if k not in ('kind', 'job_sha256')})
        elif p['kind'] == 'skip_grade_complete': final = p
        else: raise ValueError('Unexpected grading record')
    if final is None or final['results'] != rows or canonical_hash(rows) != final['results_sha256']:
        raise ValueError(f'Incomplete/corrupt grading; logs preserved at {destination}')
    expected = {(c['response']['domain'], c['response']['condition']): c['response_sha256'] for c in job['cases']}
    actual = {(r['domain'], r['condition']): r['response_sha256'] for r in rows}
    if len(rows) != 8 or actual != expected: raise ValueError('Wrong grading cases')
    if a.extract_wrappers:
        from scripts.lfm_skip_extraction import extracted_case, POLICY
        for row in rows:
            case=next(c for c in job['cases'] if c['response_sha256']==row['response_sha256'])
            if row.get('extraction_policy')!=POLICY or row['extracted_text_sha256']!=canonical_hash(extracted_case(case)['response']['parsed']['final_text']):
                raise ValueError('Extracted answer mismatch')
    report = {'directory': str(destination), 'exit_code': exit_code, 'job_sha256': job['job_sha256'], 'results': rows}
    save_checkpoint(destination / 'verified.json', report)
    path = PREP / ('skip_grade_extracted_verified.json' if a.extract_wrappers else 'skip_grade_verified.json')
    previous = read_checkpoint(path)[1] if path.exists() else None
    save_checkpoint(path, report, expected_previous_sha256=previous)
    record(key, status='grading_finished', exit_code=exit_code, verified_results=str(destination / 'verified.json'))
    print(json.dumps(report))

if __name__ == '__main__': main()
