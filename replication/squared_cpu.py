"""Stage, submit once and collect isolated grading for squared REAP. No GPU calls."""
from decimal import Decimal
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

from replication.protocol import atomic_json
from replication.ratio25_launch import source_hashes
from replication.ratio25_launch_grader import (
    CACHE as CACHE_FILE, GRADER_SECONDS, RESERVATION, attempts, bounded_log,
    sandbox_kwargs, validate_grade,
)
from replication.ratio25_results import json_bytes, phase_lock, sha, write_once
from replication.squared_grading import bundles
from replication.squared_modal import IMAGE_ID, validate_manifest
from replication.squared_reap import CAP, CACHE, GRADER, PHASE, ROOT, proposal
from replication.squared_recovery import BoundedReader, validated_samples

MAX_ATTEMPTS = 12
MAX_CONCURRENT = 4
HOLD = Decimal('3.12')
GRADER_FILE = ROOT/'replication/grade_saved.py'
BOUNDS = dict(seconds=3600, cpu=[1, 1], memory_mib=[4096, 4096], network=False,
              secrets=False, volumes=False, gpu=False, automatic_retries=0)


def _phase(evidence):
    raw = (evidence/'launch.json').read_bytes()
    launch = json.loads(raw)
    manifest_raw = (evidence/'manifest.json').read_bytes()
    manifest = json.loads(manifest_raw)
    validate_manifest(manifest)
    sources = source_hashes()
    budget = proposal(launch['rates'])
    if (launch.get('phase') != PHASE or launch.get('status') != 'submitted'
            or Decimal(str(launch.get('approved_cap_usd', 0))) != CAP
            or Decimal(str(launch.get('grading_hold_usd', 0))) != HOLD
            or launch.get('reserved_usd') != budget['total'] or launch.get('pricing') != budget
            or launch.get('automatic_retries') != 0
            or GRADER_SECONDS != BOUNDS['seconds'] or MAX_ATTEMPTS * RESERVATION != HOLD
            or not re.fullmatch('[0-9a-f]{40}', launch.get('pushed_commit', ''))
            or launch.get('manifest_sha256') != sha(manifest_raw)
            or launch.get('source') != sources or manifest.get('source') != sources
            or sha(GRADER_FILE.read_bytes()) != GRADER or sha(CACHE_FILE.read_bytes()) != CACHE):
        raise ValueError('Unverified squared grading phase, budget, source or frozen inputs')
    submissions = launch['submissions']
    if (set(submissions) != {'codealpaca_1005', 'codealpaca_1006'}
            or any(v.get('status') != 'submitted' or not v.get('call_id') for v in submissions.values())):
        raise ValueError('Missing original worker submissions')
    binding = dict(phase=PHASE, phase_launch_sha256=sha(raw), pushed_commit=launch['pushed_commit'],
                   grader_source_sha256=GRADER, cache_sha256=CACHE, reserved_usd=str(RESERVATION),
                   **BOUNDS)
    return {r['identity']: r for r in manifest['inventory']}, binding


def _prior(evidence, rows, binding):
    prior = attempts(evidence)
    seen = set()
    for path, rec in prior:
        key = (rec['evaluation_identity'], rec['policy'])
        if (any(rec.get(k) != v for k, v in binding.items()) or key in seen
                or key[1] not in rows.get(key[0], {}).get('grading', [])
                or rec['identity'] != path.stem or not re.fullmatch('[0-9a-f]{64}', path.stem)
                or sha((evidence/'bundles'/path.name).read_bytes()) != rec['bundle_sha256']):
            raise ValueError('Foreign or altered grading reservation or bundle')
        seen.add(key)
    if len(prior) > MAX_ATTEMPTS:
        raise ValueError('Exceeded grading hold')
    return prior


def _stage(row, policy, evidence):
    obj = bundles(row, validated_samples(row, evidence))[policy]
    path = evidence/'bundles'/(obj['identity']+'.json')
    raw = json_bytes(obj)
    write_once(path, raw)
    return path, raw


def _cost():
    rates = json.loads(subprocess.check_output(
        [sys.executable, '-m', 'modal', 'billing', 'rates', '--json'], text=True))
    cpu, ram = (Decimal(str(rates[k])) for k in ('cpu_hour_cost_sandbox', 'mem_gib_hour_cost_sandbox'))
    if not (cpu > 0 and ram > 0 and cpu + 4 * ram <= RESERVATION):
        raise ValueError('CPU sandbox price exceeds grading reservation')
    return str(cpu + 4 * ram)


def submit(row, policy, evidence):
    """Reserve one hour before create. A lost create response also consumes the slot."""
    evidence = Path(evidence)
    with phase_lock(evidence, 'grading'):
        rows, binding = _phase(evidence)
        if row != rows.get(row['identity']) or policy not in row['grading']:
            raise ValueError('Unknown evaluation or extraction policy')
        prior = _prior(evidence, rows, binding)
        key = dict(evaluation_identity=row['identity'], policy=policy)
        for _, rec in prior:
            if all(rec[k] == v for k, v in key.items()):
                return dict(key, identity=rec['identity'], status='already_attempted')
        if len(prior) >= MAX_ATTEMPTS:
            raise ValueError('No remaining grading reservations')
        if sum(rec['status'] not in ('completed', 'failed') for _, rec in prior) >= MAX_CONCURRENT:
            return dict(key, status='capacity_full')
        bundle, raw = _stage(row, policy, evidence)
        key['identity'] = bundle.stem
        path = evidence/'graders'/bundle.name
        record = dict(binding, **key, bundle_sha256=sha(raw), compute_ceiling_usd=_cost(),
                      status='reserved_before_create', reserved_at=time.time())
        write_once(path, json_bytes(record))
        try:
            import modal
            image = modal.Image.from_id(IMAGE_ID)
            for file, name in [(bundle, 'bundle.json'), (CACHE_FILE, 'cache.tar.gz'),
                               (GRADER_FILE, 'grade_saved.py')]:
                image = image.add_local_file(str(file.resolve()), '/inputs/'+name, copy=False)
            app = modal.App.lookup('qwen3-score-variation', create_if_missing=False)
            args, kwargs = sandbox_kwargs(image, app, record['bundle_sha256'])
            sandbox = modal.Sandbox.create(*args, **kwargs)
            record.update(status='submitted', sandbox_id=sandbox.object_id)
        except BaseException as error:
            atomic_json(path, dict(record, status='failed_or_ambiguous', error=repr(error)))
            raise
        atomic_json(path, record)
        return dict(key, status='submitted', sandbox_id=record['sandbox_id'])


def validate_result(value, raw):
    validate_grade(value, raw)
    metric = 'pass@1' if json.loads(raw)['task'] == 'humaneval' else 'pass_at_1'
    scores = []
    for sample in value['samples']:
        score = sample['metrics'].get(metric)
        if (type(sample['doc_id']) is not int or set(sample['metrics']) != {metric}
                or type(score) not in (int, float) or score not in (0, 1)):
            raise ValueError('Invalid coding grade')
        scores.append(score)
    mean = value['metrics'].get(metric)
    if (set(value['metrics']) != {metric} or type(mean) not in (int, float)
            or not math.isclose(mean, sum(scores)/len(scores), rel_tol=0, abs_tol=1e-12)):
        raise ValueError('Inconsistent coding aggregate')


def collect(evidence):
    """Recover completed, bounded logs once and verify every reported grade."""
    import modal
    evidence = Path(evidence)
    reader = BoundedReader(None, evidence)
    updates = []
    with phase_lock(evidence, 'grading'):
        rows, binding = _phase(evidence)
        for path, rec in _prior(evidence, rows, binding):
            key = {k: rec[k] for k in ('identity', 'evaluation_identity', 'policy')}
            result = path.with_suffix('.results.json')
            if rec['status'] == 'completed':
                if sha(result.read_bytes()) != rec['result_sha256']:
                    raise ValueError('Completed grading result changed')
                continue
            if rec['status'] == 'failed':
                continue
            if rec['status'] != 'submitted' or not rec.get('sandbox_id'):
                updates.append(dict(key, status='requires_reconciliation'))
                continue
            sandbox = modal.Sandbox.from_id(rec['sandbox_id'])
            code = sandbox.poll()
            if code is None:
                continue
            for channel in ('stdout', 'stderr'):
                dest = path.with_suffix('.'+channel+'.txt')
                if not dest.exists():
                    write_once(dest, bounded_log(getattr(sandbox, channel), reader, path.stem+':'+channel))
            rec.update(exit_code=code, finished_at=time.time())
            if code:
                atomic_json(path, dict(rec, status='failed'))
                updates.append(dict(key, status='failed', exit_code=code))
                continue
            stdout = path.with_suffix('.stdout.txt').read_text()
            lines = [s for s in stdout.splitlines() if s.startswith('QWEN_GRADES_JSON=')]
            if len(lines) != 1:
                raise ValueError('Missing or duplicate sandbox result')
            value = json.loads(lines[0].split('=', 1)[1])
            bundle, raw = _stage(rows[rec['evaluation_identity']], rec['policy'], evidence)
            if bundle.stem != rec['identity'] or sha(raw) != rec['bundle_sha256']:
                raise ValueError('Graded bundle differs from verified answers')
            validate_result(value, raw)
            data = json_bytes(value)
            write_once(result, data)
            atomic_json(path, dict(rec, status='completed', result_sha256=sha(data)))
            updates.append(dict(key, status='graded', metrics=value['metrics']))
    return updates
