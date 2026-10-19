"""Frozen work plans, deterministic balanced assignment, execution and merge.

No provider API or automatic worker creation. Each worker owns explicit shards;
restart requires approval but completed requests are always reused verbatim.
"""
from contextlib import nullcontext
from pathlib import Path
import math
from .calibration import canonical_hash
from .artifacts import read_checkpoint, save_checkpoint
from .efficient_eval import METHODS, MODES, ResultStore, run_requests, require_time


def seal_plan(jobs, workers=7, shard_size=16):
    if type(workers) is not int or not 1 <= workers <= 7 or type(shard_size) is not int or shard_size < 1:
        raise ValueError('Invalid worker or shard bound')
    shards, seen = [], set()
    for job in jobs:
        binding, requests = job['binding'], job['requests']
        if binding['domain'] not in MODES or binding['method'] not in METHODS or binding['mode'] != MODES[binding['domain']]:
            raise ValueError('Invalid domain/method/protocol')
        if binding['mask_sha256'] != canonical_hash(job['removed']):
            raise ValueError('Mask identity mismatch')
        if binding['method'] == 'unpruned' and job['removed']:
            raise ValueError('Baseline cannot have a mask')
        if binding['method'] != 'unpruned' and not job['removed']:
            raise ValueError('Pruned condition missing mask')
        estimate = job['estimated_seconds_per_request']
        if not math.isfinite(estimate) or estimate <= 0: raise ValueError('Invalid duration estimate')
        for r in requests:
            key = (canonical_hash(binding), r['id'])
            if key in seen: raise ValueError('Duplicate question/method')
            seen.add(key)
            if binding['mode'] == 'generation' and (type(r.get('seed')) is not int or not r.get('input_ids')):
                raise ValueError('Frozen tokens and seed required')
        for start in range(0, len(requests), shard_size):
            part = dict(job, requests=requests[start:start+shard_size])
            part['shard_id'] = canonical_hash(part)
            shards.append(part)
    loads, assignments = [0.0]*workers, [[] for _ in range(workers)]
    for s in sorted(shards, key=lambda x: (-len(x['requests'])*x['estimated_seconds_per_request'], x['shard_id'])):
        owner = min(range(workers), key=lambda i: (loads[i], i))
        assignments[owner].append(s)
        loads[owner] += len(s['requests'])*s['estimated_seconds_per_request']
    return {'schema': 1, 'paid_launch_authorized': False, 'assignments': assignments,
            'estimated_worker_seconds': loads, 'planned_responses': len(seen),
            'automatic_retries': False}


def run_worker(plan, worker, root, lease, backend_factory, mask_factory, commit=lambda: None, input_root=None):
    """Loaded model is owned by backend_factory; never loaded per question."""
    require_time(lease, 900)
    if type(worker) is not int or not 0 <= worker < len(plan['assignments']):
        raise ValueError('Unknown worker')
    if lease.get('plan_sha256') != canonical_hash(plan): raise ValueError('Lease belongs to another plan')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ('worker-%d.lock' % worker)
    # A previous interrupted owner must be reconciled explicitly, never auto-stolen.
    with lock.open('x') as f: f.write(canonical_hash(plan))
    report = {'worker': worker, 'completed_shards': [], 'status': 'running'}
    try:
        for job in plan['assignments'][worker]:
            if 'requests' not in job:
                from scripts.plan_lfm_rauf_match import hydrate
                job=hydrate(job,input_root)
            store = ResultStore(root/'answers', job['binding'], commit)
            requests = job['requests']
            if all(store.get(r) is not None for r in requests):
                report['completed_shards'].append(job['shard_id'])
                continue
            context = nullcontext() if job['binding']['method'] == 'unpruned' else mask_factory(job)
            with context:
                backend = backend_factory(job, store)
                run_requests(requests, store, backend, lease,
                             batch_size=job.get('batch_size', 4) if (job['binding']['mode']!='generation' or getattr(backend, 'greedy_batch_safe', False)) else 1)
            report['completed_shards'].append(job['shard_id'])
        report['status'] = 'complete'
    except Exception as error:
        report.update(status='stopped', error=type(error).__name__+': '+str(error))
        raise
    finally:
        try:
            status_path = root/('worker-%d-status.json' % worker)
            previous = read_checkpoint(status_path)[1] if status_path.exists() else None
            save_checkpoint(status_path, dict(report, plan_sha256=canonical_hash(plan)), expected_previous_sha256=previous)
            commit()
        finally:
            lock.unlink()  # Only the newly-created lock, never data or user artifacts.
    return report


def merge(plan, root, grades=(), input_root=None):
    """Missing != failure. Accept external grades only when bound to exact bytes.

    grade: binding_sha256, request_sha256, result_sha256, passed, strict_passed,
    grading_policy_sha256. Callers must use their admitted isolated grader output.
    """
    index = {}
    for g in grades:
        key = (g['binding_sha256'], g['request_sha256'])
        if key in index: raise ValueError('Duplicate grade')
        if type(g.get('passed')) is not bool or type(g.get('strict_passed')) is not bool or not g.get('grading_policy_sha256'):
            raise ValueError('Explicit grade policy and booleans required')
        index[key] = g
    rows, used = {}, set()
    for worker in plan['assignments']:
        for job in worker:
            if 'requests' not in job:
                from scripts.plan_lfm_rauf_match import hydrate
                job=hydrate(job,input_root)
            b = job['binding']; key = (b['model_id'], b['revision'], b['domain'], b['method'], b['protocol_sha256'], b.get('pruning_fraction'), b['mask_sha256'])
            row = rows.setdefault(key, dict(model_id=b['model_id'], revision=b['revision'], domain=b['domain'], method=b['method'], protocol_sha256=b['protocol_sha256'],
                pruning_fraction=b.get('pruning_fraction'), mask_sha256=b['mask_sha256'], planned=0, saved=0, missing=0, cutoffs=0, pending_grading=0, correct=0, strict_correct=0,
                mode=b['mode'],strict_correct_label='official acc (not format compliance)' if b['mode']=='likelihood' else 'strict original grading'))
            store = ResultStore(Path(root)/'answers', b)
            for r in job['requests']:
                row['planned'] += 1
                result = store.get(r)
                if result is None: row['missing'] += 1; continue
                row['saved'] += 1
                gkey = (canonical_hash(b), canonical_hash(r))
                g = index.get(gkey)
                if g:
                    used.add(gkey)
                    if g['result_sha256'] != canonical_hash(result): raise ValueError('Grade does not match exact saved answer')
                    previous_policy = row.setdefault('grading_policy_sha256',g['grading_policy_sha256'])
                    if previous_policy != g['grading_policy_sha256']: raise ValueError('Mixed grading policies within one score')
                    row['correct_label']=g.get('metric_label','completed final-answer correctness')
                if b['mode'] == 'generation' and result['stop_reason'] not in ('eos', 'stop_sequence'):
                    row['cutoffs'] += 1
                    continue
                if g is None: row['pending_grading'] += 1; continue
                row['correct'] += int(g['passed']); row['strict_correct'] += int(g['strict_passed'])
    if set(index) != used: raise ValueError('Extraneous grade outside saved plan')
    for row in rows.values():
        row['accuracy_saved'] = row['correct']/row['saved'] if row['saved'] and not row['pending_grading'] else None
        row['accuracy_full'] = row['correct']/row['planned'] if row['planned'] and not row['missing'] and not row['pending_grading'] else None
    return {'plan_sha256': canonical_hash(plan), 'rows': list(rows.values())}


def likelihood_grades(plan, root, metric='acc_norm', input_root=None):
    """Extract official per-sample metrics; no letter parsing or program execution.

    acc_norm is the reported metric by default; strict_passed here stores acc,
    NOT output-format compliance. This distinction is included in grade policy.
    """
    if metric not in ('acc','acc_norm'): raise ValueError('Unknown likelihood metric')
    grades=[]
    policy=canonical_hash({'metric':metric,'secondary':'acc','kind':'official_likelihood_not_format_score'})
    for worker in plan['assignments']:
        for job in worker:
            if 'requests' not in job:
                from scripts.plan_lfm_rauf_match import hydrate
                job=hydrate(job,input_root)
            b=job['binding']
            if b['mode']!='likelihood': continue
            store=ResultStore(Path(root)/'answers',b)
            for request in job['requests']:
                result=store.get(request)
                if result is None: continue
                sample=result['harness_sample']
                if sample['doc_id']!=request['dataset_index']: raise ValueError('Wrong upstream sample')
                if sample.get(metric) not in (0,1) or sample.get('acc') not in (0,1): raise ValueError('Missing binary official metrics')
                grades.append(dict(binding_sha256=canonical_hash(b),request_sha256=canonical_hash(request),
                    result_sha256=canonical_hash(result),passed=bool(sample[metric]),strict_passed=bool(sample['acc']),
                    grading_policy_sha256=policy,metric_label='official '+metric))
    return grades


def reserve_quote(worker_lifetimes, hourly_rate, ancillary_cap):
    """A spend ceiling from explicit lifetimes, NOT a completion guarantee."""
    if not worker_lifetimes or len(worker_lifetimes)>7 or any(not math.isfinite(s) or s<=0 for s in worker_lifetimes):
        raise ValueError('Explicit finite lifetimes required')
    if not math.isfinite(hourly_rate) or hourly_rate<=0 or not math.isfinite(ancillary_cap) or ancillary_cap<0:
        raise ValueError('Invalid price/hold')
    return {'maximum_compute_usd': sum(worker_lifetimes)*hourly_rate/3600,
            'maximum_total_usd': sum(worker_lifetimes)*hourly_rate/3600+ancillary_cap,
            'completion_guaranteed': False, 'paid_launch_authorized': False}
