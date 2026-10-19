"""Shared, resumable evaluation infrastructure. No provisioning or downloads.

Likelihood and generation are different protocols: their caches never mix.
Callers supply an already-loaded model, verified artifacts, and a provider-bounded
execution lease. No generated program is executed by this module.
"""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import math
import time

from .artifacts import read_checkpoint, save_checkpoint
from .calibration import canonical_hash

METHODS = ('unpruned', 'replaceability', 'reap', 'least_frequency')
MODES = {'commonsense': 'likelihood', 'science': 'likelihood',
         'math': 'generation', 'coding': 'generation',
         'instruction_following': 'generation', 'entity_extraction': 'generation',
         'tool_calling': 'generation'}
HARNESS_COMMIT = 'd6de81643928d653435c431bae19945d41d32520'


def identity(*, model_id, revision, domain, method, mask_sha256,
             calibration_sha256, protocol_sha256, pruning_fraction=None):
    if domain not in MODES or method not in METHODS:
        raise ValueError('Unknown domain/method')
    for h in (mask_sha256, calibration_sha256, protocol_sha256):
        if len(h) != 64 or any(c not in '0123456789abcdef' for c in h):
            raise ValueError('Sealed artifact hashes required')
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('Immutable model revision required')
    result = dict(model_id=model_id, revision=revision, domain=domain, method=method,
                mask_sha256=mask_sha256, calibration_sha256=calibration_sha256,
                protocol_sha256=protocol_sha256, mode=MODES[domain])
    if pruning_fraction is not None:
        if pruning_fraction not in (0, .25, .5) or (method == 'unpruned') != (pruning_fraction == 0):
            raise ValueError('Invalid method/pruning ratio')
        result['pruning_fraction'] = pruning_fraction
    return result


class ResultStore:
    """Single-writer shard store; caller commits its cloud volume after each put."""
    def __init__(self, root, binding, commit=lambda: None):
        self.binding = binding
        self.root = Path(root) / canonical_hash(binding)
        self.commit = commit

    def path(self, request):
        return self.root / (canonical_hash(request) + '.json')

    def get(self, request):
        path = self.path(request)
        if not path.exists():
            return None
        obj, _ = read_checkpoint(path)
        if obj['binding'] != self.binding or obj['request'] != request:
            raise ValueError('Wrong cache identity')
        return obj['result']

    def put(self, request, result):
        if result is None:
            raise ValueError('Cannot persist missing result as a completed answer')
        old = self.get(request)
        if old is not None:
            if old != result:
                raise ValueError('Refusing to overwrite a saved result')
            return
        save_checkpoint(self.path(request), dict(binding=self.binding, request=request, result=result))
        self.commit()


def require_time(lease, reserve_seconds, now=None):
    now = time.time() if now is None else now
    if lease.get('approved') is not True or lease.get('reservation_recorded') is not True:
        raise PermissionError('Paid execution is not approved/reserved')
    deadline = lease.get('provider_hard_deadline_epoch', 0)
    if not math.isfinite(deadline) or deadline - now <= reserve_seconds + 60:
        raise TimeoutError('Do not begin work outside provider lifetime')


def run_requests(requests, store, backend, lease, *, batch_size=4, batch_seconds=900):
    """Persist each bounded batch; stop on errors, no OOM retries or children.

    Generation remains batch=1 to preserve existing per-question RNG semantics.
    Choice scoring may batch. All input requests and seeds must already be frozen.
    """
    if type(batch_size) is not int or not 1 <= batch_size <= 16:
        raise ValueError('Explicit batch bound required')
    if store.binding['mode'] == 'generation' and batch_size != 1 and not getattr(backend, 'greedy_batch_safe', False):
        raise ValueError('Sampled generation cannot silently change batching')
    keys = [canonical_hash(r) for r in requests]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate request identities')
    missing = [r for r in requests if store.get(r) is None]
    if getattr(backend, 'greedy_batch_safe', False):
        missing.sort(key=lambda r: (-len(r['input_ids']), canonical_hash(r)))
    for start in range(0, len(missing), batch_size):
        require_time(lease, batch_seconds)
        batch = missing[start:start + batch_size]
        results = backend(batch)
        if len(results) != len(batch) or any(r is None for r in results):
            raise ValueError('Backend returned incomplete batch')
        for request, result in zip(batch, results):
            store.put(request, result)
    return [store.get(r) for r in requests]


def freeze_full_items(old_items, full_items):
    """Preserve old selected indices/seeds, append remaining immutable items.

    Inputs are existing formatted evaluation items (not model outputs). No
    calibration is performed. Dataset bytes/revision must be verified upstream.
    """
    all_by_id = {x['id']: x for x in full_items}
    if len(all_by_id) != len(full_items) or len({x['id'] for x in old_items}) != len(old_items):
        raise ValueError('Duplicate dataset IDs')
    for x in old_items:
        if all_by_id.get(x['id']) != x:
            raise ValueError('Saved evaluation example changed')
    old_ids = {x['id'] for x in old_items}
    rest = sorted((x for x in full_items if x['id'] not in old_ids), key=canonical_hash)
    return [dict(index=i, seed=1234+i, example=x, example_sha256=canonical_hash(x))
            for i, x in enumerate(list(old_items) + rest)]


def shards(items, size):
    if type(size) is not int or size < 1:
        raise ValueError('Invalid shard size')
    return [items[i:i+size] for i in range(0, len(items), size)]


def import_compatible(store, request, result, previous_binding, previous_request):
    """No reuse across prompt, seed, mask, model, mode or protocol changes."""
    if store.binding != previous_binding or request != previous_request:
        raise ValueError('Saved result belongs to a different evaluation protocol')
    store.put(request, result)  # Includes saved cutoffs: never retry them.


def verify_lfm_reuse(directory, prepared, config, expected):
    from scripts.lfm_domain_bundle import verify_scoring
    records = {}
    for name in ('model', 'statistics', 'masks'):
        value, digest = read_checkpoint(Path(directory) / (name + '.json'))
        if digest != expected[name + '_sha256']:
            raise ValueError('Changed saved calibration/model/masks')
        records[name] = value
    if canonical_hash(prepared) != expected['prepared_sha256']:
        raise ValueError('Changed prepared data')
    verify_scoring(records['model']['config'], records['statistics'], records['masks'], prepared, config)
    return records


@contextmanager
def condition_context(model, job):
    """The baseline has no pruning hook; pruned conditions require explicit masks."""
    b=job['binding']
    if b['method']=='unpruned':
        if b.get('pruning_fraction',0)!=0 or job['removed']:
            raise ValueError('Baseline must have no removed experts')
        if job['calibration_model_id']!=b['model_id']:raise ValueError('Wrong model calibration')
        yield
    else:
        if not job['removed']:raise ValueError('Pruned condition requires explicit masks')
        with pruning_context(model,job['family'],job['removed'],
                calibration_model_id=job['calibration_model_id'],model_id=b['model_id']):yield

@contextmanager
def pruning_context(model, family, removed, *, calibration_model_id, model_id):
    if calibration_model_id != model_id:
        raise ValueError('Never apply another model\'s calibration/masks')
    if family == 'lfm':
        from .lfm_scoring import apply_lfm_pruning
        with apply_lfm_pruning(model.model, {int(k): tuple(v) for k,v in removed.items()}):
            yield
    elif family == 'gemma4':
        from .gemma_router import masked_router
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRouter
        routers = {n: m for n,m in model.named_modules() if type(m) is Gemma4TextRouter}
        if not routers or set(removed) != set(routers):
            raise ValueError('Explicit fresh Gemma mask for every native router required')
        with ExitStack() as stack:
            for name, router in routers.items():
                stack.enter_context(masked_router(router, removed[name]))
            yield
    else:
        raise ValueError('Unsupported model family')
