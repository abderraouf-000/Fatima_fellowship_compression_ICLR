"""Transparent, identity-bound checkpoints for pinned HFLM generation batches.

Only completed token tensors are persisted. The upstream collator, generation
call, stopping rules and text postprocessing are not replaced. No resources are
created here; the caller supplies the durable-volume commit callback.
"""
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path


SCHEMA = 1
REQUIRED_BINDING = {
    'identity', 'model_revision', 'mask_sha256', 'protocol_sha256', 'runtime_sha256',
}
MAX_RECORD_BYTES = 16 * 1024 * 1024
MAX_TASK_BYTES = 256 * 1024 * 1024


def _bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('utf-8')


def _sha(value):
    return hashlib.sha256(_bytes(value)).hexdigest()


def _canonical(value):
    """Reject opaque objects instead of keying on unstable repr/object IDs."""
    import torch
    if isinstance(value, torch.Tensor):
        if value.dtype not in (torch.int64, torch.int32, torch.bool):
            raise ValueError('Only integer/bool generation input tensors are supported')
        return {'tensor_dtype': str(value.dtype), 'shape': list(value.shape),
                'data': value.detach().cpu().tolist()}
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError('Non-finite generation argument')
        return value
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    if isinstance(value, tuple):
        return {'tuple': [_canonical(item) for item in value]}
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        # Distinguish an ordinary dict from the encoding of a tensor/tuple.
        return {'mapping': {key: _canonical(item) for key, item in value.items()}}
    raise ValueError('Unsupported checkpoint argument type: ' + type(value).__name__)


def _binding(factory):
    binding = factory()
    if not isinstance(binding, dict) or not REQUIRED_BINDING.issubset(binding):
        raise ValueError('Incomplete model/mask/protocol/runtime checkpoint binding')
    for key in REQUIRED_BINDING:
        value = binding[key]
        if not isinstance(value, str) or not value:
            raise ValueError('Invalid checkpoint binding: ' + key)
        if key != 'model_revision' and (len(value) != 64 or any(c not in '0123456789abcdef' for c in value)):
            raise ValueError('Expected SHA256 checkpoint binding: ' + key)
    if any(not isinstance(key, str) for key in binding):
        raise ValueError('Checkpoint binding keys must be strings')
    return {key: _canonical(value) for key, value in binding.items()}


def _validate_tokens(tensor, context, maximum_length):
    import torch
    if not isinstance(tensor, torch.Tensor) or tensor.dtype not in (torch.int64, torch.int32):
        raise ValueError('Generation must return an integer token tensor')
    if tensor.ndim != 2 or tensor.shape[0] != context.shape[0]:
        raise ValueError('Generation batch shape changed')
    if not context.shape[1] <= tensor.shape[1] <= maximum_length:
        raise ValueError('Generation token length outside requested bounds')
    if torch.any(tensor < 0).item():
        raise ValueError('Negative output token')
    if not torch.equal(tensor[:, :context.shape[1]].to(context.device), context):
        raise ValueError('Causal generation did not preserve the input prefix')


def _decode_tokens(value, context, maximum_length):
    import torch
    if not isinstance(value, dict) or set(value) != {'tensor_dtype', 'shape', 'data'}:
        raise ValueError('Malformed checkpoint token payload')
    dtypes = {'torch.int64': torch.int64, 'torch.int32': torch.int32}
    shape = value['shape']
    if value['tensor_dtype'] not in dtypes or not isinstance(shape, list) or len(shape) != 2:
        raise ValueError('Malformed checkpoint dtype/shape')
    if any(type(n) is not int or n < 0 for n in shape):
        raise ValueError('Invalid checkpoint dimensions')
    data = value['data']
    if not isinstance(data, list) or len(data) != shape[0]:
        raise ValueError('Checkpoint row count mismatch')
    maximum_token = (2**63 - 1) if value['tensor_dtype'] == 'torch.int64' else (2**31 - 1)
    if any(not isinstance(row, list) or len(row) != shape[1]
           or any(type(token) is not int or not 0 <= token <= maximum_token for token in row)
           for row in data):
        raise ValueError('Invalid checkpoint token values')
    tensor = torch.tensor(data, dtype=dtypes[value['tensor_dtype']], device=context.device)
    _validate_tokens(tensor, context, maximum_length)
    return tensor


def _write_exclusive(path, data):
    """Publish a closed file atomically; the caller commits the remote volume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix('.publish.lock')
    # Atomic rename is already used by the workflow on Modal Volumes. Do not
    # assume the remote filesystem implements hard links.
    with lock.open('xb') as handle:
        handle.write(b'publishing')
    descriptor, temporary = tempfile.mkstemp(prefix='.batch-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(data)
            handle.flush()
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError('Conflicting generation checkpoint; refusing overwrite')
        else:
            os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
        lock.unlink()


class BatchCheckpoint:
    def __init__(self, model_class, root, binding_factory, commit):
        if not callable(binding_factory) or not callable(commit):
            raise TypeError('Binding factory and durable commit callback are required')
        if getattr(model_class._model_generate, '_qwen_batch_checkpoint', False):
            raise RuntimeError('Batch checkpoint hook is already installed')
        self.model_class = model_class
        self.root = Path(root)
        self.binding_factory = binding_factory
        self.commit = commit
        self.original = model_class._model_generate
        self.hits = self.misses = 0
        self.durable_rows = 0

        def wrapped(model, context, max_length, stop, **generation_kwargs):
            return self.generate(model, context, max_length, stop, **generation_kwargs)

        wrapped._qwen_batch_checkpoint = True
        self.wrapped = wrapped
        model_class._model_generate = wrapped

    def restore(self):
        if self.model_class._model_generate is not self.wrapped:
            raise RuntimeError('Generation hook changed after checkpoint installation')
        self.model_class._model_generate = self.original

    def generate(self, model, context, max_length, stop, **generation_kwargs):
        import torch
        if (generation_kwargs.get('do_sample') not in (None, False)
                or (generation_kwargs.get('do_sample') is None
                    and generation_kwargs.get('temperature', 0.0) != 0.0)
                or generation_kwargs.get('num_beams', 1) != 1
                or generation_kwargs.get('num_return_sequences', 1) != 1):
            raise ValueError('Batch checkpoint supports only the frozen greedy generation')
        if not isinstance(context, torch.Tensor) or context.dtype not in (torch.int64, torch.int32):
            raise ValueError('Expected integer input tokens')
        if context.ndim != 2 or not all(context.shape) or torch.any(context < 0).item():
            raise ValueError('Invalid generation context')
        if type(max_length) is not int or max_length <= context.shape[1]:
            raise ValueError('Invalid generation length')
        if not isinstance(stop, list) or any(not isinstance(s, str) for s in stop):
            raise ValueError('Invalid stopping strings')
        if 'max_new_tokens' in generation_kwargs:
            raise ValueError('Unexpected max_new_tokens at the pinned HFLM boundary')
        binding = _binding(self.binding_factory)
        request = _canonical({'context': context, 'max_length': max_length,
                              'stop': stop, 'generation_kwargs': generation_kwargs})
        key = _sha({'schema': SCHEMA, 'binding': binding, 'request': request})
        folder = self.root / binding['identity']
        path = folder / (key + '.json')
        if path.exists():
            if path.stat().st_size > MAX_RECORD_BYTES:
                raise ValueError('Oversized checkpoint')
            record = json.loads(path.read_bytes())
            if (not isinstance(record, dict)
                    or set(record) != {'schema', 'key', 'binding', 'request', 'output', 'output_sha256'}
                    or record['schema'] != SCHEMA or record['key'] != key
                    or record['binding'] != binding or record['request'] != request
                    or _sha(record['output']) != record['output_sha256']):
                raise ValueError('Checkpoint identity or integrity mismatch')
            result = _decode_tokens(record['output'], context, max_length)
            self.commit()
            self.hits += 1
            self._progress('replay', binding['identity'], key, context.shape[0])
            return result
        # Pass exactly the original arguments: no padding, sampling or stop edits.
        result = self.original(model, context, max_length, stop, **generation_kwargs)
        _validate_tokens(result, context, max_length)
        output = _canonical(result)
        data = _bytes({'schema': SCHEMA, 'key': key, 'binding': binding,
                       'request': request, 'output': output, 'output_sha256': _sha(output)})
        if len(data) > MAX_RECORD_BYTES:
            raise ValueError('Checkpoint record exceeds size bound')
        used = sum(p.stat().st_size for p in folder.glob('*.json'))
        if used + len(data) > MAX_TASK_BYTES:
            raise ValueError('Task checkpoint storage bound exceeded')
        _write_exclusive(path, data)
        self.commit()  # A failed durability barrier must fail the operation.
        self.misses += 1
        self._progress('saved', binding['identity'], key, context.shape[0])
        return result

    def _progress(self, kind, identity, key, batch_rows):
        self.durable_rows += int(batch_rows)
        print('QWEN_BATCH_CHECKPOINT=' + json.dumps({
            'kind': kind, 'identity': identity, 'key': key,
            'batch_rows': int(batch_rows), 'durable_rows_this_process': self.durable_rows,
            'saved_batches': self.misses, 'replayed_batches': self.hits,
        }, sort_keys=True), flush=True)


def install_batch_checkpoint(model_class, root, binding_factory, commit):
    """Install once per worker process; binding_factory reads verified masks.

    The caller must supply the frozen identity/model revision and SHA256 values
    for applied masks, the scientific protocol and the actual runtime source/
    dependency manifest. ``commit`` must durably flush the results volume.
    """
    return BatchCheckpoint(model_class, root, binding_factory, commit)
