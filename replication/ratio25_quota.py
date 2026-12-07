"""Cross-process pre-write quota for one new study group; old data is read-only."""
import builtins
import fcntl
import hashlib
import io
import json
import os
import stat
import tempfile
from pathlib import Path


class QuotaFile:
    def __init__(self, handle, path, budget):
        self.handle, self.path, self.budget = handle, path, budget

    def __getattr__(self, name):
        return getattr(self.handle, name)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self.handle.__exit__(*args)

    def write(self, value):
        raw = value.encode(self.handle.encoding or 'utf-8') if isinstance(value, str) else value
        with self.budget.lock():
            self.handle.flush()
            old_size = self.path.stat().st_size
            position = old_size if 'a' in self.handle.mode else self.handle.tell()
            extra = max(0, position + len(raw) - old_size)
            if self.budget.used() + extra > self.budget.limit:
                raise RuntimeError('New study group storage limit reached; no automatic retry')
            result = self.handle.write(value)
            self.handle.flush()
            return result

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def truncate(self, size=None):
        size = self.handle.tell() if size is None else size
        with self.budget.lock():
            self.handle.flush()
            if self.budget.used() + max(0, size-self.path.stat().st_size) > self.budget.limit:
                raise RuntimeError('New study storage quota exceeded')
            return self.handle.truncate(size)

    def __iter__(self):
        return iter(self.handle)


class GroupQuota:
    def __init__(self, root, limit, original_open=builtins.open):
        self.root, self.limit = Path(root).resolve(), int(limit)
        self.root.mkdir(parents=True, exist_ok=True)
        self.original_open = original_open
        # Only processes in this worker share the lock. Modal Volumes do not
        # support distributed flock; /tmp is the container's local filesystem.
        self.lock_path = Path(tempfile.gettempdir()) / ('qwen25-quota-' + hashlib.sha256(str(self.root).encode()).hexdigest() + '.lock')

    def used(self):
        total = 0
        for path in self.root.rglob('*'):
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode):
                total += info.st_size
        return total

    def lock(self):
        from contextlib import contextmanager
        @contextmanager
        def held():
            with self.original_open(self.lock_path, 'ab') as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return held()


def install(root, limit=3*1024**3):
    original_builtin, original_io = builtins.open, io.open
    budget = GroupQuota(root, limit, original_builtin)
    def wrap(original):
        def bounded(file, mode='r', *args, **kwargs):
            path = None
            if any(x in mode for x in 'wax+'):
                if isinstance(file, (str, bytes, os.PathLike)):
                    path = Path(os.fsdecode(file)).resolve()
                elif isinstance(file, int):
                    # tempfile.mkstemp + os.fdopen is the existing checkpoint path.
                    if Path(f'/proc/self/fd/{file}').exists():
                        path = Path(os.readlink(f'/proc/self/fd/{file}')).resolve()
                    elif __import__('sys').platform == 'darwin':
                        path = Path(os.fsdecode(fcntl.fcntl(file, 50, b'\0'*1024).split(b'\0',1)[0])).resolve()
            if path is not None:
                if path.is_relative_to(budget.root) and path.name != '.quota.lock':
                    return QuotaFile(original(file, mode, *args, **kwargs), path, budget)
            return original(file, mode, *args, **kwargs)
        return bounded
    builtins.open, io.open = wrap(original_builtin), wrap(original_io)
    def bounded_move(original):
        def move(src, dst, *args, **kwargs):
            paths = [Path(os.fsdecode(p)).resolve() for p in (src, dst)]
            if any(p.is_relative_to(budget.root) for p in paths):
                if args or kwargs:
                    raise ValueError('Directory-descriptor moves are not supported inside the study quota')
                if not paths[0].is_relative_to(budget.root):
                    raise ValueError('Cannot import files past the study write quota')
                # Atomic checkpoint publication must not race a quota scan.
                with budget.lock():
                    return original(src, dst)
            return original(src, dst, *args, **kwargs)
        return move
    os.replace, os.rename = bounded_move(os.replace), bounded_move(os.rename)
    original_dump = json.dump
    def dump(obj, fp, *args, **kwargs):
        if isinstance(fp, QuotaFile):
            # Upstream saves full evaluation samples via json.dump. Coalesce
            # its thousands of tiny chunks without changing the JSON contents,
            # so each artifact needs one locked storage scan, not one per token.
            fp.write(json.dumps(obj, *args, **kwargs))
            return None
        return original_dump(obj, fp, *args, **kwargs)
    json.dump = dump
    return budget
