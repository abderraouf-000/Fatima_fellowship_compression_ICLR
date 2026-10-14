"""Atomic, checksummed JSON checkpoints; no pickle and no silent overwrite.

Local file locks coordinate processes on one filesystem. They do not provide a
distributed lock across Modal Volume mounts. The cloud launcher must separately
guarantee a single writer and explicitly commit the Volume after every save.
"""

import fcntl
import json
import os
import tempfile
from pathlib import Path

from .calibration import canonical_hash


def read_checkpoint(path: str | Path) -> tuple[dict, str]:
    envelope = json.loads(Path(path).read_text())
    if envelope.get("schema_version") != 1 or set(envelope) != {"schema_version", "payload", "payload_sha256"}:
        raise ValueError("invalid checkpoint envelope")
    payload = envelope["payload"]
    if not isinstance(payload, dict) or envelope["payload_sha256"] != canonical_hash(payload):
        raise ValueError("corrupt checkpoint checksum")
    return payload, envelope["payload_sha256"]


def save_checkpoint(path: str | Path, payload: dict, *, expected_previous_sha256: str | None = None) -> str:
    """Create, or CAS-replace a checkpoint after a caller-verified preceding state.

    Without expected_previous_sha256 an existing destination is never changed.
    A checksum establishes integrity, not compatibility: collector.load_state_dict
    must also validate model/data/runtime provenance before the next model call.
    """
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be an object")
    digest = canonical_hash(payload)
    serialized = json.dumps({"schema_version": 1, "payload": payload, "payload_sha256": digest}, sort_keys=True, allow_nan=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if path.exists():
            _, previous = read_checkpoint(path)
            if expected_previous_sha256 is None or previous != expected_previous_sha256:
                raise ValueError("checkpoint already exists or changed; reconcile before writing")
        elif expected_previous_sha256 is not None:
            raise ValueError("expected previous checkpoint is missing")
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=path.name + ".tmp-", delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(serialized + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    return digest
