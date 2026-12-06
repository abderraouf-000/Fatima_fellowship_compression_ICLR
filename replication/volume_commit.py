"""A synchronous durability barrier for SDK-free evaluation subprocesses.

The Modal function owns the volume handle. Children use only the Python standard
library and a private local Unix socket; no SDK, credentials or network service
is injected into the scientific Python environment. An acknowledgement is sent
only after the parent's commit callback succeeds.
"""
import json
import os
from pathlib import Path
import secrets
import socket
import tempfile
import threading
import uuid


SOCKET_ENV = 'QWEN_VOLUME_COMMIT_SOCKET'
TOKEN_ENV = 'QWEN_VOLUME_COMMIT_TOKEN'
COMMIT_TIMEOUT_SECONDS = 300
MAX_MESSAGE_BYTES = 2048


def _receive(connection):
    data = bytearray()
    while not data.endswith(b'\n'):
        piece = connection.recv(1)
        if not piece:
            raise ConnectionError('Volume commit connection closed before acknowledgement')
        data.extend(piece)
        if len(data) > MAX_MESSAGE_BYTES:
            raise ValueError('Volume commit message exceeds bound')
    return json.loads(data)


def _send(connection, value):
    connection.sendall(json.dumps(value, separators=(',', ':')).encode()+b'\n')


def commit_volume(timeout=COMMIT_TIMEOUT_SECONDS):
    """Fail closed if the parent barrier is absent, unavailable or unsuccessful."""
    path, token = os.environ.get(SOCKET_ENV), os.environ.get(TOKEN_ENV)
    if not path or not token:
        raise RuntimeError('Parent volume commit bridge is not configured')
    request_id = uuid.uuid4().hex
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(path)
        _send(connection, {'operation': 'commit', 'token': token, 'id': request_id})
        response = _receive(connection)
    if response != {'id': request_id, 'status': 'committed'}:
        raise RuntimeError('Parent volume commit failed: '+str(response.get('error', 'invalid acknowledgement')))


class VolumeCommitBridge:
    def __init__(self, commit):
        if not callable(commit):
            raise TypeError('Volume commit callback is required')
        self._callback = commit
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._directory = tempfile.TemporaryDirectory(prefix='qwen-volume-', dir='/tmp')
        self.path = str(Path(self._directory.name)/'commit.sock')
        self.token = secrets.token_hex(32)
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._socket.bind(self.path)
        os.chmod(self.path, 0o600)
        self._socket.listen(8)
        self._socket.settimeout(0.2)
        self._thread = threading.Thread(target=self._serve, name='volume-commit', daemon=True)
        self._thread.start()

    @property
    def environment(self):
        return {SOCKET_ENV: self.path, TOKEN_ENV: self.token}

    def commit(self):
        # Serialize request, periodic and final commits against one volume handle.
        with self._lock:
            self._callback()

    def _serve(self):
        while not self._stop.is_set():
            try:
                connection, _ = self._socket.accept()
            except socket.timeout:
                continue
            except OSError:
                if self._stop.is_set():
                    return
                raise
            with connection:
                connection.settimeout(COMMIT_TIMEOUT_SECONDS)
                request = {}
                try:
                    request = _receive(connection)
                    if (not isinstance(request, dict) or set(request) != {'operation', 'token', 'id'}
                            or request['operation'] != 'commit'
                            or not secrets.compare_digest(str(request['token']), self.token)
                            or not isinstance(request['id'], str) or len(request['id']) != 32):
                        raise ValueError('Invalid volume commit request')
                    self.commit()
                    _send(connection, {'id': request['id'], 'status': 'committed'})
                except Exception as error:
                    # Do not expose arbitrary exception text or credentials to children.
                    try:
                        _send(connection, {'id': request.get('id') if isinstance(request, dict) else None,
                                           'status': 'failed', 'error': type(error).__name__})
                    except OSError:
                        pass

    def close(self):
        self._stop.set()
        self._socket.close()
        self._thread.join(timeout=1)
        self._directory.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


if __name__ == '__main__':
    import argparse
    import importlib.util
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true', required=True)
    parser.parse_args()
    commit_volume()
    print('QWEN_VOLUME_COMMIT_BRIDGE_READY='+json.dumps({
        'committed': True, 'child_modal_available': importlib.util.find_spec('modal') is not None,
    }), flush=True)
