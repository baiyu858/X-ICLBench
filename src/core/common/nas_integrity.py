"""Sequential NAS Parquet writes with expected-byte hashes and verified publication.

Only this collection's frozen runtime imports this module. No local dataset spool.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import hashlib
import io
import json
import os
from pathlib import Path
import time

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb', buffering=4 * 1024 * 1024) as stream:
        if hasattr(os, 'posix_fadvise'):
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        for block in iter(lambda : stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)

class VerifiedNasFile(io.RawIOBase):
    """Accept only sequential complete writes; publish after fsync and full re-read."""

    def __init__(self, path):
        super().__init__()
        self.path = Path(path)
        self.temporary = self.path.with_name(self.path.name + '.part')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raise FileExistsError(self.path)
        self._stream = self.temporary.open('xb', buffering=4 * 1024 * 1024)
        self._hash = hashlib.sha256()
        self._size = 0
        self.committed = False

    def writable(self):
        return True

    def seekable(self):
        return False

    def tell(self):
        return self._size

    def write(self, data):
        if self.closed or self.committed:
            raise ValueError('Write after close/commit')
        view = memoryview(bytes(data))
        offset = 0
        while offset < len(view):
            count = self._stream.write(view[offset:])
            if count is None or count <= 0:
                raise OSError('NAS write made no progress')
            self._hash.update(view[offset:offset + count])
            self._size += count
            offset += count
        return offset

    def flush(self):
        if hasattr(self, '_stream') and (not self._stream.closed):
            self._stream.flush()

    def finish(self):
        if self.committed:
            return
        self._stream.flush()
        os.fsync(self._stream.fileno())
        self._stream.close()
        expected = self._hash.hexdigest()
        actual = sha256_file(self.temporary)
        if self.temporary.stat().st_size != self._size or actual != expected:
            raise OSError(f'NAS byte readback mismatch: {self.temporary}')
        os.replace(self.temporary, self.path)
        if self.path.stat().st_size != self._size or sha256_file(self.path) != expected:
            raise OSError(f'NAS post-rename readback mismatch: {self.path}')
        atomic_json(self.path.with_name(self.path.name + '.integrity.json'), dict(passed=True, bytes=self._size, expected_sha256=expected, readback_sha256=actual, fsync=True, verified_at=time.time(), writer='python_buffered_sequential_verified_nas_v2_immutable_bytes'))
        self.committed = True

    def close(self):
        if not self.closed:
            if hasattr(self, '_stream') and (not self._stream.closed):
                self._stream.close()
            super().close()

def write_verified_table(table, path, **kwargs):
    import pyarrow.parquet as pq
    sink = VerifiedNasFile(path)
    try:
        pq.write_table(table, sink, **kwargs)
        sink.finish()
    finally:
        sink.close()
