"""Deduplicate identical generated texture payloads across ICL025 cache slots."""
import hashlib
import os
from pathlib import Path


def stable_digest(path):
    before = path.stat()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').digest()
    after = path.stat()
    identity_before = before.st_ino, before.st_size, before.st_mtime_ns
    identity_after = after.st_ino, after.st_size, after.st_mtime_ns
    if identity_before == identity_after:
        return digest, after
    return None, after


if __name__ == '__main__':
    os.nice(15)
    cache = Path(__file__).resolve().parents[1] / 'cache'
    entries = {}
    for slot in cache.glob('batch_gpu*'):
        folder = slot / 'xdg' / 'ov' / 'texturecache'
        for path in folder.glob('*.ovtex.*'):
            if path.is_file() and not path.is_symlink() and path.suffix[1:].isdigit():
                if path.stat().st_size >= 1024**2:
                    entries.setdefault(path.name, []).append(path)
    released = 0
    for candidates in entries.values():
        if len(candidates) < 2:
            continue
        verified = {}
        for path in sorted(candidates):
            try:
                digest, before = stable_digest(path)
                if digest is None:
                    continue
                original = verified.setdefault((digest, before.st_size), path)
                if original == path or original.samefile(path):
                    continue
                if path.stat().st_mtime_ns != before.st_mtime_ns:
                    continue
                staging = path.with_name(path.name + '.dedup.tmp')
                try:
                    os.link(original, staging)
                    staging.replace(path)
                finally:
                    staging.unlink(missing_ok=True)
                if before.st_nlink == 1:
                    released += before.st_size
            except FileNotFoundError:
                continue
    print(f'Linked identical texture payloads and released {released / 2**30:.2f} GiB.')
