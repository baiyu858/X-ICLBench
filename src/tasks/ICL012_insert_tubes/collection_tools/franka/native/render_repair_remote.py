"""Standalone NAS protocol; bounded concurrency hides CIFS metadata latency."""
import concurrent.futures
import ctypes
import fcntl
import hashlib
import json
import os
import pathlib
import re
import stat
import sys
import time

WORKERS = 4
x = json.load(sys.stdin)
root = pathlib.Path(x['root'])
assert root == pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL012_insert_tubes')
assert x.get('split') in ('clean', 'hard') and re.fullmatch(r'episode[0-9]{3}', x.get('name', ''))
for path in (pathlib.Path('/nas/ouziyi/datasets/sim_franka'), root):
    assert not path.is_symlink(), str(path)
if x['mode'] == 'preflight':
    root.mkdir(exist_ok=True)
    assert root.is_dir() and os.access(root, os.W_OK)
    print(json.dumps({'root': str(root), 'writable': True}))
    sys.exit()
split = root / x['split']
final = split / x['name']
incoming = root / '.incoming_direct'
stage = incoming / x['split'] / x['name'] / x['manifest_id']
assert re.fullmatch(r'[0-9a-f]{64}', x['manifest_id'])
assert not any(path.is_symlink() for path in (split, incoming, stage.parent, stage))


def walk_files(directory):
    files, directories = [], []
    def fail(error):
        raise error
    for base, dirs, names in os.walk(directory, followlinks=False, onerror=fail):
        base = pathlib.Path(base)
        directories.append(base)
        for name in dirs:
            assert stat.S_ISDIR((base / name).lstat().st_mode), str(base / name)
        files.extend(base / name for name in sorted(names))
    return files, directories


def hash_file(path):
    initial = path.lstat()
    assert stat.S_ISREG(initial.st_mode), str(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as stream:
        before = os.fstat(stream.fileno())
        assert (before.st_dev, before.st_ino) == (initial.st_dev, initial.st_ino)
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(chunk)
        after = os.fstat(stream.fileno())
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), str(path)
    return path, {'size': before.st_size, 'sha256': digest.hexdigest()}


def tree(directory):
    files, _ = walk_files(directory)
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return {str(path.relative_to(directory)): record for path, record in pool.map(hash_file, files)}


def sync_file(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        assert stat.S_ISREG(os.fstat(fd).st_mode)
        os.fsync(fd)
    finally:
        os.close(fd)


if x['mode'] == 'existing':
    if not final.is_dir():
        print(json.dumps({'exists': False}))
        sys.exit()
    assert not final.is_symlink()
    tick = time.monotonic()
    actual = tree(final)
    assert actual == x['files'], 'Existing NAS delivery differs; retain local payload'
    print(json.dumps({'exists': True, 'destination': str(final), 'file_count': len(actual),
                      'total_bytes': sum(row['size'] for row in actual.values()), 'sha256_verified': True,
                      'inventory_s': time.monotonic() - tick, 'inventory_workers': WORKERS}))
    sys.exit()
if x['mode'] == 'prepare':
    split.mkdir(parents=True, exist_ok=True)
    if final.exists():
        raise FileExistsError('Refusing to overwrite ' + str(final))
    incoming.mkdir(exist_ok=True)
    (incoming / x['split']).mkdir(exist_ok=True)
    (incoming / x['split'] / x['name']).mkdir(exist_ok=True)
    stage.mkdir(exist_ok=True)
    print(json.dumps({'stage': str(stage), 'destination': str(final)}))
    sys.exit()
assert x['mode'] == 'verify'
with (root / '.direct_publish.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if final.exists():
        raise FileExistsError('Refusing to overwrite ' + str(final))
    assert stage.is_dir() and not stage.is_symlink()
    timing = {}
    tick = time.monotonic()
    actual = tree(stage)
    assert actual == x['files'], 'NAS manifest mismatch; staged payload retained'
    timing['stage_inventory_s'] = time.monotonic() - tick
    result = json.loads((stage / 'result.json').read_text())
    assert result.get('accepted') is True and result.get('status') == 'completed'
    tick = time.monotonic()
    files, directories = walk_files(stage)
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(sync_file, files))
    for directory in reversed(directories):
        fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    timing['all_files_and_directories_fsync_s'] = time.monotonic() - tick
    tick = time.monotonic()
    libc = ctypes.CDLL(None, use_errno=True)
    rc = libc.renameat2(-100, os.fsencode(stage), -100, os.fsencode(final), 1)
    if rc:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    fd = os.open(split, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    timing['atomic_publish_and_parent_fsync_s'] = time.monotonic() - tick
    tick = time.monotonic()
    assert tree(final) == x['files'], 'Published NAS recheck mismatch; retain local payload'
    timing['published_inventory_s'] = time.monotonic() - tick
    print(json.dumps({'destination': str(final), 'file_count': len(actual),
                      'total_bytes': sum(row['size'] for row in actual.values()), 'sha256_verified': True,
                      'remote_phase_timing_s': timing, 'inventory_workers': WORKERS}))
