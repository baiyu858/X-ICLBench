"""Read-only final full-manifest audit on NAS; progress is streamed per episode."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import time

x = json.load(sys.stdin)
root = Path(x['nas_root'])
assert root == Path('/nas/ouziyi/datasets/sim_franka/ICL012_insert_tubes')
backup = root.with_name(root.name + '_bak')
assert not root.is_symlink() and not backup.is_symlink()
expected_names = {'episode%03d' % i for i in range(75)}
for split in ('clean', 'hard'):
    for base in (root, backup):
        assert {p.name for p in (base / split).glob('episode[0-9][0-9][0-9]')} == expected_names
assert len(x['episodes']) == 150


def check_file(item):
    path, expected = item
    initial = path.lstat()
    assert stat.S_ISREG(initial.st_mode) and initial.st_size == expected['size'], str(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as stream:
        before = os.fstat(stream.fileno())
        assert (before.st_ino, before.st_dev) == (initial.st_ino, initial.st_dev)
        sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            sha.update(chunk)
        after = os.fstat(stream.fileno())
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        assert sha.hexdigest() == expected['sha256'], str(path)
    return True


started = time.monotonic()
verified_files, verified_bytes = 0, 0
for number, episode in enumerate(x['episodes'], 1):
    directory = root / episode['output_relpath']
    assert not directory.is_symlink()
    names = set()
    for base, dirs, files in os.walk(directory, followlinks=False):
        for name in dirs:
            assert not (Path(base) / name).is_symlink()
        names.update(str((Path(base) / name).relative_to(directory)) for name in files)
    assert names == set(episode['files']), str(directory)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(check_file, [(directory / name, row) for name, row in episode['files'].items()]))
    verified_files += len(names)
    verified_bytes += episode['total_bytes']
    print(json.dumps(dict(event='episode_reverified', count=number, total=150,
                          episode=episode['output_relpath'], elapsed_s=time.monotonic() - started)), flush=True)
print(json.dumps(dict(status='all_150_NAS_manifests_reverified', count=150, split_counts=dict(clean=75, hard=75),
                      backup_split_counts=dict(clean=75, hard=75), file_count=verified_files,
                      total_bytes=verified_bytes, elapsed_s=time.monotonic() - started,
                      verified_unix=time.time(), source_audit_sha256=x['audit_sha256'])), flush=True)
