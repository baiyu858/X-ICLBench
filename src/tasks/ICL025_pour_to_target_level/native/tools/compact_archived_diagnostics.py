"""Losslessly compress large text traces in superseded ICL025 collections."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil


def digest(stream):
    return hashlib.file_digest(stream, 'sha256').digest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-older-trajectories', action='store_true')
    parser.add_argument('--failed-attempts', choices=('clean', 'hard'))
    args = parser.parse_args()
    os.nice(12)
    root = Path(__file__).resolve().parents[1]
    archive = root / 'prior_collection'
    patterns = ['*/attempts/*/trajectory.jsonl', '*/attempts/*/curobo_scene_snapshots.jsonl']
    if args.include_older_trajectories:
        patterns.append('*/episodes/*/trajectory.jsonl')
    if args.failed_attempts:
        failures = root / f'{args.failed_attempts}_collection' / 'history.json'
        rows = json.loads(failures.read_text()).values() if failures.is_file() else ()
        directories = [Path(item['attempt']) for entries in rows for item in entries
                       if item['exit'] or item.get('audit_error')]
        paths = [path for folder in directories if folder.is_relative_to(failures.parent / 'attempts')
                 for path in folder.glob('*.jsonl')]
    else:
        paths = (path for pattern in patterns for path in archive.glob(pattern))
    saved = 0
    for path in paths:
        if path.is_symlink() or path.stat().st_size < 1024**2:
            continue
        if 'episodes' in path.parts and 'pre_native_overhead_outline_20261201' in path.parts:
            continue
        target = path.with_suffix(path.suffix + '.gz')
        staging = target.with_suffix('.gz.tmp')
        if not target.exists():
            with path.open('rb') as source, gzip.open(staging, 'wb', compresslevel=4) as output:
                shutil.copyfileobj(source, output, 1024**2)
        else:
            staging = target
        with path.open('rb') as source, gzip.open(staging, 'rb') as restored:
            if digest(source) != digest(restored):
                raise RuntimeError(f'Lossless compression check failed: {path}')
        if staging != target:
            staging.replace(target)
        saved += path.stat().st_size - target.stat().st_size
        path.unlink()
    print(f'Archived diagnostic traces retained in gzip format. Freed {saved / 1024**2:.0f} MiB.')
