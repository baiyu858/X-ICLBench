"""Capacity guards and atomic metadata writes for the collection pilot."""
import errno
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import uuid

GIB = 1024**3


def existing_parent(path):
    path = Path(path).resolve()
    while not path.exists():
        path = path.parent
    return path


def require_space(path, minimum_gib):
    volume = existing_parent(path)
    free = shutil.disk_usage(volume).free
    if free < minimum_gib * GIB:
        raise OSError(errno.ENOSPC,
            f'Output filesystem has {free/GIB:.2f} GiB free; at least {minimum_gib:.2f} GiB required. '
            f'Choose --out on another filesystem: {path}')
    return free


def atomic_write(path, value):
    """A failed write must never truncate the previous valid report."""
    path = Path(path)
    content = json.dumps(value, ensure_ascii=False, indent=2) + '\n'
    temporary = None
    try:
        fd, temporary = tempfile.mkstemp(prefix='.'+path.name+'.', suffix='.tmp', dir=path.parent)
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            try: Path(temporary).unlink(missing_ok=True)
            except OSError: pass


def save_report(path, report, emergency_dir):
    """Keep the real failure visible even if its output volume is full."""
    try:
        atomic_write(path, report)
        return True
    except OSError as exc:
        print(f'[REPORT WRITE FAILED] {path}: {exc}', file=sys.stderr, flush=True)
        # Do not replace the original error in the report with a cleanup error.
        payload = {**report, 'report_write_error': repr(exc), 'intended_report_path': str(path)}
        try:
            emergency_dir = Path(emergency_dir)
            emergency_dir.mkdir(parents=True, exist_ok=True)
            target = emergency_dir / (Path(path).parent.name+'_'+uuid.uuid4().hex[:12]+'.json')
            atomic_write(target, payload)
            print(f'[EMERGENCY REPORT] {target}', file=sys.stderr, flush=True)
        except OSError as fallback:
            print(f'[EMERGENCY REPORT FAILED] {fallback}', file=sys.stderr, flush=True)
            print(json.dumps(payload, ensure_ascii=False), file=sys.stderr, flush=True)
        return False
