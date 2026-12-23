"""Execute only the explicitly approved, fully backed-up idle cache cleanup list."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shlex
import time
from publish_episode import SSH, HOST, run_transport

B = Path(__file__).resolve().parents[1]


def references(roots):
    result = []
    for process in Path('/proc').iterdir():
        if not process.name.isdigit():
            continue
        try:
            entries = [process / 'cwd', *(process / 'fd').iterdir()]
            for entry in entries:
                try:
                    target = os.readlink(entry)
                except OSError:
                    continue
                if any(target == str(root) or target.startswith(str(root) + '/') for root in roots):
                    result.append({'pid': int(process.name), 'reference': str(entry), 'target': target})
            try:
                mapped = (process / 'maps').read_text()
                for root in roots:
                    if str(root) + '/' in mapped:
                        result.append({'pid': int(process.name), 'mapped_root': str(root)})
            except OSError:
                pass
        except (OSError, ProcessLookupError):
            continue
    return result


def main(authorization):
    assert authorization.strip(), 'Record explicit user authorization before running'
    spec_path = B / 'reports/idle_other_cache_candidate_20261121.json'
    spec_raw = spec_path.read_bytes()
    spec = json.loads(spec_raw)
    proof = json.loads((B / 'reports/idle_other_cache_review_backup_20261121.json').read_text())
    assert hashlib.sha256(spec_raw).hexdigest() == proof['source_specification_sha256']
    assert proof['full_tar_content_sha256_verified'] and proof['post_publish_full_sha256']
    roots = [Path(path) for path in spec['roots']]
    assert roots == [Path('/root/autodl-tmp/ljx-f/fs_mirror/official/ICL011_plug_in_charger/runtime/cache'),
                     Path('/root/autodl-tmp/ljx-f/fs_mirror/official/ICL012_insert_tubes/runtime/archives')]
    assert all(root.is_dir() and not root.is_symlink() for root in roots)
    current = {str(path) for root in roots for path in root.rglob('*') if path.is_file()}
    assert current == set(spec['files']), 'The reviewed candidate inventory changed'
    assert not any(path.is_symlink() for root in roots for path in root.rglob('*'))
    assert not references(roots), 'An active process now references the reviewed paths'
    verifier = '''import pathlib,hashlib,json,sys
x=json.load(sys.stdin);p=pathlib.Path(x['path']);assert p.is_file() and not p.is_symlink()
h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
assert p.stat().st_size==x['bytes'] and h.hexdigest()==x['sha256']
print(json.dumps({'unchanged_NAS_backup_SHA256_verified':True}))
'''
    response = run_transport(SSH + [HOST, 'python3 -c ' + shlex.quote(verifier)],
                             input=json.dumps({'path': proof['nas_path'], 'bytes': proof['bytes'],
                                               'sha256': proof['sha256']}), timeout=600)
    assert response.returncode == 0, response.stderr[-1000:]
    for name, meta in spec['files'].items():
        path = Path(name)
        stat = path.stat()
        assert stat.st_size == meta['bytes'] and stat.st_dev == meta['device'] and stat.st_ino == meta['inode']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['sha256'], name
    assert not references(roots)
    before = os.statvfs(roots[0])
    before_free = before.f_bavail * before.f_frsize
    for name in spec['files']:
        Path(name).unlink()
    for root in roots:
        for directory in sorted((p for p in root.rglob('*') if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            directory.rmdir()
    after = os.statvfs(roots[0])
    report = {'time': time.time(), 'explicit_user_authorization': authorization,
              'roots': spec['roots'], 'removed_file_count': len(spec['files']),
              'NAS_backup': proof['nas_path'], 'NAS_backup_sha256': proof['sha256'],
              'NAS_backup_reverified_before_cleanup': True,
              'all_source_files_reverified_before_cleanup': True,
              'active_process_reference_check_passed': True,
              'releasable_unique_allocated_bytes': proof['releasable_unique_allocated_bytes'],
              'observed_volume_free_delta_bytes': after.f_bavail * after.f_frsize - before_free,
              'volume_delta_may_include_other_running_tasks': True,
              'assets_and_formal_deliveries_untouched': True, 'cleanup_completed': True}
    (B / 'reports/authorized_idle_cache_cleanup_20261121.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--explicit-user-authorization', required=True)
    main(parser.parse_args().explicit_user_authorization)
