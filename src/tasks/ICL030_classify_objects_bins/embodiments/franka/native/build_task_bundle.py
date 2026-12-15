"""Build compact task reproduction archives after the complete delivery audit."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import time

B = Path(__file__).resolve().parents[1]
STAGE = B / 'runtime/delivery_staging'


def storage_guard():
    reservation = json.loads((B / 'reports/final_bundle_reservation.json').read_text())
    budget = reservation['storage'][0]['reserved_bytes']
    assert sum(p.stat().st_size for p in STAGE.iterdir() if p.is_file()) <= budget, 'Bundle reservation exceeded; partial stage retained'
    stat = os.statvfs(B)
    assert stat.f_bavail * stat.f_frsize >= 5 * 2**30, 'Shared storage floor reached; partial stage retained'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def assets_archive():
    # Flatten verified directory aliases and deduplicate identical file content
    # as archive-local hard links, without copying the installed simulator.
    root = B / 'assets/shared'
    expected = {str(Path(row['local']).resolve()): row for row in json.loads((root / 'manifest.json').read_text())['files']}
    seen = {}
    rows = []
    with tarfile.open(STAGE / 'shared_assets.tar.gz', 'w:gz', compresslevel=1) as archive:
        def visit(path, member, ancestors=()):
            storage_guard()
            real = path.resolve(strict=True)
            assert real not in ancestors, 'Asset directory cycle: ' + str(path)
            if path.is_dir():
                info = archive.gettarinfo(str(real), arcname=member)
                archive.addfile(info)
                for child in sorted(path.iterdir()):
                    visit(child, member + '/' + child.name, ancestors + (real,))
                return
            assert path.is_file(), str(path)
            before = real.stat()
            sha = digest(real)
            if str(real) in expected:
                original = expected[str(real)]
                assert sha == original['sha256'] and before.st_size == original['bytes'], 'Verified asset changed: ' + str(real)
            after = real.stat()
            assert (before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (after.st_size, after.st_mtime_ns, after.st_ctime_ns)
            info = archive.gettarinfo(str(real), arcname=member)
            info.type = tarfile.REGTYPE
            info.linkname = ''
            key = (before.st_size, sha)
            first = seen.get(key)
            if first:
                info.type = tarfile.LNKTYPE
                info.linkname = first
                info.size = 0
                archive.addfile(info)
            else:
                seen[key] = member
                with real.open('rb') as stream:
                    archive.addfile(info, stream)
            rows.append({'member': member, 'source_realpath': str(real), 'size': before.st_size,
                         'sha256': sha, 'hardlink_to': first})
        visit(root, 'assets/shared')
    report = {'at': time.time(), 'files': rows, 'file_count': len(rows), 'unique_contents': len(seen),
              'unique_bytes': sum(key[0] for key in seen), 'archive_sha256': digest(STAGE / 'shared_assets.tar.gz'),
              'policy': 'All shared asset aliases dereferenced; identical contents stored once with archive-local hard links; existing simulator installation excluded.'}
    (B / 'reports/final_shared_asset_archive.json').write_text(json.dumps(report, indent=2))


def build():
    audit = json.loads((B / 'reports/final_delivery_audit.json').read_text())
    assert audit['passed'] and audit['counts'] == {'clean': 75, 'hard': 75}
    assert json.loads((B / 'reports/batch_progress.json').read_text())['phase'] == 'all150_completed'
    worker = json.loads((B / 'runtime/worker.json').read_text())
    proc = Path('/proc') / str(worker['pid']) / 'stat'
    assert not proc.exists() or proc.read_text().split()[2] == 'Z' or proc.read_text().split()[21] != worker['start_ticks'], 'Stop the completed resident before freezing the bundle'
    STAGE.mkdir(parents=True, exist_ok=True)
    storage_guard()
    assets_archive()
    for source, target in [('README.md', 'README.txt'), ('reports/source_delivery_mapping.json', 'source_output_mapping.json'),
                           ('reports/final_delivery_audit.json', 'final_delivery_audit.json'),
                           ('docs/ICL030_delivery_retrospective.txt', 'ICL030_delivery_retrospective.txt')]:
        shutil.copy2(B / source, STAGE / target)
    with tarfile.open(STAGE / 'task_reproduction.tar.gz', 'w:gz', compresslevel=1) as archive:
        def select(info):
            storage_guard()
            if '__pycache__' in Path(info.name).parts or info.name.endswith('.pyc'):
                return None
            assert not info.issym(), 'Unexpected reproduction symlink: ' + info.name
            return info
        for name in ['code', 'configs', 'inputs', 'source', 'reports', 'docs', 'logs', 'README.md']:
            archive.add(B / name, arcname=name, filter=select)
    names = ['shared_assets.tar.gz', 'task_reproduction.tar.gz', 'source_output_mapping.json',
             'final_delivery_audit.json', 'README.txt', 'ICL030_delivery_retrospective.txt']
    hashes = {name: {'size': (STAGE / name).stat().st_size, 'sha256': digest(STAGE / name)} for name in names}
    (STAGE / 'SHA256SUMS.json').write_text(json.dumps(hashes, indent=2))
    (STAGE / 'DELIVERY.json').write_text(json.dumps({'task': B.name, 'status': 'complete', 'episodes': 150,
        'counts': audit['counts'], 'at': time.time(), 'files': hashes,
        'schema': 'Franka five-camera synchronized 30 FPS; source layout and authorized pose adaptations retained',
        'archive_assets': 'Extract shared_assets.tar.gz to restore assets/shared, including dependencies reached through verified aliases',
        'runtime_dependencies': 'Existing Isaac Sim 5.1, RoboDojo, cuRobo and shared Franka runtime; see code/launch_resident.py and configs'}, indent=2))
    storage_guard()
    print(json.dumps({'stage': str(STAGE), 'archive_bytes': sum(v['size'] for v in hashes.values()), 'files': hashes}), flush=True)


if __name__ == '__main__':
    build()
