"""Prepare small reproducible archives on the data disk, with per-file checks."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import time

from guard import atomic

TASK = Path(__file__).resolve().parent.parent
REPORTS = TASK / 'reports/render_repair'
STAGING = TASK / 'runtime/final_delivery'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def archive(kind):
    STAGING.mkdir(exist_ok=True)
    target = STAGING / ('shared_assets.tar.gz' if kind == 'assets' else 'task_reproduction.tar.gz')
    assert not target.exists(), target
    members = {}
    if kind == 'assets':
        root = TASK / 'assets/shared'
        manifest = json.loads((root / 'manifest.json').read_text())
        for row in manifest['files']:
            path = root / row['runtime_path']
            assert sha(path) == row['runtime_sha256']
            members['assets/shared/' + row['runtime_path']] = path
        common = (root / 'verified_common').resolve()
        for row in manifest['reused_bundle_files']:
            path = Path(row['path'])
            assert sha(path) == row['sha256']
            members['assets/shared/verified_common/' + str(path.relative_to(common))] = path
        members['assets/shared/manifest.json'] = root / 'manifest.json'
        for name in ('table_textures', 'stand_materials', 'native/Object'):
            for path in (root / name).rglob('*'):
                if path.is_file():
                    assert not path.is_symlink()
                    members[str(path.relative_to(TASK))] = path
    else:
        for name in ('code', 'configs', 'source', 'inputs', 'docs'):
            for base, dirs, files in os.walk(TASK / name, followlinks=False):
                dirs[:] = [d for d in dirs if d != '__pycache__']
                for name in files:
                    path = Path(base) / name
                    if path.suffix not in ('.pyc',):
                        members[str(path.relative_to(TASK))] = path
        for path in (REPORTS).rglob('*'):
            if path.is_file() and path.suffix in ('.json', '.jsonl', '.jpg') and path.name not in ('supervision.jsonl',):
                members[str(path.relative_to(TASK))] = path
        for name in ('asset_size_accounting.json', 'assets_ready.json', 'asset_closure_validation.json',
                     'stand_materials_localized.json', 'source_inventory.json'):
            path = TASK / 'reports' / name
            if path.is_file():
                members['reports/' + name] = path
        members['README.txt'] = TASK / 'README.txt'
    rows = {}
    relocation = {}
    content_targets = {}
    started = time.monotonic()
    with tarfile.open(target, 'w:gz', compresslevel=3) as tar:
        for name, path in sorted(members.items()):
            assert path.is_file()
            before = path.stat()
            digest = sha(path)
            rows[name] = dict(size=before.st_size, sha256=digest)
            relocation[str(path)] = name
            relocation[str(path.resolve())] = name
            info = tar.gettarinfo(str(path.resolve()), arcname=name)
            if digest in content_targets:
                info.type = tarfile.LNKTYPE
                info.linkname = content_targets[digest]
                info.size = 0
                tar.addfile(info)
            else:
                info.type = tarfile.REGTYPE
                info.linkname = ''
                with path.open('rb') as stream:
                    tar.addfile(info, stream)
                content_targets[digest] = name
            after = path.stat()
            assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), str(path)
        metadata = dict(kind=kind, generated_unix=time.time(), files=rows, absolute_path_relocation=relocation,
                        excluded='Isaac installation, task caches, runtime process files, and unneeded native asset directory aliases',
                        runtime_note='Paths in original evidence remain unchanged. Restore under the recorded task root or relocate a working copy using this manifest. Public Franka Python/runtime dependencies remain external.')
        data = json.dumps(metadata, ensure_ascii=False, indent=2).encode()
        info = tarfile.TarInfo('archive_manifest.json')
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    with tarfile.open(target, 'r:gz') as tar:
        assert set(tar.getnames()) == set(rows) | {'archive_manifest.json'}
        for name, row in rows.items():
            stream = tar.extractfile(name)
            digest = hashlib.sha256()
            length = 0
            for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
                length += len(chunk)
                digest.update(chunk)
            assert length == row['size'] and digest.hexdigest() == row['sha256'], name
    report = dict(status='archive_contents_verified', archive=str(target), kind=kind, file_count=len(rows),
                  content_unique_count=len(content_targets), archive_bytes=target.stat().st_size,
                  archive_sha256=sha(target), elapsed_s=time.monotonic() - started, files=rows)
    atomic(REPORTS / ('package_' + kind + '.json'), report)
    print(json.dumps({k: v for k, v in report.items() if k != 'files'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=('assets', 'reproduction'))
    archive(parser.parse_args().kind)
