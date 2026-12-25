"""Stream a deduplicated asset bundle to NAS without data-volume staging."""
from pathlib import Path
import gzip
import hashlib
import io
import json
import os
import posixpath
import shlex
import subprocess
import tarfile
import time
from publish_episode import SSH, HOST, ROOT, run_transport

B = Path(__file__).resolve().parents[1]
ASSETS = B / 'assets/shared'


def inventory():
    manifest = json.loads((ASSETS / 'manifest.json').read_text())
    hardware = json.loads((ASSETS / 'hardware_dependencies.json').read_text())
    requests = []
    for section in ('base_files', 'hard_files'):
        for entry in manifest[section]:
            requests.append((Path(entry['task_asset']), entry.get('source_sha256', entry.get('sha256')), entry['bytes']))
    for entry in hardware['http_assets']:
        requests.append((ASSETS / entry['relative'], entry['sha256'], entry['bytes']))
    hardware_root = Path('/autodl-fs/data/kangning/franka_config/robot_assets')
    for entry in hardware['hardware_local_files']:
        path = Path(entry['path'])
        assert path.is_relative_to(hardware_root)
        requests.append((ASSETS / 'Franka' / path.relative_to(hardware_root), entry['sha256'], entry['bytes']))
    for root in (ASSETS / 'localized_hardware', ASSETS / 'localized_overrides'):
        for path in root.rglob('*'):
            if path.is_file():
                requests.append((path, None, path.stat().st_size))
    requests.extend((path, None, path.stat().st_size) for path in ASSETS.glob('*.json'))
    catalog, blobs = {}, {}
    for path, expected, size in requests:
        assert path.is_relative_to(B / 'assets') and path.is_file()
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        assert len(raw) == size and (expected is None or digest == expected), str(path)
        relative = str(path.relative_to(B))
        entry = {'sha256': digest, 'bytes': size, 'blob': 'assets/blobs/' + digest}
        if relative in catalog:
            assert catalog[relative] == entry
        catalog[relative] = entry
        blobs.setdefault(digest, path)
    unique_bytes = sum(path.stat().st_size for path in blobs.values())
    assert unique_bytes < 2**30, 'Report an expanded asset bundle before publication'
    return catalog, blobs, unique_bytes


class HashWriter:
    def __init__(self, stream):
        self.stream, self.sha, self.size = stream, hashlib.sha256(), 0

    def write(self, raw):
        self.sha.update(raw)
        self.size += len(raw)
        return self.stream.write(raw)

    def flush(self):
        return self.stream.flush()


def main():
    catalog, blobs, unique_bytes = inventory()
    raw_catalog = json.dumps({'files': catalog, 'unique_content_bytes': unique_bytes,
                              'source_entries_verified': True, 'all_symlinks_internal': True},
                             sort_keys=True, indent=2).encode()
    identity = hashlib.sha256(raw_catalog).hexdigest()
    incoming = ROOT + '/.incoming_shared_assets_' + identity
    receiver = '''import pathlib,sys,hashlib,os,json
p=pathlib.Path(sys.argv[1]);assert p.parent==pathlib.Path(sys.argv[2]) and not p.exists()
h=hashlib.sha256();n=0
with p.open('xb') as f:
 while True:
  b=sys.stdin.buffer.read(8*1024**2)
  if not b:break
  f.write(b);h.update(b);n+=len(b)
 f.flush();os.fsync(f.fileno())
print(json.dumps({'bytes':n,'sha256':h.hexdigest()}))
'''
    scratch = B / 'runtime/tmp'
    scratch.mkdir(exist_ok=True)
    stdout_path = scratch / ('asset_stream_' + identity + '.json')
    stderr_path = scratch / ('asset_stream_' + identity + '.stderr')
    with stdout_path.open('wb') as stdout, stderr_path.open('wb') as stderr:
        command = SSH + [HOST, 'python3 -c ' + shlex.quote(receiver) + ' ' + shlex.quote(incoming) + ' ' + shlex.quote(ROOT)]
        env = os.environ.copy()
        env.pop('LD_LIBRARY_PATH', None)
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr,
                                   start_new_session=True, env=env)
        writer = HashWriter(process.stdin)
        try:
            with gzip.GzipFile(fileobj=writer, mode='wb', compresslevel=3, mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode='w|') as archive:
                    for digest, path in sorted(blobs.items()):
                        info = tarfile.TarInfo('assets/blobs/' + digest)
                        info.size, info.mode, info.mtime = path.stat().st_size, 0o644, 0
                        with path.open('rb') as source:
                            archive.addfile(info, source)
                    for relative, entry in sorted(catalog.items()):
                        info = tarfile.TarInfo(relative)
                        info.type, info.mode, info.mtime = tarfile.SYMTYPE, 0o777, 0
                        info.linkname = posixpath.relpath(entry['blob'], posixpath.dirname(relative))
                        archive.addfile(info)
                    info = tarfile.TarInfo('assets/ASSET_CATALOG.json')
                    info.size, info.mode, info.mtime = len(raw_catalog), 0o644, 0
                    archive.addfile(info, io.BytesIO(raw_catalog))
            process.stdin.close()
            assert process.wait(timeout=1200) == 0, stderr_path.read_text()[-2000:]
        except BaseException:
            process.terminate()
            raise
    received = json.loads(stdout_path.read_text())
    expected = {'bytes': writer.size, 'sha256': writer.sha.hexdigest()}
    assert received == expected
    verifier = '''import pathlib,hashlib,sys,os,json,tarfile,posixpath
x=json.load(sys.stdin);root=pathlib.Path(x['root']);incoming=root/x['incoming'];final=root/'shared_assets.tar.gz'
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
assert incoming.stat().st_size==x['bytes'] and digest(incoming)==x['sha256']
members=[];blobs={};catalog=None
with tarfile.open(incoming,mode='r|gz') as t:
 for m in t:
  members.append(m)
  assert m.name.startswith('assets/') and not m.name.startswith('/') and '..' not in m.name.split('/')
  if m.isfile() and m.name.startswith('assets/blobs/'):
   h=hashlib.sha256();n=0;blob=t.extractfile(m)
   for b in iter(lambda:blob.read(8*1024**2),b''):h.update(b);n+=len(b)
   assert h.hexdigest()==pathlib.Path(m.name).name
   blobs[m.name]={'sha256':h.hexdigest(),'bytes':n}
  elif m.name=='assets/ASSET_CATALOG.json':catalog=json.load(t.extractfile(m))
 names={m.name for m in members};assert catalog is not None
 for m in members:
  if m.issym():assert posixpath.normpath(posixpath.join(posixpath.dirname(m.name),m.linkname)) in names
 for rel,v in catalog['files'].items():assert blobs[v['blob']]=={'bytes':v['bytes'],'sha256':v['sha256']}
 if final.exists():assert digest(final)==x['sha256'];incoming.unlink()
 else:os.link(incoming,final);incoming.unlink()
assert digest(final)==x['sha256']
fd=os.open(root,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
print(json.dumps({'file':'shared_assets.tar.gz','bytes':x['bytes'],'sha256':x['sha256'],'tar_members':len(members),'asset_paths':len(catalog['files']),'all_internal_links_and_blob_SHA256_verified':True,'post_publish_full_sha256':True}))
'''
    response = run_transport(SSH + [HOST, 'python3 -c ' + shlex.quote(verifier)],
                             input=json.dumps(dict(root=ROOT, incoming=Path(incoming).name, **expected)), timeout=1200)
    assert response.returncode == 0, response.stderr[-2000:]
    proof = json.loads(response.stdout)
    proof.update(created=time.time(), streamed_without_local_archive=True,
                 unique_content_bytes=unique_bytes, catalog_sha256=identity)
    (B / 'reports/shared_asset_archive.json').write_text(json.dumps(proof, indent=2))
    (B / 'reports/shared_asset_catalog.json').write_bytes(raw_catalog)
    stdout_path.unlink()
    stderr_path.unlink()
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
