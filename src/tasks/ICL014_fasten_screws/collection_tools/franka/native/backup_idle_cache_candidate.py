"""Prepare a NAS-verified backup for review; never clean the source files."""
from pathlib import Path
import gzip
import hashlib
import io
import json
import os
import shlex
import subprocess
import tarfile
import time
from publish_episode import SSH, HOST, ROOT, run_transport
from publish_shared_asset_bundle import HashWriter

B = Path(__file__).resolve().parents[1]


def main():
    spec_path = B / 'reports/idle_other_cache_candidate_20261121.json'
    spec_raw = spec_path.read_bytes()
    spec = json.loads(spec_raw)
    assert not spec['process_references'] and not spec['process_mappings']
    assert spec['source_cleanup_authorized'] is False
    assert not spec['symlinks'] and not spec['ICL014_direct_asset_reference_overlap']
    roots = [Path(p) for p in spec['roots']]
    aliases = spec['aliases']
    files = {}
    for path, meta in spec['files'].items():
        source = Path(path)
        index = next(i for i, root in enumerate(roots) if source.is_relative_to(root))
        files[aliases[index] + '/' + str(source.relative_to(roots[index]))] = dict(meta, source=path)
    payload = json.dumps({'files': files, 'source_cleanup_authorized': False}, sort_keys=True).encode()
    identity = hashlib.sha256(payload).hexdigest()
    filename = 'review_idle_other_cache_' + identity + '.tar.gz'
    stage = ROOT + '/.' + filename + '.incoming'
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
    output = B / 'runtime/tmp/review_backup_stdout.json'
    error = B / 'runtime/tmp/review_backup_stderr.txt'
    with output.open('wb') as stdout, error.open('wb') as stderr:
        env = os.environ.copy()
        env.pop('LD_LIBRARY_PATH', None)
        command = SSH + [HOST, 'python3 -c ' + shlex.quote(receiver) + ' ' + shlex.quote(stage) + ' ' + shlex.quote(ROOT)]
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, env=env)
        writer = HashWriter(process.stdin)
        inode_names = {}
        try:
            with gzip.GzipFile(fileobj=writer, mode='wb', compresslevel=3, mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode='w|') as archive:
                    for relative, meta in sorted(files.items()):
                        path = Path(meta['source'])
                        stat = path.stat()
                        assert (stat.st_dev, stat.st_ino, stat.st_size) == (meta['device'], meta['inode'], meta['bytes'])
                        info = tarfile.TarInfo(relative)
                        info.mode, info.mtime = 0o644, int(stat.st_mtime)
                        key = (stat.st_dev, stat.st_ino)
                        if key in inode_names:
                            info.type, info.linkname = tarfile.LNKTYPE, inode_names[key]
                            archive.addfile(info)
                        else:
                            inode_names[key] = relative
                            info.size = stat.st_size
                            with path.open('rb') as source:
                                archive.addfile(info, source)
                    info = tarfile.TarInfo('REVIEW_MANIFEST.json')
                    info.size, info.mode = len(payload), 0o644
                    archive.addfile(info, io.BytesIO(payload))
            process.stdin.close()
            assert process.wait(timeout=1200) == 0, error.read_text()[-1000:]
        except BaseException:
            process.terminate()
            raise
    expected = {'bytes': writer.size, 'sha256': writer.sha.hexdigest()}
    assert json.loads(output.read_text()) == expected
    verifier = '''import pathlib,json,sys,hashlib,tarfile,os
x=json.load(sys.stdin);root=pathlib.Path(x['root']);stage=root/x['stage'];final=root/x['final']
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
assert stage.stat().st_size==x['bytes'] and sha(stage)==x['sha256']
actual={};manifest=None
with tarfile.open(stage,mode='r|gz') as t:
 for m in t:
  assert not m.name.startswith('/') and '..' not in m.name.split('/')
  if m.name=='REVIEW_MANIFEST.json':manifest=json.load(t.extractfile(m));continue
  if m.islnk():assert m.linkname in actual;actual[m.name]=actual[m.linkname];continue
  assert m.isfile();h=hashlib.sha256();n=0;f=t.extractfile(m)
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b);n+=len(b)
  actual[m.name]={'sha256':h.hexdigest(),'bytes':n}
assert manifest and set(actual)==set(manifest['files'])
for name,meta in manifest['files'].items():assert actual[name]=={'sha256':meta['sha256'],'bytes':meta['bytes']}
assert not final.exists();os.link(stage,final);stage.unlink();assert sha(final)==x['sha256']
fd=os.open(root,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
print(json.dumps({'nas_path':str(final),'bytes':x['bytes'],'sha256':x['sha256'],'files':len(actual),'full_tar_content_sha256_verified':True,'post_publish_full_sha256':True}))
'''
    response = run_transport(SSH + [HOST, 'python3 -c ' + shlex.quote(verifier)],
                             input=json.dumps(dict(root=ROOT, stage=Path(stage).name, final=filename, **expected)), timeout=1200)
    assert response.returncode == 0, response.stderr[-2000:]
    receipt = json.loads(response.stdout)
    receipt.update(time=time.time(), source_specification=str(spec_path),
                   source_specification_sha256=hashlib.sha256(spec_raw).hexdigest(),
                   source_cleanup_authorized=False, source_cleanup_performed=False,
                   releasable_upper_bound_allocated_bytes=spec['unique_allocated_bytes'],
                   releasable_unique_allocated_bytes=spec['releasable_unique_allocated_bytes'])
    (B / 'reports/idle_other_cache_review_backup_20261121.json').write_text(json.dumps(receipt, indent=2))
    output.unlink()
    error.unlink()
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
