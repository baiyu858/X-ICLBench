"""Losslessly pack closed, validated source snapshots to reduce NAS inode/fsync work."""
from pathlib import Path
import hashlib,json,tarfile,shutil

def compact(attempt):
 p=Path(attempt);assert json.loads((p/'validation.json').read_text())['passed'];source=p/'source'
 if not source.is_dir():return
 expected={f.relative_to(source).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in source.rglob('*') if f.is_file()}
 target=p/'source.tar.gz'
 with tarfile.open(target,'w:gz',compresslevel=3) as archive:archive.add(source,arcname='source')
 with tarfile.open(target,'r:gz') as archive:
  got={m.name[len('source/'):]:hashlib.sha256(archive.extractfile(m).read()).hexdigest() for m in archive.getmembers() if m.isfile()}
 assert got==expected
 (p/'source_archive.json').write_text(json.dumps({'file':'source.tar.gz','sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'member_sha256':expected,'decoded_exactly_verified':True},indent=2))
 shutil.rmtree(source)
