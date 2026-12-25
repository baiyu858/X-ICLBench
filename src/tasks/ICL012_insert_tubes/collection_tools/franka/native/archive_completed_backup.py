import os,json,hashlib,shutil,time
from pathlib import Path
src=Path('/root/autodl-tmp/codex-auth-switch-plan-20261116/backup-163826')
dest=Path('/root/autodl-fs/ljx-f/archives/codex-auth-switch-plan-20261116/backup-163826')
report=Path(__file__).resolve().parent.parent/'reports/backup_relocation.json'
assert not src.is_symlink() and not dest.exists()
# Only the interrupted temporary recompression file created by this task.
for p in src.rglob('*.recompressing'):p.unlink()
def refs():
 found=[]
 for proc in Path('/proc').iterdir():
  if not proc.name.isdigit():continue
  for x in list((proc/'fd').glob('*'))+[proc/'cwd',proc/'exe']:
   try:
    if os.readlink(x).startswith(str(src)):found.append(str(x))
   except OSError:pass
  try:
   if str(src) in (proc/'maps').read_text():found.append(str(proc/'maps'))
  except OSError:pass
 return found
assert not refs()
files=[p for p in src.rglob('*') if p.is_file()];assert all(p.stat().st_nlink==1 and not p.is_symlink() for p in files)
snapshot={str(p.relative_to(src)):(p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_blocks*512) for p in files}
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(8*2**20):h.update(b)
 return h.hexdigest()
def free():
 s=os.statvfs(src.parent);return s.f_bavail*s.f_frsize
before=free();stage=dest.with_name(dest.name+'.verifying');stage.parent.mkdir(parents=True,exist_ok=True);os.chmod(stage.parent,0o700)
shutil.copytree(src,stage,copy_function=shutil.copy2)
checks={}
for key,(size,mtime,blocks) in snapshot.items():
 a=src/key;b=stage/key
 assert (a.stat().st_size,a.stat().st_mtime_ns)==(size,mtime)
 assert b.stat().st_size==size
 sha=digest(a);assert sha==digest(b);checks[key]={'size':size,'sha256':sha}
assert not refs()
os.rename(stage,dest)
# Verified archive published before removal. Recheck every destination hash.
assert all(digest(dest/key)==d['sha256'] for key,d in checks.items())
report.write_text(json.dumps({'status':'verified_before_cleanup','source':str(src),'archive':str(dest),'files':checks,'unique_allocated_bytes':sum(v[2] for v in snapshot.values()),'data_free_before':before},indent=2))
old=src.with_name(src.name+'.verified_relocated');os.rename(src,old);src.symlink_to(dest,target_is_directory=True)
shutil.rmtree(old)
d=json.loads(report.read_text());d.update(status='verified_relocated',data_free_after=free(),time=time.time());report.write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k!='files'}),flush=True)
