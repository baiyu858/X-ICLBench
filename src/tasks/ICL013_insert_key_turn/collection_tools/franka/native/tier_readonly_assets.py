"""Move only this task's verified immutable assets; count unique released inodes."""
import os,json,time,uuid,hashlib,shutil
from pathlib import Path
T=Path(__file__).resolve().parents[1];F=Path('/root/autodl-fs/ljx-f/official/ICL013_insert_key_turn/shared_readonly');F.mkdir(exist_ok=True)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*2**20),b''):h.update(b)
 return h.hexdigest()
def free(p):
 s=os.statvfs(p);return dict(available_bytes=s.f_bavail*s.f_frsize,free_inodes=s.f_favail)
def opened():
 out=set()
 for p in Path('/proc').glob('[0-9]*'):
  try:fds=list((p/'fd').iterdir())
  except (OSError,ProcessLookupError):continue
  for f in fds:
   try:s=f.stat();out.add((s.st_dev,s.st_ino))
   except (OSError,ProcessLookupError):pass
 return out
manifest=json.load(open(T/'reports/base_asset_migration.json'))['files']+json.load(open(T/'reports/hard_asset_audit.json'))['resolved'];sources={r['destination']:r.get('local_verified_source',r['source']) for r in manifest};known={};report=dict(started_at=time.time(),before={'data':free(T),'fs':free(F)},groups=[])
assert free(F)['free_inodes']>5000 and free(F)['available_bytes']>2*2**30
for name in ['Assets','hard']:
 old=T/'assets/shared'/name
 if old.is_symlink():raise RuntimeError('Asset group already tiered: '+str(old))
 dst=F/name;stage=F/(name+'.incoming_'+uuid.uuid4().hex);stage.mkdir();rows=[];inodes={};openfds=opened()
 for base,dirs,files in os.walk(old,followlinks=False):
  rel=Path(base).relative_to(old);(stage/rel).mkdir(parents=True,exist_ok=True)
  for n in dirs[:]:
   p=Path(base)/n
   if p.is_symlink():(stage/rel/n).symlink_to(os.readlink(p),target_is_directory=True);dirs.remove(n)
  for n in files:
   p=Path(base)/n;dest=stage/rel/n
   if p.is_symlink():dest.symlink_to(os.readlink(p));continue
   s=p.stat();key=(s.st_dev,s.st_ino)
   if key in openfds:raise RuntimeError('Verified asset is open; refusing relocation: '+str(p))
   h=digest(p);candidate=Path(sources.get(str(p),'__missing__'))
   if h in known:os.link(known[h],dest);method='FS_content_dedup'
   elif candidate.is_file() and candidate.stat().st_dev==F.stat().st_dev and digest(candidate)==h:os.link(candidate,dest);method='FS_verified_existing_hardlink'
   else:shutil.copyfile(p,dest);method='verified_copy_to_FS'
   assert digest(dest)==h;known[h]=dest;inodes[key]={'bytes':s.st_size,'link_count':s.st_nlink};rows.append(dict(relative=str(dest.relative_to(stage)),sha256=h,bytes=s.st_size,method=method))
 # Verify every source identity and every destination before switching the directory entry.
 for r in rows:assert digest(old/r['relative'])==r['sha256'] and digest(stage/r['relative'])==r['sha256']
 if dst.exists():raise FileExistsError(dst)
 os.rename(stage,dst)
 known={h:Path(str(p).replace(str(stage),str(dst),1)) for h,p in known.items()}
 backup=old.with_name('.'+name+'.relocated_'+uuid.uuid4().hex);os.rename(old,backup);old.symlink_to(dst,target_is_directory=True)
 openfds=opened()
 for p in backup.rglob('*'):
  if p.is_file() and not p.is_symlink():
   s=p.stat()
   if (s.st_dev,s.st_ino) in openfds:raise RuntimeError('Asset acquired an active reference; retain relocation backup '+str(backup))
 for r in rows:assert digest(old/r['relative'])==r['sha256']
 group=dict(group=name,old_path=str(old),new_realpath=str(dst),files=rows,unique_old_inodes=len(inodes),unique_old_bytes=sum(r['bytes'] for r in inodes.values()),estimated_releasable_unique_bytes=sum(r['bytes'] for r in inodes.values() if r['link_count']==1),shared_old_inodes=sum(r['link_count']>1 for r in inodes.values()),before_cleanup={'data':free(T),'fs':free(F)},cleanup_whitelist=str(backup),all_sha256_verified=True)
 report['groups'].append(group);(T/'reports/readonly_asset_tiering.json').write_text(json.dumps(report,indent=2))
 shutil.rmtree(backup);group['after_cleanup']={'data':free(T),'fs':free(F)}
report['after']={'data':free(T),'fs':free(F)};report['actual_data_free_delta_bytes']=report['after']['data']['available_bytes']-report['before']['data']['available_bytes'];report['completed_at']=time.time();report['complete']=True
(T/'reports/readonly_asset_tiering.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='groups'},indent=2))
