import json,hashlib,os,shutil,time,collections
from pathlib import Path
B=Path(__file__).resolve().parents[1];src=B/'assets/shared';dest=Path('/root/autodl-fs/ljx-f/official/ICL030_classify_objects_bins/readonly_shared_assets');assert not dest.exists();assert not src.is_symlink();assert not (B/'reports/resource_reservation.json').exists()
files={};links={};inode_refs=collections.Counter()
for p in src.rglob('*'):
 if p.is_symlink():links[str(p.relative_to(src))]=os.readlink(p);continue
 if p.is_file():
  st=p.stat();inode_refs[(st.st_dev,st.st_ino)]+=1;files[str(p.relative_to(src))]={'bytes':st.st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'device':st.st_dev,'inode':st.st_ino,'nlink':st.st_nlink,'allocated_bytes':st.st_blocks*512}
# Snapshot descriptor references before copying; never follow or change other task symlinks.
opened=set()
for proc in Path('/proc').glob('[0-9]*'):
 try:
  for fd in (proc/'fd').iterdir():
   try:st=fd.stat();opened.add((st.st_dev,st.st_ino))
   except (FileNotFoundError,ProcessLookupError):pass
 except (FileNotFoundError,ProcessLookupError,PermissionError):continue
assert not any((r['device'],r['inode']) in opened for r in files.values())
shutil.copytree(src,dest,symlinks=True)
for rel,r in files.items():
 p=dest/rel;assert p.stat().st_size==r['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],rel
for rel,target in links.items():assert (dest/rel).is_symlink() and os.readlink(dest/rel)==target
retired=B/'assets/shared_data_verified_retired';src.rename(retired);src.symlink_to(dest,target_is_directory=True)
for rel,r in files.items():assert hashlib.sha256((src/rel).read_bytes()).hexdigest()==r['sha256']
receipt={'time':time.time(),'source':str(retired),'destination':str(dest),'runtime_entry':str(src),'files':files,'directory_links':links,'logical_regular_bytes':sum(r['bytes'] for r in files.values()),'unique_inodes':len(inode_refs),'expected_reclaimed_allocated_bytes':sum({(r['device'],r['inode']):r['allocated_bytes'] for r in files.values() if r['nlink']==inode_refs[(r['device'],r['inode'])]}.values()),'verified':True,'scope':'Only this task newly prepared immutable shared assets; no episode media/caches/logs moved to FS'}
(B/'reports/shared_asset_relocation.json').write_text(json.dumps(receipt,indent=2));shutil.rmtree(retired);receipt['data_disk_copy_removed']=True;(B/'reports/shared_asset_relocation.json').write_text(json.dumps(receipt,indent=2));print({k:v for k,v in receipt.items() if k not in ['files','directory_links']})
