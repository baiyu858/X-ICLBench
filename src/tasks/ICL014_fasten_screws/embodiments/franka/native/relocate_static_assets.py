from pathlib import Path
import json,hashlib,os,shutil,collections,fcntl,time
B=Path(__file__).resolve().parents[1];E=Path('/root/autodl-fs/ljx-f/official/ICL014_fasten_screws');D=E/'shared_static';roots=[B/'assets/shared/content',B/'assets/shared/hard_distractors'];lock=(B/'runtime/controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
files=[p for root in roots for p in root.rglob('*') if p.is_file()];inodes=collections.defaultdict(list)
for p in files:
 st=p.stat();inodes[(st.st_dev,st.st_ino)].append(p)
for key,paths in inodes.items():assert paths[0].stat().st_nlink==len(paths),(paths,len(paths),paths[0].stat().st_nlink)
opened=[]
for proc in Path('/proc').glob('[0-9]*'):
 try:fds=list((proc/'fd').iterdir())
 except (FileNotFoundError,PermissionError):continue
 for fd in fds:
  try:
   st=fd.stat()
   if (st.st_dev,st.st_ino) in inodes:opened.append(str(fd))
  except (OSError,ProcessLookupError):pass
assert not opened,opened
D.mkdir(exist_ok=False);destinations={};verified=[]
for p in sorted(files):
 st=p.stat();key=(st.st_dev,st.st_ino);rel=p.relative_to(B/'assets/shared');dst=D/rel;dst.parent.mkdir(parents=True,exist_ok=True)
 if key in destinations:os.link(destinations[key],dst)
 else:shutil.copyfile(p,dst);destinations[key]=dst
 h=hashlib.sha256(p.read_bytes()).hexdigest();assert hashlib.sha256(dst.read_bytes()).hexdigest()==h;verified.append({'source':str(p),'destination':str(dst),'sha256':h,'bytes':st.st_size})
report={'time':time.time(),'status':'verified_before_source_cleanup','unique_source_inodes':len(inodes),'source_paths':len(files),'unique_source_allocated_bytes':sum(paths[0].stat().st_blocks*512 for paths in inodes.values()),'unique_bytes':sum(paths[0].stat().st_size for paths in inodes.values()),'reference_check_open_fds':opened,'files':verified};(B/'reports/static_asset_relocation.json').write_text(json.dumps(report,indent=2))
for p in files:p.unlink()
for root in roots:
 for p in sorted([p for p in root.rglob('*') if p.is_dir()],key=lambda p:len(p.parts),reverse=True):p.rmdir()
 root.rmdir();root.symlink_to(D/root.name,target_is_directory=True)
for dst in destinations.values():dst.chmod(0o444)
report.update(status='verified_source_cleaned_directory_entries_repointed',destination_fs_device=D.stat().st_dev,source_data_device=B.stat().st_dev);(B/'reports/static_asset_relocation.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='files'})
