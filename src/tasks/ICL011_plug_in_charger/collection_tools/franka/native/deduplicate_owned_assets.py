"""Offline content deduplication; replace only this task's identical asset copies."""
import os,hashlib,json,time
from pathlib import Path
T=Path(__file__).resolve().parents[1];B=T/'assets/shared';before={};after={};content={};events=[];start=time.monotonic()
# No simulator has been launched. Refuse if a task simulator currently references this tree.
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:cmd=(proc/'cmdline').read_bytes()
 except OSError:continue
 if str(T/'code/resident_worker.py').encode() in cmd.split(b'\0'):raise RuntimeError('Do not deduplicate an active task scene')
for p in sorted(B.rglob('*')):
 if p.is_symlink() or not p.is_file():continue
 st=p.stat();key=(st.st_dev,st.st_ino);before[key]=st.st_blocks*512;h=hashlib.sha256(p.read_bytes()).hexdigest();old=content.get(h)
 if old is None:content[h]=p
 elif (old.stat().st_dev,old.stat().st_ino)!=key:
  # Replace only a task-owned duplicate, through an atomic hardlink rename.
  if not p.resolve().is_relative_to(B):raise RuntimeError('Escaping task asset')
  tmp=p.with_name(p.name+'.dedup_link');os.link(old,tmp);os.replace(tmp,p)
  events.append({'path':str(p),'shared_with':str(old),'sha256':h,'old_dev_inode':list(key),'old_nlink':st.st_nlink,'bytes':st.st_size})
 st=p.stat();after[(st.st_dev,st.st_ino)]=st.st_blocks*512
r={'elapsed_s':time.monotonic()-start,'before_task_unique_bytes':sum(before.values()),'after_task_unique_bytes':sum(after.values()),'before_task_unique_inodes':len(before),'after_task_unique_inodes':len(after),'replaced_duplicates':len(events),'external_hardlinks_not_claimed_released':True,'events':events}
(T/'reports/asset_deduplication.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='events'})
