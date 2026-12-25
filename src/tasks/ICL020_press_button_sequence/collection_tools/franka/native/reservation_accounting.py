"""Count uniquely allocated data files born after a reservation, without double debit."""
import ctypes,os,struct
from pathlib import Path
libc=ctypes.CDLL(None,use_errno=True)
def born_at(path):
 data=ctypes.create_string_buffer(256)
 rc=libc.statx(-100,os.fsencode(path),0,0x800,data)
 if rc or not struct.unpack_from('I',data.raw,0)[0]&0x800:return None
 sec,nsec=struct.unpack_from('qI',data.raw,80);return sec+nsec/1e9

def unmaterialized(reservation,device):
 created=reservation.get('created_at');rows=reservation.get('storage',[]);total=0;detail=[]
 for row in rows:
  if row.get('device')!=device:continue
  budget=row.get('remaining_bytes',row.get('reserved_bytes',0));root=Path(row['path']);seen=set();allocated=0
  if created is not None and root.is_dir() and not root.is_symlink():
   for base,dirs,files in os.walk(root,followlinks=False):
    dirs[:]=[d for d in dirs if not (Path(base)/d).is_symlink()]
    for name in files:
     p=Path(base)/name
     if p.is_symlink():continue
     try:
      s=p.stat();key=(s.st_dev,s.st_ino)
      if s.st_dev!=device or s.st_nlink!=1 or key in seen:continue
      born=born_at(p)
      if born is None or born<created:continue
      seen.add(key);allocated+=s.st_blocks*512
     except FileNotFoundError:continue
  pending=max(0,budget-allocated);total+=pending;detail.append(dict(task=reservation.get('task_id'),path=str(root),reserved_bytes=budget,verified_new_unique_allocated_bytes=allocated,unmaterialized_bytes=pending,proof='statx birth time >= reservation.created_at; regular non-symlink unique inode with nlink=1; allocated disk blocks on same device'))
 return total,detail
