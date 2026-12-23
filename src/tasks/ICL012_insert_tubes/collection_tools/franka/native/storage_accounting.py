"""Count materialized disk reservations using birth time and unique owned inodes."""
import os,ctypes,struct
from pathlib import Path
_libc=ctypes.CDLL(None,use_errno=True)
def birthtime(path):
 buf=ctypes.create_string_buffer(256)
 rc=_libc.statx(-100,os.fsencode(path),0x100,0x7ff|0x800,buf)
 if rc:raise OSError(ctypes.get_errno(),str(path))
 mask=struct.unpack_from('I',buf.raw,0)[0]
 if not mask&0x800:return None
 sec,ns=struct.unpack_from('qI',buf.raw,80);return sec+ns/1e9

def materialized(root,since):
 root=Path(root).resolve();entries={}
 for base,ds,fs in os.walk(root,followlinks=False):
  ds[:]=[x for x in ds if not (Path(base)/x).is_symlink()]
  for name in fs:
   p=Path(base)/name
   try:
    if p.is_symlink():continue
    st=p.stat()
   except FileNotFoundError:continue
   if st.st_dev!=root.stat().st_dev:continue
   key=(st.st_dev,st.st_ino)
   if key not in entries:
    born=birthtime(p)
    entries[key]={'birthtime':born,'paths':1,'links':st.st_nlink,'allocated':st.st_blocks*512}
   else:entries[key]['paths']+=1
 rows=[v for v in entries.values() if v['birthtime'] is not None and v['birthtime']>=since and v['paths']==v['links']]
 return {'unique_owned_new_inodes':len(rows),'allocated_bytes':sum(v['allocated'] for v in rows),'excluded_cross_scope_hardlinks':sum(v['paths']!=v['links'] for v in entries.values()),'method':'statx birth time >= reservation time; st_blocks; unique inode; all hardlinks must be inside reservation root'}
