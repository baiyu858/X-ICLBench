"""Local cleanup only after verified NAS receipt and unchanged unique payload."""
import json,os,shutil,time
from pathlib import Path
from nas_publish import inventory
from guard import atomic,resources
R=Path(__file__).resolve().parent.parent
def cleanup_verified(split,name):
 receipt_path=R/'reports/nas_uploads'/f'{split}_{name}.json'
 receipt=json.loads(receipt_path.read_text());assert receipt['status']=='verified'
 p=R/split/name
 if not p.exists():
  assert receipt.get('local_cleanup',{}).get('completed');return
 assert p.resolve()==p and not p.is_symlink()
 assert inventory(p)==receipt['manifest'],'Local payload changed after NAS verification'
 files=[f for f in p.rglob('*') if f.is_file()];assert all(f.stat().st_nlink==1 for f in files)
 keys={(f.stat().st_dev,f.stat().st_ino) for f in files}
 for proc in Path('/proc').glob('[0-9]*'):
  try:fds=list((proc/'fd').iterdir())
  except OSError:continue
  for fd in fds:
   try:s=fd.stat()
   except OSError:continue
   assert (s.st_dev,s.st_ino) not in keys,('Active payload reference',str(fd))
 audit=R/'reports/delivered'/split/name;audit.mkdir(parents=True,exist_ok=True)
 for name in ['result.json','validation.json','storage_validation.json','actual_scene.json','effective_scene.json','code_sha256.json','modalities.json']:
  if (p/name).is_file():shutil.copyfile(p/name,audit/name)
 freed=sum(f.stat().st_blocks*512 for f in files)
 shutil.rmtree(p)
 receipt['local_cleanup']={'completed':True,'unique_allocated_bytes_freed':freed,'time':time.time(),'active_inode_references':False,'nlink_all_one':True,'resources_after':resources()}
 atomic(receipt_path,receipt)
def cleanup_failed(p,reason):
 p=Path(p);assert p.parent==R/'attempts'
 result=json.loads((p/'result.json').read_text());assert result['status']=='failed'
 files=list(p.glob('*.parquet'))+list(p.glob('video_*.mp4'))
 assert all(f.stat().st_nlink==1 for f in files)
 keys={(f.stat().st_dev,f.stat().st_ino) for f in files}
 for proc in Path('/proc').glob('[0-9]*'):
  try:fds=list((proc/'fd').iterdir())
  except OSError:continue
  for fd in fds:
   try:s=fd.stat()
   except OSError:continue
   assert (s.st_dev,s.st_ino) not in keys
 atomic(R/'reports'/('reclaim_'+p.name+'.json'),{'diagnosis':reason,'files':[str(f) for f in files],'unique_allocated_bytes':sum(f.stat().st_blocks*512 for f in files),'writer_closed':True,'time':time.time()})
 for f in files:f.unlink()
if __name__=='__main__':
 import sys
 cleanup_verified(sys.argv[1],sys.argv[2])
