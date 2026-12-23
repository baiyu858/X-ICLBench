"""Preserve a rejected published payload outside the official delivery tree."""
import hashlib,json,os,time
from pathlib import Path
import publish_nas

T=Path(__file__).resolve().parents[1]
REMOTE=r'''
import ctypes,fcntl,hashlib,json,os,pathlib,re,stat,sys
x=json.load(sys.stdin);root=pathlib.Path(x['root'])
assert root==pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL013_insert_key_turn')
assert x['split'] in ['clean','hard'] and re.fullmatch(r'episode[0-9]{3}',x['name'])
assert re.fullmatch(r'[0-9a-f]{64}',x['manifest_id'])
final=root/x['split']/x['name'];base=root/'.quality_holds'
archive=base/x['split']/x['name']/x['manifest_id']
for p in [root,final,base,archive.parent.parent,archive.parent,archive]:assert not p.is_symlink()
def tree(p):
 out={}
 for b,ds,fs in os.walk(p,followlinks=False):
  for n in ds+fs:assert not (pathlib.Path(b)/n).is_symlink()
  for n in sorted(fs):
   q=pathlib.Path(b)/n;assert stat.S_ISREG(q.stat().st_mode)
   h=hashlib.sha256()
   with q.open('rb') as f:
    for data in iter(lambda:f.read(8*1024**2),b''):h.update(data)
   out[str(q.relative_to(p))]={'size':q.stat().st_size,'sha256':h.hexdigest()}
 return out
with (root/'.direct_publish.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if archive.exists():assert not final.exists() and tree(archive)==x['files']
 else:
  assert final.is_dir() and tree(final)==x['files'],'Original delivery identity changed; refusing move'
  archive.parent.mkdir(parents=True,exist_ok=True)
  libc=ctypes.CDLL(None,use_errno=True)
  rc=libc.renameat2(-100,os.fsencode(final),-100,os.fsencode(archive),1)
  if rc:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
  for p in [final.parent,archive.parent]:
   fd=os.open(p,os.O_DIRECTORY)
   try:os.fsync(fd)
   finally:os.close(fd)
  assert not final.exists() and tree(archive)==x['files']
 print(json.dumps(dict(passed=True,original_destination=str(final),quarantine_destination=str(archive),sha256_reverified=True,files_preserved=len(x['files']),deleted_files=0)))
'''

def atomic(path,data):
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2));os.replace(temp,path)

def main(source):
 holds=json.loads((T/'reports/delivery_quality_holds.json').read_text());assert source in holds
 split,name=source.split('/');path=T/'reports/nas_uploads'/(source.replace('/','_')+'.json')
 receipt=json.loads(path.read_text());assert receipt['status']=='verified' and receipt['published_reverified'] and receipt['local_cleanup']['completed']
 evidence=json.loads(Path(holds[source]['evidence']).read_text());assert evidence['contacts']
 assert receipt['source_episode']==source
 original=T/'reports/quality_hold_original_receipts';original.mkdir(exist_ok=True)
 preserved=original/(source.replace('/','_')+'_'+receipt['manifest_id']+'.json')
 if preserved.exists():assert json.loads(preserved.read_text())==receipt
 else:atomic(preserved,receipt)
 publish_nas.REMOTE=REMOTE
 proof=publish_nas.remote(publish_nas.sink_config(),dict(split=split,name=name,manifest_id=receipt['manifest_id'],files=receipt['manifest']),timeout=180)
 assert proof['passed'] and proof['sha256_reverified'] and proof['deleted_files']==0
 receipt.update(status='quarantined_quality_hold',original_nas_path=receipt['nas_path'],nas_path=proof['quarantine_destination'],quality_hold=holds[source],quarantine_proof=proof,quarantined_unix=time.time())
 atomic(path,receipt);atomic(T/'reports'/('quarantine_'+source.replace('/','_')+'.json'),proof)
 print(json.dumps(proof))

if __name__=='__main__':
 import sys
 main(sys.argv[1])
