"""Review an already delivered qualifying sample without recollection."""
import fcntl,json,hashlib,os,time,struct
from pathlib import Path
from nas_read import NASRead
from nas_batch import batch
from nas_sim_readonly import string,u32
from sample_admission import C,P,T,save,allocated
split='hard';name='episode_003';base='/nas/ouziyi/datasets/sim_franka/ICL005_beat_block_hammer/'+split+'/'+name
out=P/'review'/split/name
with (C/'resources/admission.lock').open('a') as f:
 fcntl.flock(f,fcntl.LOCK_EX)
 pending=0
 for p in (C/'resources/reservations').glob('*.json'):
  d=json.loads(p.read_text())
  if d.get('status') in ['released','completed','cancelled']:continue
  pending+=sum(i.get('remaining_bytes',i.get('reserved_bytes',0)) for i in d.get('storage',[]) if str(i['path']).startswith('/root/icl_runtime_pool'))
 s=os.statvfs('/');assert s.f_bavail*s.f_frsize-pending-2**30>=5*2**30
 assert allocated('/root/icl_runtime_pool')+pending+2**30<=15*2**30
 rp=C/'resources/reservations/ICL005_existing_review.json';d=dict(task_id='ICL005_REVIEW',status='active',created_unix=time.time(),processes=[dict(pid=os.getpid())],storage=[dict(path=str(out),reserved_bytes=2**30,remaining_bytes=2**30)])
 save(rp,d)
out.mkdir(parents=True,exist_ok=True);receipts=json.loads((T/'reports/existing_sample_download_receipts.json').read_text())
with NASRead('/') as c:
 def visit(remote,local):
  ls=c.list(remote,1000)
  for e in ls['entries']:
   dest=local/e['name'];src=remote+'/'+e['name']
   if e.get('directory'):
    dest.mkdir(exist_ok=True);visit(src,dest);continue
   if dest.exists():continue
   receipt=c.download(src,e['size'],str(dest),read_requests=32,read_chunk_size=131072)
   receipts.append(receipt);save(T/'reports/existing_sample_download_receipts.json',receipts)
   print(e['name'],e['size'],flush=True)
 visit(base,out)
 # A second independent read hashes every NAS byte and compares size/hash to local.
 manifest={}
 for p in sorted(out.rglob('*')):
  if not p.is_file():continue
  rel=p.relative_to(out).as_posix();path=base+'/'+rel;h=c.handle(3,string(c.scoped_path(path))+u32(1)+u32(0));sha=hashlib.sha256();size=p.stat().st_size
  try:
   ranges=[(off,min(131072,size-off)) for off in range(0,size,131072)]
   for start in range(0,len(ranges),32):
    group=ranges[start:start+32]
    answers=batch(c,[(5,string(h)+struct.pack('>Q',off)+u32(n)) for off,n in group])
    for (off,n),(kind,pkt) in zip(group,answers):
     assert kind==103;b=pkt.string();assert len(b)==n;sha.update(b)

  finally:c.close(h)
  digest=hashlib.sha256(p.read_bytes()).hexdigest();assert digest==sha.hexdigest();manifest[rel]=dict(size=size,sha256=digest);print('SHA256',rel,flush=True)
 save(T/'reports/existing_sample_full_sha256.json',dict(passed=True,remote=base,local=str(out),files=manifest,checked_unix=time.time(),method='independent second read of each remote file compared to local SHA256'))
with (C/'resources/admission.lock').open('a') as f:
 fcntl.flock(f,fcntl.LOCK_EX);d['storage'][0].update(reserved_bytes=allocated(out),remaining_bytes=0);d['status']='retained_for_user_review';save(rp,d)
print('REVIEW_READY',str(out),flush=True)
