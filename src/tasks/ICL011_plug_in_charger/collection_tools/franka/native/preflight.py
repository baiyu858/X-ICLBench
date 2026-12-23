"""Atomic cross-task admission; no changes to other tasks or reservations."""
import fcntl,os,json,time,uuid,subprocess,socket,ctypes,struct
from pathlib import Path
T=Path(__file__).resolve().parents[1];C=Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination');GiB=2**30

def inode_birth_time(path):
 buffer=ctypes.create_string_buffer(256);libc=ctypes.CDLL(None,use_errno=True)
 if libc.statx(-100,os.fsencode(path),0x100,0x800,buffer)!=0:return None
 raw=buffer.raw
 if not struct.unpack_from('I',raw)[0]&0x800:return None
 return struct.unpack_from('q',raw,80)[0]+struct.unpack_from('I',raw,88)[0]/1e9

def resource_snapshot():
 out={}
 for n,p in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]:
  s=os.statvfs(p);out[n]={'path':p,'available_bytes':s.f_bavail*s.f_frsize,'free_inodes':s.f_favail}
 return out

def check(reserve=False):
 with (C/'resources/admission.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);owner=json.loads((C/'claims/ICL011/owner.json').read_text());claim=json.loads((T/'reports/claim.json').read_text());assert owner['claim_id']==claim['claim_id']
  resources=resource_snapshot();others=[];storage_pending=0
  for p in (C/'resources/reservations').glob('*.json'):
   r=json.loads(p.read_text())
   if r.get('task_id')=='ICL011' or r.get('status') in ('released','completed'):continue
   created=r.get('created_at',r.get('created_unix',0))
   for storage in r.get('storage',[]):
    root=Path(storage['path']);seen=set();allocated=0
    for base,ds,fs in os.walk(root,followlinks=False):
     for n in fs:
      q=Path(base)/n
      if q.is_symlink():continue
      try:s=q.stat()
      except FileNotFoundError:continue
      k=(s.st_dev,s.st_ino)
      birth=inode_birth_time(q)
      if s.st_dev==storage['device'] and k not in seen and birth is not None and birth>=created:allocated+=s.st_blocks*512;seen.add(k)
    budget=storage['reserved_bytes'];pending=max(0,min(storage.get('remaining_bytes',budget),budget-allocated));storage_pending+=pending;others.append({'task':r['task_id'],'reservation':p.name,'reserved_bytes':budget,'new_unique_allocated_bytes':allocated,'unmaterialized_bytes':pending})
  errors=[];peak_budget=GiB
  if resources['system']['available_bytes']<4*GiB:errors.append('system free below 4 GiB')
  if resources['fs']['free_inodes']<5000:errors.append('FS inode stop threshold')
  usable=resources['data']['available_bytes']-storage_pending
  if usable<5*GiB:errors.append('data disk free after other unmaterialized reservations is below the required 5 GiB startup margin')
  if usable-peak_budget<3*GiB:errors.append('first-episode peak budget would cross the 3 GiB active-run protection threshold')
  rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True);gpus=[{'index':int(r.split(',')[0]),'uuid':r.split(',')[1].strip(),'free_MiB':int(r.split(',')[2])} for r in rows.splitlines()];gpu=max(gpus,key=lambda r:r['free_MiB'])
  if gpu['free_MiB']<16000:errors.append('GPU first-episode peak budget unavailable')
  report={'task':T.name,'time':time.time(),'passed':not errors,'errors':errors,'resources':resources,'other_storage_accounting':others,'other_unmaterialized_bytes':storage_pending,'usable_data_before_own_peak_bytes':usable,'first_episode_peak_budget_bytes':peak_budget,'minimum_start_margin_bytes':5*GiB,'selected_gpu':gpu,'GPU_reservation_granted':False}
  (T/'reports/preflight.json').write_text(json.dumps(report,indent=2))
  if reserve:
   if errors:raise RuntimeError('; '.join(errors))
   # Task controller reserves immediately before launch, after the final asset gate.
   path=C/'resources/reservations'/('ICL011_'+owner['claim_id']+'.json')
   if path.exists():raise RuntimeError('Existing ICL011 reservation needs live-process reconciliation')
   r={'task_id':'ICL011','claim_id':owner['claim_id'],'reservation_id':path.stem,'created_at':time.time(),'status':'startup_reserved','host':socket.gethostname(),'storage':[{'path':str(T),'device':os.stat(T).st_dev,'reserved_bytes':peak_budget,'remaining_bytes':peak_budget}],'physical_gpu_uuids':[gpu['uuid']],'gpu_memory_mib':{gpu['uuid']:14000},'processes':[],'startup_granted':True,'audit':report};path.write_text(json.dumps(r,indent=2));report['GPU_reservation_granted']=True
  return report
if __name__=='__main__':
 r=check();print(json.dumps(r,indent=2))
