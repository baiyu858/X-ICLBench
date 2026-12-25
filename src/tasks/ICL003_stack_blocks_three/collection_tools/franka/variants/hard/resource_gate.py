"""Atomic task admission and resumable bounded resource waiting."""
import json,os,time,fcntl,socket,subprocess,uuid
from pathlib import Path
T=Path(__file__).resolve().parents[1];C=Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination')
def save(p,x):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2));os.replace(q,p)
def resources():
 d={k:dict(available_bytes=(v:=os.statvfs(p)).f_bavail*v.f_frsize,free_inodes=v.f_favail) for k,p in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]}
 current=int(Path('/sys/fs/cgroup/memory.current').read_text());cap=int(Path('/sys/fs/cgroup/memory.max').read_text());d['memory']=dict(current=current,cap=cap,available_bytes=cap-current);return d

def gate(reserve=False):
 owner=json.loads((T/'reports/owner.json').read_text())
 with (C/'resources/admission.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);assert json.loads((C/'claims/ICL003/owner.json').read_text())['claim_id']==owner['claim_id']
  r=resources();pending=0;account=[]
  for p in (C/'resources/reservations').glob('*.json'):
   d=json.loads(p.read_text())
   if d.get('task_id')=='ICL003' or d.get('status') in ['released','completed','cancelled']:continue
   for row in d.get('storage',[]):
    root=Path(row['path'])
    if not root.exists() or root.stat().st_dev!=T.stat().st_dev:continue
    seen={}
    for b,ds,fs in os.walk(root,followlinks=False):
     ds[:]=[n for n in ds if not (Path(b)/n).is_symlink()]
     for n in fs:
      q=Path(b)/n
      try:s=q.lstat()
      except FileNotFoundError:continue
      if not q.is_symlink() and s.st_ctime>=d.get('created_at',d.get('created_unix',0)):seen[(s.st_dev,s.st_ino)]=s.st_blocks*512
    reserved=row.get('reserved_bytes',row.get('remaining_bytes',0));missing=min(row.get('remaining_bytes',reserved),max(0,reserved-sum(seen.values())));pending+=missing;account.append(dict(task=d['task_id'],reserved=reserved,materialized=sum(seen.values()),pending=missing))
  gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True);gpus=[x.strip().split(', ') for x in gpu.splitlines()];chosen=max(gpus,key=lambda x:int(x[2]));minimum=int((1.15 if reserve or not (T/'runtime/worker.json').exists() else .5)*2**30)
  errors=[]
  if r['system']['available_bytes']<4*2**30:errors.append('system_below4GiB')
  if r['data']['available_bytes']-pending<3.5*2**30+minimum:errors.append('data_peak_plus3_5GiB_not_available')
  if r['fs']['free_inodes']<5000:errors.append('FS_inode_below5000')
  if r['memory']['available_bytes']<18*2**30:errors.append('cgroup_memory_below18GiB')
  if int(chosen[2])<20000:errors.append('GPU_free_below20000MiB')
  proof=dict(time=time.time(),passed=not errors,errors=errors,resources=r,other_pending_storage_bytes=pending,storage_accounting=account,peak_storage_bytes=minimum,observed_gpus=gpu,chosen_gpu=int(chosen[0]),chosen_uuid=chosen[1])
  save(T/'reports/resource_gate.json',proof)
  if reserve and not errors:
   rid='ICL003_'+owner['claim_id'];res=dict(reservation_id=rid,task_id='ICL003',claim_id=owner['claim_id'],status='active',created_at=time.time(),hostname=socket.gethostname(),physical_gpu_uuids=[chosen[1]],gpu_memory_mib={chosen[1]:20000},storage=[dict(path=str(T),device=T.stat().st_dev,reserved_bytes=minimum,remaining_bytes=minimum)],processes=[],cpu_memory_mib=12288,startup_granted=True,storage_granted=True,admission=proof)
   save(C/'resources/reservations'/(rid+'.json'),res);save(T/'reports/resource_reservation.json',res)
  return proof
if __name__=='__main__':print(json.dumps(gate('--reserve' in __import__('sys').argv),indent=2))
