"""Current-host atomic shared-pool, data, inode, memory and GPU admission."""
import json,os,time,fcntl,subprocess
from pathlib import Path
T=Path(__file__).resolve().parents[1];C=Path('/root/autodl-tmp/ljx-f/tasks/ICL057_play_Xylophone_38084/coordination_38084');P=Path('/root/icl_runtime_pool/ICL003_stack_blocks_three');G=2**30

def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2));q.replace(p)
def allocated(root):
 seen={}
 for b,ds,fs in os.walk(root,followlinks=False):
  ds[:]=[d for d in ds if not (Path(b)/d).is_symlink()]
  for n in fs:
   try:s=(Path(b)/n).lstat()
   except FileNotFoundError:continue
   if not (Path(b)/n).is_symlink():seen[s.st_dev,s.st_ino]=s.st_blocks*512
 return sum(seen.values())
def resources():
 r={}
 for key,p in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]:
  s=os.statvfs(p);r[key]=dict(path=p,available_bytes=s.f_bavail*s.f_frsize,free_inodes=s.f_favail,device=Path(p).stat().st_dev)
 r['memory']=dict(available_bytes=int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text()))
 return r

def gate(reserve=False):
 owner=json.loads((T/'reports/owner.json').read_text())
 with (C/'resources/admission.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);assert json.loads((C/'claims/ICL003/owner.json').read_text())['claim_id']==owner['claim_id']
  r=resources();ownpid=None
  try:
   w=json.loads((T/'runtime/worker.json').read_text());p=Path('/proc')/str(w['pid'])
   stat=(p/'stat').read_text().split()
   if stat[21]==w['start_ticks'] and stat[2]!='Z' and w['status']!='stopped':ownpid=w['pid']
  except (FileNotFoundError,KeyError):pass
  storage_peak=int((1.8 if not ownpid else .65)*G);data_peak=16*2**20
  pending={r['system']['device']:0,r['data']['device']:0};accounts=[];active=[]
  for q in (C/'resources/reservations').glob('*.json'):
   d=json.loads(q.read_text())
   if d.get('status')!='active' or d.get('task_id')=='ICL003':continue
   active.append(d)
   for row in d.get('storage',[]):
    root=Path(row['path'])
    if root.exists():
     dev=root.stat().st_dev;missing=row.get('remaining_bytes',row.get('reserved_bytes',0));pending[dev]=pending.get(dev,0)+missing;accounts.append(dict(task=d.get('task_id'),path=str(root),device=dev,unmaterialized_bytes=missing))
  gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ');idx,uid,free=int(gpu[0]),gpu[1],int(gpu[2])
  usages={}
  for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_gpu_memory','--format=csv,noheader,nounits'],text=True).splitlines():
   pid,u,n=line.split(', ')
   if n.isdigit():usages[int(pid),u]=int(n)
  gpupending=0
  for d in active:
   amount=d.get('gpu_memory_mib',{}).get(uid,0);actual=sum(usages.get((int(x['pid']),uid),0) for x in d.get('processes',[]));gpupending+=max(0,amount-actual)
  ownused=usages.get((ownpid,uid),0);gpu_peak=max(0,20000-ownused) if ownpid else 20000;errors=[]
  sys_pending=pending[r['system']['device']];data_pending=pending[r['data']['device']];pool_used=allocated(P.parent)
  if r['system']['available_bytes']-sys_pending-storage_peak<5*G:errors.append('system_free_after_pending_below5GiB')
  if pool_used+sys_pending+storage_peak>15*G:errors.append('shared_pool_15GiB_cap')
  if r['data']['available_bytes']-data_pending-data_peak<128*2**20:errors.append('data_residual_metadata_headroom_below128MiB')
  if r['fs']['free_inodes']<5000:errors.append('FS_inode_below5000')
  if free-gpupending<gpu_peak:errors.append('GPU_uncommitted_peak_unavailable')
  if r['memory']['available_bytes']<(18 if not ownpid else 12)*G:errors.append('memory_peak_unavailable')
  proof=dict(time=time.time(),passed=not errors,errors=errors,resources=r,other_pending=accounts,pool_allocated_bytes=pool_used,own_system_peak_bytes=storage_peak,own_data_peak_bytes=data_peak,gpu_free_mib=free,gpu_pending_mib=gpupending,own_gpu_incremental_mib=gpu_peak,chosen_gpu=idx,chosen_uuid=uid)
  save(T/'reports/resource_gate.json',proof)
  if reserve and not errors:
   rid='ICL003_'+owner['claim_id'];rec=dict(reservation_id=rid,task_id='ICL003',claim_id=owner['claim_id'],status='active',created_unix=time.time(),gpu_memory_mib={uid:ownused+gpu_peak},storage=[dict(path=str(P),reserved_bytes=allocated(P)+storage_peak,remaining_bytes=storage_peak),dict(path=str(T),reserved_bytes=allocated(T)+data_peak,remaining_bytes=data_peak)],processes=[dict(pid=ownpid)] if ownpid else [],admission=proof)
   save(T/'reports/resource_reservation.json',rec);save(C/'resources/reservations'/(rid+'.json'),rec)
  return proof

def runtime_guard():
 """Refresh our materialization and check actual pool plus all pending writes."""
 with (C/'resources/admission.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  owner=json.loads((T/'reports/owner.json').read_text())
  assert json.loads((C/'claims/ICL003/owner.json').read_text())['claim_id']==owner['claim_id']
  r=resources();pending={};records=[]
  for q in (C/'resources/reservations').glob('*.json'):
   d=json.loads(q.read_text())
   if d.get('status')!='active':continue
   for row in d.get('storage',[]):
    root=Path(row['path'])
    if not root.exists():continue
    if d.get('task_id')=='ICL003':
     assert d['claim_id']==owner['claim_id']
     used=allocated(root);row['materialized_bytes']=used
     row['remaining_bytes']=max(0,row['reserved_bytes']-used)
    dev=root.stat().st_dev;pending[dev]=pending.get(dev,0)+row.get('remaining_bytes',row.get('reserved_bytes',0))
   if d.get('task_id')=='ICL003':
    d['updated_unix']=time.time();save(q,d);save(T/'reports/resource_reservation.json',d)
   records.append(dict(task=d.get('task_id'),storage=d.get('storage',[])))
  pool_used=allocated(P.parent);sp=pending.get(r['system']['device'],0);dp=pending.get(r['data']['device'],0);errors=[]
  if r['system']['available_bytes']-sp<5*G:errors.append('system_free_after_pending_below5GiB')
  if pool_used+sp>15*G:errors.append('shared_pool_used_plus_pending_above15GiB')
  if r['data']['available_bytes']-dp<128*2**20:errors.append('data_residual_metadata_headroom_below128MiB')
  if r['fs']['free_inodes']<5000:errors.append('FS_inode_below5000')
  proof=dict(time=time.time(),passed=not errors,errors=errors,resources=r,pool_allocated_bytes=pool_used,system_pending_bytes=sp,data_pending_bytes=dp,accounts=records)
  save(T/'reports/runtime_resource_guard.json',proof);return proof
if __name__=='__main__':print(json.dumps(gate('--reserve' in __import__('sys').argv),indent=2))
