"""Newest three-mount contract in the existing machine-wide admission domain."""
import fcntl,json,os,socket,subprocess,time,uuid
from pathlib import Path
from gpu_accounting import materialized_mib
T=Path(__file__).resolve().parents[1]
C=Path('/root/autodl-tmp/ljx-f/tasks/ICL057_play_Xylophone_38084/coordination_38084')
P=Path('/root/icl_runtime_pool/ICL005_beat_block_hammer')
GiB=2**30
POOL_BUDGET=2*GiB
DATA_PEAK=32*2**20
DATA_MARGIN=256*2**20
RAM_PEAK=24*GiB

def save(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 q=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
 q.write_text(json.dumps(d,indent=2,default=str)+'\n');q.replace(p)

def allocated(root):
 total=0;seen=set()
 for b,ds,fs in os.walk(root,followlinks=False):
  for n in fs:
   p=Path(b)/n
   try:s=p.lstat()
   except FileNotFoundError:continue
   if p.is_symlink() or (s.st_dev,s.st_ino) in seen:continue
   seen.add((s.st_dev,s.st_ino));total+=s.st_blocks*512
 return total

def gate(reserve=False,renew=False):
 with (C/'resources/admission.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  owner=json.loads((T/'reports/owner.json').read_text())
  assert json.loads((C/'claims/ICL005/owner.json').read_text())['claim_id']==owner['claim_id']
  resources={n:dict(path=p,realpath=str(Path(p).resolve()),free_bytes=(s:=os.statvfs(p)).f_bavail*s.f_frsize,free_inodes=s.f_favail,device=os.stat(p).st_dev) for n,p in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]}
  g=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')
  uid=g[0].strip();free=int(g[1]);observed={}
  for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines():
   pid,g,m=[v.strip() for v in line.split(',')]
   if m.isdigit():observed[(int(pid),g)]=max(observed.get((int(pid),g),0),int(m))
  def usage(d):return materialized_mib(d,uid,observed)
  pending_system=pending_pool=pending_data=pending_gpu=0;records=[];gpu_records=[];own=None
  for path in (C/'resources/reservations').glob('*.json'):
   d=json.loads(path.read_text())
   if d.get('status') in ['released','completed','cancelled']:continue
   if d.get('task_id')=='ICL005':
    assert d['claim_id']==owner['claim_id'],'Unresolved prior ICL005 reservation'
    assert own is None,'Duplicate own reservation'
    own=(path,d);continue
   gpu_reserved=d.get('gpu_memory_mib',{}).get(uid,0);gpu_used=usage(d)
   pending_gpu+=max(0,gpu_reserved-gpu_used)
   gpu_records.append(dict(task=d.get('task_id'),reserved_mib=gpu_reserved,materialized_mib=gpu_used,pending_mib=max(0,gpu_reserved-gpu_used)))
   for item in d.get('storage',[]):
    p=Path(item['path']).resolve();remaining=item.get('remaining_bytes',item.get('reserved_bytes',0))
    records.append(dict(task=d.get('task_id'),path=str(p),remaining_bytes=remaining))
    if p.is_relative_to('/root/icl_runtime_pool'):
     pending_pool+=remaining;pending_system+=remaining
    elif p.exists() and p.stat().st_dev==resources['system']['device']:pending_system+=remaining
    else:pending_data+=remaining
  if reserve and own:raise RuntimeError('ICL005 already reserved')
  assert P.parent.resolve()==Path('/root/icl_runtime_pool')
  assert os.stat(P.parent if P.parent.exists() else '/root').st_dev==resources['system']['device']
  pool=allocated(P.parent);own_used=allocated(P)
  own_remaining=max(0,POOL_BUDGET-own_used)
  own_gpu=usage(own[1]) if own else 0
  gpu_budget=max(29271,own_gpu+2048) if own else 29271
  gpu_needed=max(2048,gpu_budget-own_gpu)
  cg=Path('/sys/fs/cgroup');memory_limit=(cg/'memory.max').read_text().strip();memory_current=int((cg/'memory.current').read_text())
  memory_free=int(memory_limit)-memory_current if memory_limit!='max' else int(next(v.split()[1] for v in Path('/proc/meminfo').read_text().splitlines() if v.startswith('MemAvailable:')))*1024
  checks=dict(system_floor=resources['system']['free_bytes']-pending_system-own_remaining>=5*GiB,pool_limit=pool+pending_pool+own_remaining<=15*GiB,data_remaining_peak=resources['data']['free_bytes']-pending_data-DATA_PEAK>=DATA_MARGIN,fs_inodes=resources['fs']['free_inodes']>=5000,system_inodes=resources['system']['free_inodes']>=5000,data_inodes=resources['data']['free_inodes']>=5000,gpu=free-pending_gpu>=gpu_needed,ram=memory_free>=(4*GiB if own else RAM_PEAK))
  proof=dict(passed=all(checks.values()),checks=checks,resources=resources,other_reservations=records,system_pending_bytes=pending_system,pool_pending_bytes=pending_pool,data_pending_bytes=pending_data,gpu_free_mib=free,gpu_pending_mib=pending_gpu,gpu_budget_mib=gpu_budget,gpu_actual_mib=own_gpu,gpu_needed_mib=gpu_needed,pool_allocated_bytes=pool,own_pool_allocated_bytes=own_used,own_remaining_peak_bytes=own_remaining,own_data_peak_bytes=DATA_PEAK,data_safety_margin_bytes=DATA_MARGIN,cgroup_memory_free_bytes=memory_free,policy='flow_20261124_pool15GiB_system5GiB_actual_data_peak',updated=time.time())
  proof['gpu_reservations']=gpu_records
  save(T/'reports/sample_resource_gate.json',proof)
  if reserve and proof['passed']:
   d=dict(task_id='ICL005',reservation_id='ICL005_'+uuid.uuid4().hex,claim_id=owner['claim_id'],status='reserved',hostname=socket.gethostname(),created_unix=time.time(),gpu_index=0,gpu_uuid=uid,gpu_memory_mib={uid:gpu_budget},processes=[],admission=proof)
   own=(C/'resources/reservations'/(d['reservation_id']+'.json'),d)
  if own and (reserve or renew):
   path,d=own
   d.update(storage=[dict(path=str(P),reserved_bytes=POOL_BUDGET,remaining_bytes=own_remaining),dict(path=str(T),reserved_bytes=DATA_PEAK,remaining_bytes=DATA_PEAK)],updated_unix=time.time())
   if proof['passed']:d['gpu_memory_mib'][uid]=gpu_budget
   save(path,d);save(T/'reports/resource_reservation.json',d)
  return proof

if __name__=='__main__':print(json.dumps(gate(),indent=2))
