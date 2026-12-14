"""Current-host atomic shared-pool, data, inode, memory and GPU admission."""
import json,os,time,fcntl,subprocess
from pathlib import Path
T=Path(__file__).resolve().parents[1];C=Path('/root/autodl-tmp/ljx-f/tasks/ICL057_play_Xylophone_38084/coordination_38084');P=Path('/root/icl_runtime_pool/ICL028_pack_objects_into_box');G=2**30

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
 cg=Path('/sys/fs/cgroup');current=int((cg/'memory.current').read_text());maximum=int((cg/'memory.max').read_text())
 high_text=(cg/'memory.high').read_text().strip();high=int(high_text) if high_text.isdigit() else maximum
 stats={k:int(v) for k,v in (line.split() for line in (cg/'memory.stat').read_text().splitlines())}
 # Cgroup-v2 working-set accounting excludes inactive_file (Docker's documented
 # convention). Remain more conservative: subtract all dirty/writeback pages,
 # use memory.high as the ceiling, and exclude active cache/shmem/slabs.
 clean_inactive=max(0,stats.get('inactive_file',0)-stats.get('file_dirty',0)-stats.get('file_writeback',0))
 credit=clean_inactive;limit=min(maximum,high)
 host={k:int(v.split()[0])*1024 for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())}
 available=min(host['MemAvailable'],max(0,limit-current+credit))
 r['memory']=dict(available_bytes=available,cgroup_current_bytes=current,cgroup_max_bytes=maximum,cgroup_high_bytes=high,raw_headroom_to_max_bytes=maximum-current,raw_headroom_to_high_bytes=high-current,clean_inactive_file_bytes=clean_inactive,reclaimable_credit_bytes=credit,policy='headroom to min(memory.high,memory.max) plus clean inactive file cache only, dirty/writeback excluded; capped by host MemAvailable')
 return r

def gate(reserve=False,split="clean",phase="collecting"):
 owner=json.loads((T/'reports/owner.json').read_text())
 with (C/'resources/admission.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);assert json.loads((C/'claims/ICL028/owner.json').read_text())['claim_id']==owner['claim_id']
  r=resources();ownpid=None
  try:
   w=json.loads((T/'runtime/worker.json').read_text());p=Path('/proc')/str(w['pid'])
   stat=(p/'stat').read_text().split()
   if stat[21]==w['start_ticks'] and stat[2]!='Z' and w['status']!='stopped':ownpid=w['pid']
  except (FileNotFoundError,KeyError):pass
  # First pilot retained430957023B payload plus encoding duplicates; allow
  # twice measured payload,256MiB incremental cache, and round up. Hard
  # retains the unmeasured2GiB incremental budget until its first run.
  storage_peak=int((2.5 if not ownpid else (1.25 if split=='clean' else 2.0))*G);data_peak=160*2**20
  assert phase in ['collecting','postprocess']
  if phase=='postprocess':
   assert ownpid and json.loads((T/'runtime/worker.json').read_text())['status']=='ready'
   assert json.loads((T/'runtime/active_scene.json').read_text()).get('scene_released')
   # Writers closed: at most one aligned video duplicate plus small audit
   # files. No depth/trajectory recapture or planner initialization.
   storage_peak=128*2**20;data_peak=16*2**20
  pending={r['system']['device']:0,r['data']['device']:0};accounts=[];active=[]
  for q in (C/'resources/reservations').glob('*.json'):
   d=json.loads(q.read_text())
   if d.get('status')!='active' or d.get('task_id')=='ICL028':continue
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
  ownused=usages.get((ownpid,uid),0);gpu_peak=(0 if phase=='postprocess' else (max(0,20000-ownused) if ownpid else 20000));errors=[]
  sys_pending=pending[r['system']['device']];data_pending=pending[r['data']['device']];pool_used=allocated(P.parent)
  if r['system']['available_bytes']-sys_pending-storage_peak<5*G:errors.append('system_free_after_pending_below5GiB')
  if pool_used+sys_pending+storage_peak>15*G:errors.append('shared_pool_15GiB_cap')
  if r['data']['available_bytes']-data_pending-data_peak<128*2**20:errors.append('data_residual_metadata_headroom_below128MiB')
  if r['fs']['free_inodes']<5000:errors.append('FS_inode_below5000')
  if free-gpupending<gpu_peak:errors.append('GPU_uncommitted_peak_unavailable')
  memory_required=(18 if not ownpid else 12)*G;memory_basis='original conservative startup/resident estimate'
  measured=T/'reports/batch_diagnostics/clean_resident_memory_budget.json'
  if ownpid and measured.exists():
   m=json.loads(measured.read_text());ws=json.loads((T/'runtime/worker.json').read_text())
   current=json.loads((T/'runtime/full_batch_status.json').read_text())
   if m['pid']==ownpid and m['start_ticks']==ws['start_ticks'] and '/clean/' in (current.get('current_source') or ''):
    ps={k:v.strip() for k,v in (line.split(':',1) for line in Path('/proc',str(ownpid),'status').read_text().splitlines() if ':' in line)}
    hwm=int(ps['VmHWM'].split()[0])*1024;rss=int(ps['VmRSS'].split()[0])*1024
    floor=int(m.get('minimum_incremental_headroom_bytes',8*G));assert 6*G<=floor<=8*G
    memory_required=max(floor,hwm-rss+4*G)
    memory_basis='same authenticated resident measured kernel RSS high-water; incremental HWM deficit plus4GiB, measured clean-only floor='+str(floor)+'bytes'
  if phase=='postprocess':memory_required=2*G;memory_basis='scene released, read-only chunked independent validation plus at most one aligned video;2GiB extra CPU budget'
  if r['memory']['available_bytes']<memory_required:errors.append('memory_peak_unavailable')
  proof=dict(time=time.time(),passed=not errors,errors=errors,resources=r,other_pending=accounts,pool_allocated_bytes=pool_used,own_system_peak_bytes=storage_peak,own_data_peak_bytes=data_peak,gpu_free_mib=free,gpu_pending_mib=gpupending,own_gpu_incremental_mib=gpu_peak,chosen_gpu=idx,chosen_uuid=uid)
  proof.update(memory_required_bytes=memory_required,memory_budget_basis=memory_basis,phase=phase)
  save(T/'reports/resource_gate.json',proof)
  if reserve and not errors:
   rid='ICL028_'+owner['claim_id'];rec=dict(reservation_id=rid,task_id='ICL028',claim_id=owner['claim_id'],status='active',created_unix=time.time(),gpu_memory_mib={uid:ownused+gpu_peak},storage=[dict(path=str(P),reserved_bytes=allocated(P)+storage_peak,remaining_bytes=storage_peak),dict(path=str(T),reserved_bytes=allocated(T)+data_peak,remaining_bytes=data_peak)],processes=[dict(pid=ownpid)] if ownpid else [],admission=proof)
   save(T/'reports/resource_reservation.json',rec);save(C/'resources/reservations'/(rid+'.json'),rec)
  return proof

def runtime_guard(remaining_final_hold_frames=None):
 """Refresh our materialization and check actual pool plus all pending writes."""
 with (C/'resources/admission.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  owner=json.loads((T/'reports/owner.json').read_text())
  assert json.loads((C/'claims/ICL028/owner.json').read_text())['claim_id']==owner['claim_id']
  r=resources();pending={};records=[]
  for q in (C/'resources/reservations').glob('*.json'):
   d=json.loads(q.read_text())
   if d.get('status')!='active':continue
   for row in d.get('storage',[]):
    root=Path(row['path'])
    if not root.exists():continue
    if d.get('task_id')=='ICL028':
     assert d['claim_id']==owner['claim_id']
     used=allocated(root);row['materialized_bytes']=used
     if remaining_final_hold_frames is not None and root.resolve()==P.resolve():
      assert isinstance(remaining_final_hold_frames,int) and 0<=remaining_final_hold_frames<=60
      #5*(640*480)*(RGB3+depth2)=7.68MB raw/frame.10MiB/frame
      # allows encoding overhead;128MiB extra covers writer footers, small
      # audits and all warmup-alignment video duplicates. No more moves.
      tail_budget=128*2**20+remaining_final_hold_frames*10*2**20
      row['reserved_bytes']=min(row['reserved_bytes'],used+tail_budget)
      row['final_hold_budget']=dict(remaining_frames=remaining_final_hold_frames,raw_rgb_depth_bytes_per_frame=7680000,budget_bytes_per_frame=10*2**20,writer_alignment_audit_headroom_bytes=128*2**20,all_manipulations_complete=True)
     row['remaining_bytes']=max(0,row['reserved_bytes']-used)
    dev=root.stat().st_dev;pending[dev]=pending.get(dev,0)+row.get('remaining_bytes',row.get('reserved_bytes',0))
   if d.get('task_id')=='ICL028':
    d['updated_unix']=time.time();save(q,d);save(T/'reports/resource_reservation.json',d)
   records.append(dict(task=d.get('task_id'),storage=d.get('storage',[])))
  pool_used=allocated(P.parent);sp=pending.get(r['system']['device'],0);dp=pending.get(r['data']['device'],0);errors=[]
  if r['system']['available_bytes']-sp<5*G:errors.append('system_free_after_pending_below5GiB')
  if pool_used+sp>15*G:errors.append('shared_pool_used_plus_pending_above15GiB')
  if r['data']['available_bytes']-dp<128*2**20:errors.append('data_residual_metadata_headroom_below128MiB')
  if r['fs']['free_inodes']<5000:errors.append('FS_inode_below5000')
  if r['memory']['available_bytes']<4*G:errors.append('memory_runtime_headroom_below4GiB')
  proof=dict(time=time.time(),passed=not errors,errors=errors,resources=r,pool_allocated_bytes=pool_used,system_pending_bytes=sp,data_pending_bytes=dp,accounts=records,remaining_final_hold_frames=remaining_final_hold_frames)
  save(T/'reports/runtime_resource_guard.json',proof);return proof
if __name__=='__main__':print(json.dumps(gate('--reserve' in __import__('sys').argv),indent=2))
