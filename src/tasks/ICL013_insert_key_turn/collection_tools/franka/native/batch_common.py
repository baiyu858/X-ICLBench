"""Single control entry. Prepare first, reserve globally, reuse one healthy resident."""
import os,json,time,uuid,socket,fcntl,subprocess,sys
from pathlib import Path
T=Path(__file__).resolve().parents[1];R=T/'runtime';C=Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination');sys.path.insert(0,str(T/'code'))
from resident_client import identity,execute
from reservation_accounting import unmaterialized
from resource_policy import EPISODE_PENDING_BYTES,data_admission_failures,evidence as resource_policy_evidence
from gpu_reservation_accounting import pending_reservation
lock=(R/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
claim=json.load(open(T/'reports/claim.json'))
def atomic(p,d):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));os.replace(q,p)
def resources():
 out={}
 for n,p in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]:
  s=os.statvfs(p);out[n]=dict(path=p,available_bytes=s.f_bavail*s.f_frsize,free_inodes=s.f_favail)
 return out
def reserve(existing=None):
 with (C/'resources/admission.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);current=json.load(open(C/'claims/ICL013/owner.json'));assert current['claim_id']==claim['claim_id']
  state=resources();other_storage=0;reserved_gpu={};storage_accounting=[];gpu_accounting=[];credited_gpu=set();gpu_usage={}
  for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines():
   pid,uid,amount=[value.strip() for value in line.split(',')]
   if amount.isdigit():gpu_usage[(int(pid),uid)]=max(gpu_usage.get((int(pid),uid),0),int(amount))
  for p in (C/'resources/reservations').glob('*.json'):
   d=json.load(open(p))
   if d.get('task_id')=='ICL013' or d.get('status') in ['released','completed']:continue
   amount,details=unmaterialized(d,os.stat(T).st_dev);other_storage+=amount;storage_accounting.extend(details)
   # Unmatched reservations are conservatively counted in full.
   pending_gpu,gpu_details=pending_reservation(d,gpu_usage,credited_gpu);gpu_accounting.append(gpu_details)
   for k,v in pending_gpu.items():reserved_gpu[k]=reserved_gpu.get(k,0)+v
  pending=EPISODE_PENDING_BYTES
  failures=[]
  if state['system']['available_bytes']<4*2**30:failures.append('system <4 GiB')
  failures.extend(data_admission_failures(state['data']['available_bytes'],other_storage,pending))
  if state['fs']['free_inodes']<5000:failures.append('FS free inodes <5000')
  gpu=[]
  for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True).splitlines():
   i,u,m=[x.strip() for x in line.split(',')];gpu.append((int(m)-reserved_gpu.get(u,0),int(i),u))
  gpu.sort(reverse=True)
  existing_used=0
  if existing is not None:
   e={}
   for item in (Path('/proc')/str(existing['pid'])/'environ').read_bytes().split(b'\0'):
    if b'=' in item:
     k,v=item.split(b'=',1)
     if k==b'ICL013_GPU':e['index']=int(v)
   if 'index' not in e:raise RuntimeError('Resident GPU identity unavailable')
   available,index,uid=next(x for x in gpu if x[1]==e['index'])
   existing_used=gpu_usage.get((existing['pid'],uid),0)
  else:available,index,uid=gpu[0]
  available+=existing_used
  if available<18*1024:failures.append('GPU free after reservations <18 GiB')
  gate=dict(time=time.time(),resource_policy=resource_policy_evidence(),resources=state,other_storage_reservations=other_storage,storage_accounting=storage_accounting,gpu_reservation_accounting=gpu_accounting,gpu_candidates=gpu,existing_resident_used_mib=existing_used,gpu_effective_capacity_mib=available,errors=failures,passed=not failures)
  atomic(T/'reports/pilot_admission.json',gate)
  if failures:raise RuntimeError('Admission hold: '+str(failures))
  row=json.load(open(T/'reports/resource_reservation.json'));row['storage'][0].update(reserved_bytes=pending,remaining_bytes=pending)
  row.setdefault('initial_created_at',row.get('created_at'))
  row['created_at']=time.time()  # A fresh incremental peak must not credit old task files.
  row['resource_policy']=resource_policy_evidence()
  row.update(status='batch_reserved',updated_at=time.time(),physical_gpu_uuids=[uid],gpu_memory_mib={uid:16*1024},startup_granted=True,cpu_memory_mib=16384,processes=[dict(role='controller',pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21])]);atomic(C/'resources/reservations'/f"{row['reservation_id']}.json",row);atomic(T/'reports/resource_reservation.json',row)
  if existing is not None:
   row['processes'].append(dict(role='resident_worker',pid=existing['pid'],start_ticks=existing['start_ticks']))
   atomic(C/'resources/reservations'/f"{row['reservation_id']}.json",row);atomic(T/'reports/resource_reservation.json',row)
  return index,row
