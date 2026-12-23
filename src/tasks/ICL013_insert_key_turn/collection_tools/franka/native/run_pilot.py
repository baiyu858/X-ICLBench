"""Single control entry. Prepare first, reserve globally, reuse one healthy resident."""
import os,json,time,uuid,socket,fcntl,subprocess,sys
from pathlib import Path
T=Path(__file__).resolve().parents[1];R=T/'runtime';C=Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination');sys.path.insert(0,str(T/'code'))
from resident_client import identity,execute
from reservation_accounting import unmaterialized
from resource_policy import EPISODE_PENDING_BYTES,data_admission_failures,evidence as resource_policy_evidence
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
  state=resources();other_storage=0;reserved_gpu={};storage_accounting=[]
  for p in (C/'resources/reservations').glob('*.json'):
   d=json.load(open(p))
   if d.get('task_id')=='ICL013' or d.get('status') in ['released','completed']:continue
   amount,details=unmaterialized(d,os.stat(T).st_dev);other_storage+=amount;storage_accounting.extend(details)
   # Unmatched reservations are conservatively counted in full.
   for k,v in d.get('gpu_memory_mib',{}).items():reserved_gpu[k]=reserved_gpu.get(k,0)+v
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
   used=set()
   for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines():
    pid,u,m=[x.strip() for x in line.split(',')]
    if pid==str(existing['pid']) and u==uid:used.add(int(m))
   existing_used=max(used,default=0)
  else:available,index,uid=gpu[0]
  available+=existing_used
  if available<18*1024:failures.append('GPU free after reservations <18 GiB')
  gate=dict(time=time.time(),resource_policy=resource_policy_evidence(),resources=state,other_storage_reservations=other_storage,storage_accounting=storage_accounting,gpu_candidates=gpu,errors=failures,passed=not failures)
  atomic(T/'reports/pilot_admission.json',gate)
  if failures:raise RuntimeError('Admission hold: '+str(failures))
  row=json.load(open(T/'reports/resource_reservation.json'));row['storage'][0].update(reserved_bytes=pending,remaining_bytes=pending)
  row.setdefault('initial_created_at',row.get('created_at'))
  row['created_at']=time.time()  # A fresh incremental peak must not credit old task files.
  row['resource_policy']=resource_policy_evidence()
  row.update(status='pilot_reserved',updated_at=time.time(),physical_gpu_uuids=[uid],gpu_memory_mib={uid:16*1024},startup_granted=True,cpu_memory_mib=16384,processes=[dict(role='controller',pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21])]);atomic(C/'resources/reservations'/f"{row['reservation_id']}.json",row);atomic(T/'reports/resource_reservation.json',row)
  if existing is not None:
   row['processes'].append(dict(role='resident_worker',pid=existing['pid'],start_ticks=existing['start_ticks']))
   atomic(C/'resources/reservations'/f"{row['reservation_id']}.json",row);atomic(T/'reports/resource_reservation.json',row)
  return index,row
for name,key in [('source_inventory.json','complete_for_confirmed_scope'),('hard_asset_audit.json','complete'),('dependency_closure.json','complete'),('table_assets.json','complete'),('source_table_contract.json','complete'),('asset_completion.json','complete')]:
 assert json.load(open(T/'reports'/name)).get(key) is True,'Preparation gate not satisfied: '+name
try:worker=identity()
except (OSError,ValueError,KeyError,RuntimeError):worker=None
if worker is None:
 if (R/'worker.json').exists():raise RuntimeError('Stale resident marker requires identity inspection before rebuilding')
 gpu,reservation=reserve();env=os.environ.copy()
 parent_env={}
 for item in Path('/proc/55436/environ').read_bytes().split(b'\0'):
  if b'=' in item:
   k,v=item.split(b'=',1);parent_env[k.decode()]=v.decode()
 for k in ['ROBODOJO_ROOT','ROBODOJO_TASK_ROOT','ROBODOJO_KIT_EXTENSIONS','ROBODOJO_PYTHON','LD_LIBRARY_PATH','PYTHONPATH']:
  if k in parent_env:env[k]=parent_env[k]
 env['PYTHONPATH']=str(T/'code')+':/autodl-fs/data/kangning:'+env['PYTHONPATH'];env.pop('FRANKA_FROZEN_CONFIG',None)
 env.update(ROBODOJO_ASSET_ROOT=str(T/'assets/shared/Assets'),ICL013_GPU=str(gpu),TMPDIR=str(R),ROBODOJO_KIT_PORTABLE_ROOT=str(R/'kit'),PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME=str(R/'cache'),CUDA_CACHE_PATH=str(R/'cuda_cache'),TORCH_EXTENSIONS_DIR=str(R/'torch_extensions'),ICL059_KIT_THREADS='4',OMP_NUM_THREADS='4')
 env.pop('PYTHONPYCACHEPREFIX',None)
 for n in ['cache','cuda_cache','torch_extensions','kit']:(R/n).mkdir(exist_ok=True)
 log=(R/'worker.log').open('ab',buffering=0);p=subprocess.Popen(['/root/autodl-fs/ouziyi/isaac51/bin/python','-u',str(T/'code/resident_worker.py')],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 atomic(T/'reports/pilot_process.json',dict(controller_pid=os.getpid(),worker_pid=p.pid,gpu=gpu,time=time.time()))
 for _ in range(240):
  if p.poll() is not None:raise RuntimeError('Resident launch failed; inspect runtime/worker.log')
  try:
   worker=identity()
   if worker['status']=='ready':break
  except (OSError,ValueError,KeyError,RuntimeError):pass
  time.sleep(2)
 else:raise TimeoutError('Resident startup timeout; inspect identity before any retry')
else:reserve(existing=worker)
if '--reset' in sys.argv:
 script=T/'code/repairs/reset_attempt.py'
 receipt=execute('maintenance',script=script.name,sha256=__import__('hashlib').sha256(script.read_bytes()).hexdigest())
 if receipt['status']!='ok':raise RuntimeError(receipt['error'])
if not (R/'scene_initialized.json').exists():
 receipt=execute('initialize',source='clean/episode000');atomic(T/'reports/pilot_initialization.json',receipt)
 if receipt['status']!='ok':raise RuntimeError(receipt['error'])
 atomic(R/'scene_initialized.json',dict(source='clean/episode000',worker=identity(),time=time.time()))
worker=identity()
with (C/'resources/admission.lock').open('a') as admission:
 fcntl.flock(admission,fcntl.LOCK_EX)
 row=json.load(open(T/'reports/resource_reservation.json'))
 row['processes']=[dict(role='controller',pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21]),dict(role='resident_worker',pid=worker['pid'],start_ticks=worker['start_ticks'])];row['updated_at']=time.time()
 atomic(C/'resources/reservations'/f"{row['reservation_id']}.json",row);atomic(T/'reports/resource_reservation.json',row)
 with (C/'maintenance.lock').open('a') as maintenance:
  fcntl.flock(maintenance,fcntl.LOCK_EX)
  p=C/'claims/ICL013/owner.json';owner=json.load(open(p));assert owner['claim_id']==claim['claim_id']
  owner.update(status='pilot_collecting',updated_at=time.time(),worker_pid=worker['pid'],worker_start_ticks=worker['start_ticks'],worker_token=worker['token'],controller_pid=os.getpid());atomic(p,owner)
attempt='clean_episode000_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+uuid.uuid4().hex[:6]
receipt=execute('collect',attempt=attempt);atomic(T/'reports/pilot_receipt.json',receipt)
print(json.dumps(dict(attempt=attempt,receipt=receipt),indent=2),flush=True)
if receipt['status']!='ok':raise SystemExit(2)
