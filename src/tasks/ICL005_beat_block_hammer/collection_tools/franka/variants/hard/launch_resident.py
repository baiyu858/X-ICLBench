"""Shared atomic admission and task-owned process supervision."""
import fcntl,json,os,socket,subprocess,time,uuid
from pathlib import Path
from gpu_accounting import materialized_mib
T=Path(__file__).resolve().parents[1];R=T/'runtime';C=Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination')
owner=json.loads((T/'reports/owner.json').read_text());controller=(R/'launcher.lock').open('a');fcntl.flock(controller,fcntl.LOCK_EX|fcntl.LOCK_NB)
def save(p,d):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2,default=str)+'\n');q.replace(p)
def space():return {n:dict(available_bytes=(v:=os.statvfs(p)).f_bavail*v.f_frsize,free_inodes=v.f_favail,path=p) for n,p in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]}
def allocated_since(root,created):
 values={};device=T.stat().st_dev
 for p in root.rglob('*'):
  if p.is_symlink() or not p.is_file():continue
  s=p.stat()
  if s.st_dev==device and s.st_ctime>=created:values[(s.st_dev,s.st_ino)]=s.st_blocks*512
 return sum(values.values())
with (C/'resources/admission.lock').open('a') as f:
 fcntl.flock(f,fcntl.LOCK_EX)
 assert json.loads((C/'claims/ICL005/owner.json').read_text())['claim_id']==owner['claim_id']
 assert json.loads((T/'reports/asset_closure.json').read_text())['passed']
 resources=space();current=[];outstanding=0;accounting=[]
 for p in (C/'resources/reservations').glob('*.json'):
  d=json.loads(p.read_text())
  if d.get('status') in ['released','completed','cancelled']:continue
  current.append(d)
  for item in d.get('storage',[]):
   allocated=allocated_since(Path(item['path']),d.get('created_at',d.get('created_unix',0)))
   reserved=item.get('reserved_bytes',item.get('remaining_bytes',0));pending=min(item.get('remaining_bytes',reserved),max(0,reserved-allocated));outstanding+=pending
   accounting.append(dict(task_id=d.get('task_id'),reserved_bytes=reserved,materialized_bytes=allocated,pending_bytes=pending))
 resource_policy=json.loads((T/'configs/resource_policy.json').read_text());minimum=resource_policy['data_admission_bytes']/2**30;budget=resource_policy['episode_peak_budget_bytes']  # Existing 752MiB cache reused; sample attempt was 168MiB, allow >3x
 gate=dict(resources=resources,data_minimum_GiB=minimum,own_peak_budget_bytes=budget,other_pending_bytes=outstanding,accounting=accounting,passed=resources['system']['available_bytes']>=4*2**30 and resources['data']['available_bytes']-outstanding>=max(minimum*2**30,2.5*2**30+budget) and resources['fs']['free_inodes']>=5000)
 save(T/'reports/resource_admission.json',gate)
 if not gate['passed']:raise SystemExit('Resource admission pending: '+json.dumps(gate))
 gpus=[line.split(', ') for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines()]
 observed={}
 for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True).strip().splitlines():
  pid,uid,memory=[s.strip() for s in line.split(',')]
  if memory.isdigit():observed[(int(pid),uid)]=max(observed.get((int(pid),uid),0),int(memory))
 pending_gpu={g[1]:0 for g in gpus}
 for d in current:
  if d.get('task_id')=='ICL005':raise RuntimeError('ICL005 already reserved')
  for uid,budget_gpu in d.get('gpu_memory_mib',{}).items():
   materialized=materialized_mib(d,uid,observed)
   pending_gpu[uid]=pending_gpu.get(uid,0)+max(0,budget_gpu-materialized)
 gpu=max(gpus,key=lambda g:int(g[2])-pending_gpu[g[1]])
 gpu_budget=int(resource_policy.get('gpu_peak_budget_mib',29271))
 if int(gpu[2])-pending_gpu[gpu[1]]<gpu_budget:
  gate.update(passed=False,reason='Insufficient GPU memory for measured resident peak',gpu_budget_mib=gpu_budget,gpu_free_mib=int(gpu[2]),gpu_pending_mib=pending_gpu[gpu[1]],gpu_uuid=gpu[1]);save(T/'reports/resource_admission.json',gate);raise SystemExit('GPU resource wait: '+json.dumps(gate))
 reservation=dict(reservation_id='ICL005_'+uuid.uuid4().hex,task_id='ICL005',claim_id=owner['claim_id'],hostname=socket.gethostname(),status='reserved',created_unix=time.time(),gpu_index=int(gpu[0]),gpu_uuid=gpu[1],gpu_memory_mib={gpu[1]:gpu_budget},storage=[dict(path=str(T),reserved_bytes=budget,remaining_bytes=budget)],processes=[],admission=gate)
 p=C/'resources/reservations'/(reservation['reservation_id']+'.json');save(p,reservation);save(T/'reports/resource_reservation.json',reservation)
env=os.environ.copy();env['ICL005_GPU']=gpu[0]
with (R/'worker.log').open('a') as log:child=subprocess.Popen(['bash',str(T/'code/start.sh')],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
reservation.update(status='active',worker_pid=child.pid,processes=[dict(pid=child.pid,start_ticks=Path(f'/proc/{child.pid}/stat').read_text().split()[21])]);save(p,reservation);save(T/'reports/resource_reservation.json',reservation)
print(json.dumps(dict(worker_pid=child.pid,gpu=gpu[0],reservation_id=reservation['reservation_id'])),flush=True)
gpu_pressure_since=None;gpu_pressure_samples=0
while child.poll() is None:
 # Task-local policy is re-read so a supervised live worker adopts updates.
 policy=json.loads((T/'configs/resource_policy.json').read_text())
 low_water=int(policy['data_runtime_low_water_bytes'])
 resources=space()
 gpu_free={a.strip():int(b.strip()) for a,b in (line.split(',') for line in subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).splitlines())}[reservation['gpu_uuid']]
 if gpu_free<policy.get('gpu_runtime_low_water_mib',2048):
  if gpu_pressure_since is None:gpu_pressure_since=time.monotonic()
  gpu_pressure_samples+=1
 else:gpu_pressure_since=None;gpu_pressure_samples=0
 gpu_stop=gpu_free==0 or (gpu_pressure_samples>=2 and time.monotonic()-gpu_pressure_since>=2)
 save(T/'reports/live_resources.json',dict(time=time.time(),resources=resources,pid=child.pid,gpu_free_mib=gpu_free,gpu_pressure_samples=gpu_pressure_samples))
 if gpu_stop or resources['system']['available_bytes']<policy['system_minimum_bytes'] or resources['data']['available_bytes']<low_water or resources['fs']['free_inodes']<policy['fs_minimum_inodes']:
  save(T/'reports/resource_stop.json',dict(time=time.time(),resources=resources,worker=reservation['processes'][0],gpu_free_mib=gpu_free,gpu_pressure_samples=gpu_pressure_samples,policy=policy));child.terminate();break
 time.sleep(5)
try:child.wait(timeout=30)
except subprocess.TimeoutExpired:child.kill();child.wait()
with (C/'resources/admission.lock').open('a') as f:
 fcntl.flock(f,fcntl.LOCK_EX);reservation.update(status='released',released_unix=time.time(),exit_code=child.returncode);save(p,reservation);save(T/'reports/resource_reservation.json',reservation)
