"""Shared atomic admission and task-owned process supervision."""
import fcntl,json,os,socket,subprocess,time,uuid
from pathlib import Path
T=Path(__file__).resolve().parents[1];R=T/'runtime';C=Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination')
owner=json.loads((T/'reports/owner.json').read_text());controller=(R/'controller.lock').open('a');fcntl.flock(controller,fcntl.LOCK_EX|fcntl.LOCK_NB)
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
 minimum=float(os.environ.get('ICL005_DATA_MIN_GIB','5'));budget=int(1.25*2**30)
 gate=dict(resources=resources,data_minimum_GiB=minimum,own_peak_budget_bytes=budget,other_pending_bytes=outstanding,accounting=accounting,passed=resources['system']['available_bytes']>=4*2**30 and resources['data']['available_bytes']-outstanding>=minimum*2**30+budget and resources['fs']['free_inodes']>=5000)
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
   materialized=0
   for proc in d.get('processes',[]):
    p=Path('/proc')/str(proc['pid'])/'stat'
    if p.exists() and p.read_text().split()[21]==str(proc.get('start_ticks')):materialized+=observed.get((int(proc['pid']),uid),0)
   pending_gpu[uid]=pending_gpu.get(uid,0)+max(0,budget_gpu-materialized)
 gpu=max(gpus,key=lambda g:int(g[2])-pending_gpu[g[1]])
 if int(gpu[2])-pending_gpu[gpu[1]]<14000:raise RuntimeError('Insufficient GPU memory')
 reservation=dict(reservation_id='ICL005_'+uuid.uuid4().hex,task_id='ICL005',claim_id=owner['claim_id'],hostname=socket.gethostname(),status='reserved',created_unix=time.time(),gpu_index=int(gpu[0]),gpu_uuid=gpu[1],gpu_memory_mib={gpu[1]:14000},storage=[dict(path=str(T),reserved_bytes=budget,remaining_bytes=budget)],processes=[],admission=gate)
 p=C/'resources/reservations'/(reservation['reservation_id']+'.json');save(p,reservation);save(T/'reports/resource_reservation.json',reservation)
env=os.environ.copy();env['ICL005_GPU']=gpu[0]
with (R/'worker.log').open('a') as log:child=subprocess.Popen(['bash',str(T/'code/start.sh')],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
reservation.update(status='active',worker_pid=child.pid,processes=[dict(pid=child.pid,start_ticks=Path(f'/proc/{child.pid}/stat').read_text().split()[21])]);save(p,reservation);save(T/'reports/resource_reservation.json',reservation)
print(json.dumps(dict(worker_pid=child.pid,gpu=gpu[0],reservation_id=reservation['reservation_id'])),flush=True)
while child.poll() is None:
 resources=space();save(T/'reports/live_resources.json',dict(time=time.time(),resources=resources,pid=child.pid))
 if resources['system']['available_bytes']<4*2**30 or resources['data']['available_bytes']<minimum*2**30 or resources['fs']['free_inodes']<5000:
  save(T/'reports/resource_stop.json',dict(time=time.time(),resources=resources));child.terminate();break
 time.sleep(5)
try:child.wait(timeout=30)
except subprocess.TimeoutExpired:child.kill();child.wait()
with (C/'resources/admission.lock').open('a') as f:
 fcntl.flock(f,fcntl.LOCK_EX);reservation.update(status='released',released_unix=time.time(),exit_code=child.returncode);save(p,reservation);save(T/'reports/resource_reservation.json',reservation)
