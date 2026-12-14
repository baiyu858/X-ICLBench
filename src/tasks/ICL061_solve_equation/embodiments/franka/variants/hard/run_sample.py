"""One task controller, one resident, one serial source candidate."""
import os,sys,json,time,uuid,socket,fcntl,subprocess
from pathlib import Path
B=Path(__file__).resolve().parents[1];R=B/'runtime';C=Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination')
lock=(R/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def atomic(p,d):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2,default=str));os.replace(q,p)
assert json.loads((B/'reports/dependency_closure.json').read_text())['complete']
assert json.loads((B/'reports/hard_assets_resolution.json').read_text())['status']=='complete'
claim_path=C/'claims/ICL061/owner.json'
with (C/'maintenance.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if claim_path.exists():
  claim=json.loads(claim_path.read_text());local=json.loads((B/'reports/claim.json').read_text());assert claim['claim_id']==local['claim_id']
 else:
  claim_path.parent.mkdir();claim=dict(task_id='ICL061',claim_id=uuid.uuid4().hex,session_id=uuid.uuid4().hex,host=socket.gethostname(),owner='user_authorized_current_codex',status='preparing_hard_sample',acquired_at=time.time(),project_root=str(B),pid=os.getpid());atomic(claim_path,claim);atomic(B/'reports/claim.json',claim)
sys.path.insert(0,str(B.parent/'ICL013_insert_key_turn/code'))
from reservation_accounting import unmaterialized
with (C/'resources/admission.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 res={name:dict(available_bytes=os.statvfs(p).f_bavail*os.statvfs(p).f_frsize,free_inodes=os.statvfs(p).f_favail) for name,p in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]}
 reserved_gpu={};pending=0
 for p in (C/'resources/reservations').glob('*.json'):
  d=json.loads(p.read_text())
  if d.get('status') in ['released','completed'] or d.get('task_id')=='ICL061':continue
  pending+=unmaterialized(d,B.stat().st_dev)[0]
  for u,m in d.get('gpu_memory_mib',{}).items():reserved_gpu[u]=reserved_gpu.get(u,0)+m
 gpus=[]
 for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True).splitlines():
  i,u,m=[x.strip() for x in line.split(',')];gpus.append((int(m)-reserved_gpu.get(u,0),int(i),u))
 gpus.sort(reverse=True);available,gpu,uid=gpus[0]
 if (R/'worker.json').exists():
  existing=json.loads((R/'worker.json').read_text());stat=Path('/proc')/str(existing['pid'])/'stat'
  assert stat.exists() and stat.read_text().split()[21]==existing['start_ticks'] and existing['status']=='ready'
  current_gpu=json.loads((B/'reports/sample_process.json').read_text())['gpu']
  available,gpu,uid=next(x for x in gpus if x[1]==current_gpu)
 errors=[]
 if res['system']['available_bytes']<4*2**30:errors.append('system <4 GiB')
 if res['data']['available_bytes']-pending<5*2**30:errors.append('data startup headroom <5 GiB')
 if res['fs']['free_inodes']<5000:errors.append('FS inodes <5000')
 if available<18*1024:errors.append('GPU capacity <18 GiB after reservations')
 free_ram=int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text())
 if free_ram<18*2**30:errors.append('cgroup memory headroom <18 GiB')
 gate=dict(passed=not errors,errors=errors,resources=res,pending_other_storage_bytes=pending,gpu_candidates=gpus,cgroup_free_bytes=free_ram,time=time.time());atomic(B/'reports/sample_admission.json',gate)
 if errors:raise RuntimeError(str(errors))
 rp=B/'reports/resource_reservation.json'
 reservation=json.loads(rp.read_text()) if rp.exists() else dict(task_id='ICL061',reservation_id='ICL061_'+uuid.uuid4().hex,created_at=time.time())
 reservation.update(status='sample_reserved',host=socket.gethostname(),gpu_memory_mib={uid:16*1024},storage=[dict(path=str(B),device=B.stat().st_dev,reserved_bytes=1024**3,remaining_bytes=1024**3)],processes=[dict(role='controller',pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21])],updated_at=time.time());atomic(rp,reservation);atomic(C/'resources/reservations'/(reservation['reservation_id']+'.json'),reservation)
worker_path=R/'worker.json'
if worker_path.exists():
 worker=json.loads(worker_path.read_text());pid=worker['pid'];actual=Path('/proc')/str(pid)/'stat'
 assert actual.exists() and actual.read_text().split()[21]==worker['start_ticks'],'Stale resident marker; inspect before rebuild'
else:
 env=os.environ.copy();env['ICL061_GPU']=str(gpu)
 command='source configs/activate.sh && exec "$ROBODOJO_PYTHON" -u code/resident_worker.py'
 out=(R/'worker.log').open('ab',buffering=0);child=subprocess.Popen(['bash','-c',command],cwd=B,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
 atomic(B/'reports/sample_process.json',dict(pid=child.pid,gpu=gpu,started=time.time()))
 for _ in range(50):
  if child.poll() is not None:raise RuntimeError('Resident exited at startup')
  if worker_path.exists():break
  time.sleep(.2)
 worker=json.loads(worker_path.read_text())
attempt='hard_episode000_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+uuid.uuid4().hex[:6]
request=dict(op='collect',case='hard:000',arm='left',attempt=attempt,request_id=uuid.uuid4().hex,token=worker['token'])
atomic(R/'request.json',request);atomic(B/'reports/active_sample.json',request)
reservation['processes'].append(dict(role='resident',pid=worker['pid'],start_ticks=worker['start_ticks']));atomic(B/'reports/resource_reservation.json',reservation)
with (C/'resources/admission.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);atomic(C/'resources/reservations'/(reservation['reservation_id']+'.json'),reservation)
print('SAMPLE_STARTED',json.dumps(request),flush=True)
while True:
 p=R/'receipt.json'
 if p.exists():
  receipt=json.loads(p.read_text())
  if receipt['request_id']==request['request_id']:atomic(B/'reports/sample_receipt.json',receipt);print(json.dumps(receipt,indent=2),flush=True);break
 if not (Path('/proc')/str(worker['pid'])).exists():raise RuntimeError('Resident exited; inspect logs')
 time.sleep(2)
