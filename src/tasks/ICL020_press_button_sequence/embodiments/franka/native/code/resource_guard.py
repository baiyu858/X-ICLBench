"""Shared admission lock; actual foreign loads and pending reservations both count."""
import os,sys,json,time,socket,subprocess,fcntl
from pathlib import Path
T=Path(__file__).resolve().parents[1];C=Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination')
from reservation_accounting import unmaterialized
from gpu_reservation_accounting import pending_reservation
def atomic(p,d):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def identity(pid):
 try:
  s=Path(f'/proc/{pid}/stat').read_text().split();return s[21] if s[2] not in ['Z','X'] else None
 except OSError:return None
def reserve():
 claim=json.loads((T/'reports/claim.json').read_text())
 with (C/'resources/admission.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  assert json.loads((C/'claims/ICL020/owner.json').read_text())['claim_id']==claim['claim_id']
  usage={};pending_gpu={};pending_disk=0;details=[];credited=set();device=T.stat().st_dev
  for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines():
   p,u,m=[z.strip() for z in line.split(',')]
   if m.isdigit():usage[(int(p),u)]=max(usage.get((int(p),u),0),int(m))
  for p in (C/'resources/reservations').glob('*.json'):
   d=json.loads(p.read_text())
   if d.get('task_id')=='ICL020' or d.get('status') in ['released','completed']:continue
   v,info=unmaterialized(d,device);pending_disk+=v;details.extend(info)
   extra,info=pending_reservation(d,usage,credited)
   for u,m in extra.items():pending_gpu[u]=pending_gpu.get(u,0)+m
  resources={}
  for name,path in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]:
   s=os.statvfs(path);resources[name]=dict(available_bytes=s.f_bavail*s.f_frsize,free_inodes=s.f_favail)
  errors=[]
  if resources['system']['available_bytes']<4*2**30:errors.append('system below 4 GiB')
  if resources['data']['available_bytes']-pending_disk<5*2**30:errors.append('data below 5 GiB after pending reservations')
  if resources['fs']['free_inodes']<5000:errors.append('FS free inode below 5000')
  gpus=[]
  for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True).splitlines():
   i,u,m=[z.strip() for z in line.split(',')];gpus.append((int(m)-pending_gpu.get(u,0),int(i),u))
  gpus.sort(reverse=True);free,index,uid=gpus[0]
  worker=T/'runtime/worker.json'
  resident=None
  if worker.exists():
   resident=json.loads(worker.read_text())
   if identity(resident['pid'])==resident['start_ticks']:
    env=Path(f"/proc/{resident['pid']}/environ").read_bytes().split(b'\0');physical=int(next(v.split(b'=',1)[1] for v in env if v.startswith(b'ICL020_GPU=')))
    free,index,uid=next(g for g in gpus if g[1]==physical);free+=usage.get((resident['pid'],uid),0)
  if free<16*1024:errors.append('GPU effective free below 16 GiB')
  proof=dict(time=time.time(),resources=resources,pending_other_storage=pending_disk,storage_accounting=details,gpu_effective=gpus,errors=errors,passed=not errors)
  atomic(T/'reports/latest_admission.json',proof)
  if errors:raise RuntimeError('RESOURCE_WAIT '+str(errors))
  path=T/'reports/resource_reservation.json'
  d=json.loads(path.read_text()) if path.exists() else dict(task_id='ICL020',reservation_id='ICL020_'+claim['claim_id'],claim_id=claim['claim_id'],host=socket.gethostname(),created_at=time.time())
  d.update(status='reserved',updated_at=time.time(),storage=[dict(path=str(T),device=device,reserved_bytes=1536*2**20,remaining_bytes=1536*2**20)],gpu_memory_mib={uid:16*1024},physical_gpu_uuids=[uid],processes=[dict(pid=os.getpid(),start_ticks=identity(os.getpid()),role='controller')])
  if resident and identity(resident['pid'])==resident['start_ticks']:d['processes'].append(dict(pid=resident['pid'],start_ticks=resident['start_ticks'],role='resident'))
  atomic(path,d);atomic(C/'resources/reservations'/(d['reservation_id']+'.json'),d)
  return index,d
def launch():
 existing=T/'runtime/worker.json'
 if existing.exists():
  d=json.loads(existing.read_text())
  if identity(d['pid'])==d['start_ticks']:return d
 gpu,d=reserve()
 env=os.environ.copy();env['ICL020_GPU']=str(gpu)
 for key,suffix in [('ROBODOJO_KIT_PORTABLE_ROOT','kit'),('XDG_CACHE_HOME','xdg'),('CUDA_CACHE_PATH','cuda'),('TORCH_EXTENSIONS_DIR','torch'),('TMPDIR','tmp')]:
  p=T/'runtime/cache'/suffix;p.mkdir(parents=True,exist_ok=True);env[key]=str(p)
 log=(T/'logs/resident.log').open('a')
 p=subprocess.Popen(['bash',str(T/'code/activate_run.sh'),str(T/'code/resident_worker.py')],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 d.update(processes=[dict(pid=p.pid,start_ticks=identity(p.pid),role='resident')],updated_at=time.time())
 atomic(T/'reports/resource_reservation.json',d);atomic(C/'resources/reservations'/(d['reservation_id']+'.json'),d)
 print(json.dumps(dict(event='resident_started',pid=p.pid,gpu=gpu)))
if __name__=='__main__':launch()
