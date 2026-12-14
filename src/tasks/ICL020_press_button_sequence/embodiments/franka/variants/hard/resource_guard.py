"""Use the active host-wide admission domain; keep all new bulk writes in pool."""
import fcntl,json,os,time,subprocess,socket
from pathlib import Path
T=Path(__file__).resolve().parents[1];C=Path('/root/autodl-tmp/ljx-f/tasks/ICL057_play_Xylophone_38084/coordination_38084');P=Path('/root/icl_runtime_pool')/T.name;POOL=P.parent;G=2**30
PEAK=int(1.6*G);DATA_PEAK=32*2**20;GPU_PEAK=22*1024

def atomic(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def identity(pid):
 try:
  s=Path(f'/proc/{pid}/stat').read_text().split();return s[21] if s[2] not in ['Z','X'] else None
 except OSError:return None

def allocated(root,since=0):
 seen={}
 if not root.exists():return 0
 for p in root.rglob('*'):
  try:
   if p.is_symlink() or not p.is_file():continue
   s=p.stat()
   if s.st_dev==root.stat().st_dev and s.st_ctime>=since:seen[s.st_dev,s.st_ino]=s.st_blocks*512
  except FileNotFoundError:pass
 return sum(seen.values())

def reserve(check_only=False):
 with (C/'resources/admission.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);res={n:dict(path=p,available_bytes=(s:=os.statvfs(p)).f_bavail*s.f_frsize,free_inodes=s.f_favail,device=Path(p).stat().st_dev) for n,p in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]};pending={'system':0,'data':0};account=[];gpu_pending=0
  gpu_lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines();usage={}
  for line in gpu_lines:
   pid,m=[v.strip() for v in line.split(',')]
   if m.isdigit():usage[int(pid)]=max(usage.get(int(pid),0),int(m))
  for q in (C/'resources/reservations').glob('*.json'):
   d=json.loads(q.read_text())
   if d.get('task_id')=='ICL020' or d.get('status') in ['released','completed','cancelled']:continue
   for item in d.get('storage',[]):
    path=Path(item['path'])
    if not path.exists():continue
    materialized=allocated(path,d.get('created_unix',d.get('created_at',0)));budget=item.get('reserved_bytes',item.get('remaining_bytes',0));remaining=min(item.get('remaining_bytes',budget),max(0,budget-materialized));dev=path.stat().st_dev
    for name in pending:
     if res[name]['device']==dev:pending[name]+=remaining
    account.append(dict(record=str(q),path=str(path),materialized=materialized,pending=remaining))
   actual=sum(usage.get(p.get('pid'),0) for p in d.get('processes',[]));gpu_pending+=max(0,max(d.get('gpu_memory_mib',{}).values(),default=0)-actual)
  gpu_free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])-gpu_pending
  cg=Path('/sys/fs/cgroup');ram=int((cg/'memory.max').read_text())-int((cg/'memory.current').read_text());used=allocated(POOL);errors=[]
  if res['system']['available_bytes']-pending['system']-PEAK<5*G:errors.append('system 5GiB floor')
  if used+pending['system']+PEAK>15*G:errors.append('pool 15GiB cap')
  if res['data']['available_bytes']-pending['data']-DATA_PEAK<0:errors.append('data actual residual peak plus other pending reservations')
  if res['fs']['free_inodes']<5000:errors.append('FS inode floor')
  if gpu_free<GPU_PEAK:errors.append('GPU pending peak')
  if ram<32*G:errors.append('RAM 32GiB floor')
  proof=dict(storage_policy='20261124 system pool shared 15GiB; system free 5GiB; data residual metadata only',own_pool_peak_bytes=PEAK,own_data_peak_bytes=DATA_PEAK,time=time.time(),resources=res,pending=pending,accounting=account,pool_realpath=str(POOL.resolve()),pool_device=POOL.stat().st_dev,pool_allocated=used,pool_cap=15*G,system_floor=5*G,gpu_effective_free_mib=gpu_free,gpu_peak_mib=GPU_PEAK,ram_free_bytes=ram,errors=errors,passed=not errors);atomic(T/'reports/latest_admission.json',proof)
  if errors:raise RuntimeError('RESOURCE_WAIT '+str(errors))
  if check_only:return 0,proof
  owner=json.loads((T/'reports/owner.json').read_text());d=dict(reservation_id='ICL020_'+owner['claim_id'],task_id='ICL020',claim_id=owner['claim_id'],status='active',hostname=socket.gethostname(),created_unix=time.time(),storage=[dict(path=str(P),reserved_bytes=allocated(P)+PEAK,remaining_bytes=PEAK),dict(path=str(T),reserved_bytes=allocated(T)+DATA_PEAK,remaining_bytes=DATA_PEAK)],gpu_memory_mib={'GPU-13dbeccc-c750-b979-aea7-3383c7300ef3':GPU_PEAK},processes=[dict(pid=os.getpid(),start_ticks=identity(os.getpid()))]);atomic(T/'reports/resource_reservation.json',d);atomic(C/'resources/reservations'/(d['reservation_id']+'.json'),d)
  return 0,d
