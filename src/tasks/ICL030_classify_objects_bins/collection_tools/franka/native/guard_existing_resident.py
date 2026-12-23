"""Reattach resource supervision to the existing resident; never launches a scene."""
from pathlib import Path
import fcntl,json,os,signal,time
B=Path(__file__).resolve().parents[1];R=B/'runtime';C=Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination/resources')
def save(p,d):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));os.replace(q,p)
def live(d):
 p=Path('/proc')/str(d['worker_pid'])/'stat'
 if not p.exists():return False
 s=p.read_text().split();return s[21]==d['worker_start_ticks'] and s[2] not in ('Z','X')
with (R/'controller.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 d=json.loads((B/'reports/resource_reservation.json').read_text());assert d['status']=='active' and live(d)
 save(R/'resource_guard.json',{'pid':os.getpid(),'worker_pid':d['worker_pid'],'start_ticks':Path('/proc/self/stat').read_text().split()[21],'time':time.time(),'mode':'existing worker only'})
 rp=C/'reservations'/(d['reservation_id']+'.json')
 while live(d):
  current=json.loads(rp.read_text());allocated={}
  for p in B.rglob('*'):
   if p.is_symlink() or not p.is_file():continue
   try:s=p.stat()
   except FileNotFoundError:continue
   if s.st_dev==B.stat().st_dev and s.st_ctime>=d['created_at']:allocated[(s.st_dev,s.st_ino)]=s.st_blocks*512
  rs={name:{'available_bytes':(s:=os.statvfs(path)).f_bavail*s.f_frsize,'free_inodes':s.f_favail} for name,path in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]}
  save(B/'reports/live_resources.json',{'time':time.time(),'resources':rs,'pid':d['worker_pid'],'guard_pid':os.getpid()})
  budget=sum(x.get('reserved_bytes',0) for x in current['storage']);reason=None
  if sum(allocated.values())>budget:reason='Own phase storage budget exceeded'
  if rs['system']['available_bytes']<4*2**30 or rs['data']['available_bytes']<5*2**30 or rs['fs']['free_inodes']<5000:reason='Shared physical resource floor reached'
  if reason:
   save(B/'reports/resource_stop.json',{'time':time.time(),'worker_pid':d['worker_pid'],'reason':reason,'resources':rs,'allocated_bytes':sum(allocated.values()),'budget_bytes':budget});os.kill(d['worker_pid'],signal.SIGTERM)
   for _ in range(30):
    if not live(d):break
    time.sleep(1)
   if live(d):os.kill(d['worker_pid'],signal.SIGKILL)
   break
  time.sleep(5)
 if not live(d):
  with (C/'admission.lock').open('a') as admission:
   fcntl.flock(admission,fcntl.LOCK_EX);current=json.loads(rp.read_text());current.update(status='released',released_unix=time.time(),release_reason='Detached guard verified resident stopped');save(rp,current);save(B/'reports/resource_reservation.json',current)
