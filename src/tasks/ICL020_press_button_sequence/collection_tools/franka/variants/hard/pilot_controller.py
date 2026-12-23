"""One recoverable pilot, waiting for readiness and shared resources; no batch expansion."""
import fcntl,json,os,subprocess,time,uuid,signal,shutil,hashlib
from pathlib import Path
from resource_guard import T,C,P,POOL,G,reserve,atomic,identity,allocated
R=T/'runtime';lock=(R/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
worker=None
owner=json.loads((T/'reports/owner.json').read_text());owner.update(pid=os.getpid(),start_ticks=identity(os.getpid()));atomic(T/'reports/owner.json',owner);atomic(C/'claims/ICL020/owner.json',owner)
def status(phase,**kw):
 d=dict(phase=phase,time=time.time(),controller_pid=os.getpid(),controller_start_ticks=identity(os.getpid()),source='/nas/ouziyi/datasets/sim/ICL020_press_button_sequence/hard/slot_000_attempt_01',**kw);atomic(R/'pilot_status.json',d);atomic(T/'reports/batch_progress.json',d);print(json.dumps(d),flush=True)
def monitor():
 system=os.statvfs('/');data=os.statvfs('/root/autodl-tmp');fs=os.statvfs('/root/autodl-fs')
 low=system.f_bavail*system.f_frsize<5*G+64*2**20 or data.f_bavail*data.f_frsize<64*2**20 or allocated(POOL)>15*G or fs.f_favail<5000
 if not low:return
 os.killpg(worker.pid,signal.SIGSTOP)
 while True:
  status('resource_wait_paused',worker_pid=worker.pid,reason='real mount storage low; writers stopped')
  try:reserve(check_only=True);break
  except RuntimeError as e:
   if 'RESOURCE_WAIT' not in str(e):raise
   time.sleep(45)
 os.killpg(worker.pid,signal.SIGCONT)
 status('resource_resumed',worker_pid=worker.pid)
def assets_ready():
 p=T/'reports/user_exceptions.json';original=T/'assets/stand/Image_0.png'
 if not original.is_file() and not p.is_file():return False
 if p.is_file():assert any(e['asset']=='/home/kaslensu/Desktop/textures/Image_0.png' for e in json.loads(p.read_text())['exceptions'])
 return True
try:
 assert (T/'reports/session_refresh.json').is_file(),'Current NAS refresh required before starting pilot'
 while True:
  if not assets_ready():
   reasons=[]
   try:reserve(check_only=True)
   except RuntimeError as e:reasons.append(str(e))
   status('waiting_missing_stand_texture_decision',resource_reasons=reasons);time.sleep(45);continue
  try:gpu,res=reserve();break
  except RuntimeError as e:
   if 'RESOURCE_WAIT' not in str(e):raise
   status('waiting_resources',reason=str(e));time.sleep(45)
 status('starting_resident')
 env=os.environ.copy();env['ICL020_GPU']=str(gpu)
 log=(T/'logs/resident.log').open('a');worker=subprocess.Popen(['bash',str(T/'code/activate_run.sh'),str(T/'code/resident_worker.py')],cwd=T,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 res['processes'].append(dict(pid=worker.pid,start_ticks=identity(worker.pid),role='resident'));atomic(T/'reports/resource_reservation.json',res);atomic(C/'resources/reservations'/(res['reservation_id']+'.json'),res)
 while True:
  monitor();assert worker.poll() is None,'resident exited'
  p=R/'worker.json'
  if p.exists():
   d=json.loads(p.read_text())
   if d['pid']==worker.pid and d['status']=='ready':break
  time.sleep(2)
 out=P/'attempts'/('pilot_hard000_'+uuid.uuid4().hex[:8]);cmd=dict(id=uuid.uuid4().hex,case_id=75,out=str(out),created_at=time.time());atomic(R/'command.json',cmd);status('collecting',out=str(out),worker_pid=worker.pid)
 while True:
  monitor();assert worker.poll() is None,'resident exited'
  d=json.loads((R/'worker.json').read_text())
  if d['status']=='ready' and d.get('last_result',{}).get('command_id')==cmd['id']:break
  time.sleep(5)
 assert d['last_result']['status']=='ok',d
 status('validating',out=str(out));p=subprocess.run(['bash',str(T/'code/activate_run.sh'),str(T/'code/validate_episode.py'),str(out)],cwd=T,stdout=(T/'logs/pilot_validation.log').open('a'),stderr=subprocess.STDOUT,timeout=900);assert p.returncode==0,'validation failed'
 # The first sample must receive visual review before formal publication.
 status('sample_collected_awaiting_visual_review',out=str(out),worker_pid=worker.pid)
except BaseException as e:
 import traceback
 if worker and worker.poll() is None:
  os.killpg(worker.pid,signal.SIGSTOP)
 status('recoverable_diagnostic_hold',error=repr(e),traceback=traceback.format_exc(),out=str(out) if 'out' in globals() else None,worker_pid=worker.pid if worker else None)
 raise
