"""Single owned resident Isaac app; at most one active scene."""
import os,sys,time,json,traceback,fcntl,hashlib,uuid
from pathlib import Path
T=Path(__file__).resolve().parents[1];R=T/'runtime';sys.path[:0]=[str(T/'code'),'/autodl-fs/data/kangning']
lock=(R/'resident.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
owner=json.loads((T/'reports/owner.json').read_text());C=Path('/root/autodl-tmp/ljx-f/tasks/ICL057_play_Xylophone_38084/coordination_38084');assert json.loads((C/'claims/ICL050/owner.json').read_text())['claim_id']==owner['claim_id']
reservation=json.loads((T/'reports/resource_reservation.json').read_text());assert reservation['status']=='active'
token=uuid.uuid4().hex
def state(status,**kw):
 d=dict(status=status,pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],time=time.time(),token=token,claim_id=owner['claim_id'],**kw);q=R/'worker.tmp';q.write_text(json.dumps(d,indent=2));q.replace(R/'worker.json')
with (C/'resources/admission.lock').open('a') as rlock:
 fcntl.flock(rlock,fcntl.LOCK_EX)
 reservation['processes']=[dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21])]
 reservation['updated_at']=time.time()
 for rp in [T/'reports/resource_reservation.json',C/'resources/reservations'/(reservation['reservation_id']+'.json')]:
  tmp=rp.with_suffix('.tmp');tmp.write_text(json.dumps(reservation,indent=2));tmp.replace(rp)
state('launching');start=time.monotonic()
from icl061_launch import launch_app
app=launch_app(Path(os.environ['ROBODOJO_ROOT']),int(os.environ['ICL050_GPU']),Path('/root/icl_runtime_pool/ICL050_arrange_largest_number/logs/kit.log'))
import run_franka
run_franka.RESIDENT_APP=app
state('ready',launch_s=time.monotonic()-start)
while app.is_running():
 cmd=R/'command.py'
 if cmd.exists():
  code=cmd.read_bytes();cmd.unlink();state('executing',command_sha256=hashlib.sha256(code).hexdigest())
  try:exec(compile(code,str(cmd),'exec'),globals());result=dict(status='ok')
  except BaseException as exc:traceback.print_exc();result=dict(status='error',error=repr(exc),traceback=traceback.format_exc())
  result['command_sha256']=hashlib.sha256(code).hexdigest()
  (R/'last_result.json').write_text(json.dumps(result,indent=2));state('ready',last_result=result)
 else:app.update();time.sleep(.1)
