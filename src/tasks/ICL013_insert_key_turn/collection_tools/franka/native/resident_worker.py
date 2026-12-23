"""One task-owned resident and one active scene. Request IDs reject stale ready files."""
import os,sys,time,json,traceback,uuid,fcntl,hashlib
from pathlib import Path
TASK=Path(__file__).resolve().parents[1];RUNTIME=TASK/'runtime';RUNTIME.mkdir(exist_ok=True)
lock=(RUNTIME/'resident.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
TOKEN=uuid.uuid4().hex;START_TICKS=Path('/proc/self/stat').read_text().split()[21];start=time.monotonic()
sys.path[:0]=[str(TASK/'code'),'/autodl-fs/data/kangning']
def save(name,d):
 p=RUNTIME/name;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,default=str));os.replace(tmp,p)
def status(state,**kw):save('worker.json',dict(pid=os.getpid(),start_ticks=START_TICKS,token=TOKEN,status=state,time=time.time(),**kw))
status('launching')
from icl059_launch import launch_app
app=launch_app(Path(os.environ['ROBODOJO_ROOT']),int(os.environ['ICL013_GPU']),RUNTIME/'kit.log')
status('ready',launch_s=time.monotonic()-start)
control=None;poisoned=False
while app.is_running():
 request=RUNTIME/'request.json'
 if not request.exists():time.sleep(.2);continue
 data=json.loads(request.read_text());request.unlink();began=time.monotonic();status('busy',request=data)
 try:
  if data['worker_token']!=TOKEN:raise RuntimeError('Stale worker token')
  if poisoned:raise RuntimeError('Poisoned context latched; controlled rebuild required')
  if data['op']=='initialize':
   if control is not None:raise RuntimeError('Scene already active; reuse it')
   source_case=data.get('source','clean/episode000');exec(compile((TASK/'code/initialize_scene.py').read_text(),str(TASK/'code/initialize_scene.py'),'exec'),globals())
   from key_control import KeyControl
   control=KeyControl(globals());result={'initialized':True,'source':source_case}
  elif data['op']=='collect':
   if control is None:raise RuntimeError('Initialize first')
   if control.report.get('status') in ['failed','candidate']:raise RuntimeError('Previous attempt must be inspected and reset before retry')
   out=TASK/'attempts'/data['attempt'];error=None
   try:control.begin_recording(out);control.run_task()
   except Exception as e:error=repr(e);traceback.print_exc()
   finally:
    if control.capture:control.finish_recording(error)
   if error:raise RuntimeError(error)
   result=control.report
  elif data['op']=='maintenance':
   if control is not None and control.capture:raise RuntimeError('Cannot repair during capture')
   script=(TASK/'code/repairs'/data['script']).resolve()
   if not script.is_relative_to((TASK/'code/repairs').resolve()):raise ValueError('Repair script outside task')
   raw=script.read_bytes()
   if hashlib.sha256(raw).hexdigest()!=data['sha256']:raise ValueError('Repair code identity mismatch')
   exec(compile(raw,str(script),'exec'),globals());result={'repair':str(script),'sha256':data['sha256']}
  elif data['op']=='status':result=dict(scene_active=control is not None,poisoned=poisoned)
  else:raise ValueError('Unknown operation')
  receipt=dict(status='ok',result=result)
 except BaseException as e:
  trace=traceback.format_exc();print(trace,flush=True);receipt=dict(status='error',error=repr(e),traceback=trace)
  if any(s in str(e) for s in ['Poisoned','CUDA','PhysX']):poisoned=True
 receipt.update(request_id=data['request_id'],worker_token=TOKEN,pid=os.getpid(),start_ticks=START_TICKS,elapsed_s=time.monotonic()-began)
 save('receipt.json',receipt);status('poisoned' if poisoned else 'ready',last_request=data['request_id']);print('ICL013_RECEIPT',json.dumps(receipt),flush=True)
