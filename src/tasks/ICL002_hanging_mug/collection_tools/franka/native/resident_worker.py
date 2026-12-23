"""One process owns the simulator and scene; episode commands reuse both."""
import fcntl,hashlib,json,os,sys,time,traceback,uuid
from pathlib import Path
TASK=Path(__file__).resolve().parents[1];RUNTIME=TASK/'runtime';RUNTIME.mkdir(exist_ok=True)
lock=(RUNTIME/'resident.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
TOKEN=uuid.uuid4().hex;START_TICKS=Path('/proc/self/stat').read_text().split()[21]
sys.path[:0]=[str(TASK/'code'),str(TASK/'code/project/native_tasks'),str(TASK/'code/project'),'/autodl-fs/data/kangning']
def save_file(name,d):
 p=RUNTIME/name;q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2,default=str));q.replace(p)
def status(state,**kw):save_file('worker.json',dict(pid=os.getpid(),start_ticks=START_TICKS,token=TOKEN,status=state,time=time.time(),**kw))
def resource_gate():
 import shutil
 values={k:dict(free_bytes=shutil.disk_usage(p).free,free_inodes=os.statvfs(p).f_favail) for k,p in [('system','/root'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]}
 save_file('resources.json',values)
 if values['system']['free_bytes']<4*2**30:raise RuntimeError('System disk below 4 GiB')
 minimum=float(os.environ.get('ICL002_DATA_MIN_GIB','5'))
 if values['data']['free_bytes']<minimum*2**30:raise RuntimeError(f'Data disk below {minimum} GiB startup margin')
 if values['fs']['free_inodes']<5000:raise RuntimeError('FS free inodes below 5000')
 return values
resource_gate();status('launching');began=time.monotonic()
from t04_launch import launch_app
app=launch_app(Path(os.environ['ROBODOJO_ROOT']),int(os.environ.get('ICL002_GPU','0')),RUNTIME/'kit.log')
status('ready',launch_s=time.monotonic()-began)
scope={'__name__':'icl002_resident_scene','__file__':str(TASK/'code/prepare_episode.py'),'app':app}
initialized=False;poisoned=False
def execute(name):
 p=TASK/'code'/name;exec(compile(p.read_bytes(),str(p),'exec'),scope)
while app.is_running():
 request=RUNTIME/'request.json'
 if not request.exists():time.sleep(.2);continue
 data=json.loads(request.read_text());request.unlink();began=time.monotonic();status('busy',request=data)
 try:
  if data['worker_token']!=TOKEN:raise RuntimeError('Stale worker token')
  if poisoned:raise RuntimeError('GPU context is unhealthy; rebuild required')
  if data['op']=='collect':
   resource_gate()
   if initialized:raise RuntimeError('Inspect first sample before switching or retrying the active scene')
   source=data.get('source','hard/episode000');out=TASK/'attempts'/data['attempt']
   sys.argv=['icl002','--config',str(TASK/'inputs/franka'/source/'scene.yml'),'--out',str(out),'--gpu',os.environ.get('ICL002_GPU','0'),'--side',data.get('side','left'),'--table-style',data.get('table_style','red_white_diamond'),'--asset-root',str(TASK/'assets/shared/base'),'--reuse-carry-plans']
   execute('prepare_episode.py');execute('initialize_scene.py');initialized=True;error=None
   try:execute('collect_episode.py')
   except BaseException as exc:
    error=repr(exc);scope['report'].update(status='failed',error=error,traceback=traceback.format_exc());scope['rc']=1;traceback.print_exc()
   finally:execute('finalize_episode.py')
   result={'output':str(scope['a'].out),'error':error,'accepted':scope['report'].get('accepted',False)}
  elif data['op']=='maintenance':
   p=(TASK/'code/repairs'/data['script']).resolve()
   if not p.is_relative_to((TASK/'code/repairs').resolve()):raise ValueError('Repair outside task')
   raw=p.read_bytes()
   if hashlib.sha256(raw).hexdigest()!=data['sha256']:raise ValueError('Repair hash changed')
   exec(compile(raw,str(p),'exec'),scope);result={'repair':str(p)}
  elif data['op']=='status':result={'scene_active':initialized,'poisoned':poisoned}
  else:raise ValueError('Unknown operation')
  receipt=dict(status='ok',result=result)
 except BaseException as exc:
  trace=traceback.format_exc();print(trace,flush=True);receipt=dict(status='error',error=repr(exc),traceback=trace)
  if any(k in str(exc) for k in ['CUDA error','device-side assert','Failed to create GPU']):poisoned=True
 receipt.update(request_id=data['request_id'],worker_token=TOKEN,pid=os.getpid(),start_ticks=START_TICKS,elapsed_s=time.monotonic()-began)
 save_file('receipt.json',receipt);status('poisoned' if poisoned else 'ready',last_request=data['request_id']);print('ICL002_RECEIPT',json.dumps(receipt),flush=True)
