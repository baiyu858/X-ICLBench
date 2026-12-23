"""The sole resident Isaac process for ICL012, accepting serialized commands."""
import os,sys,time,json,traceback,fcntl,faulthandler,signal
faulthandler.enable()
faulthandler.register(signal.SIGUSR1,all_threads=True)
from pathlib import Path
TASK=Path(__file__).resolve().parent.parent;RUNTIME=TASK/'runtime';RUNTIME.mkdir(exist_ok=True)
lock=(RUNTIME/'resident.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
sys.path[:0]=[str(TASK/'code'),'/autodl-fs/data/kangning','/autodl-fs/data/kangning/icl050_franka_x5_20261117/code','/autodl-fs/data/kangning/icl059_franka_nas_exact150_20261116/code_v5','/autodl-fs/data/ouziyi/workspace/robodojo/task_packages/T12_insert_tubes/tools']
from guard import atomic
ready=json.loads((TASK/'reports/assets_ready.json').read_text());assert ready['all_task_assets_ready'],'All source-bound task assets must be prepared first'
from icl059_launch import launch_app,configure_native_asset_paths
app=launch_app(Path(os.environ['ROBODOJO_ROOT']),int(os.environ['ICL012_GPU']),RUNTIME/'kit.log')
configure_native_asset_paths(os.environ['ROBODOJO_ASSET_ROOT'])
identity={'pid':os.getpid(),'start_ticks':Path('/proc/self/stat').read_text().split()[21],'status':'ready','time':time.time(),'poisoned':False}
atomic(RUNTIME/'worker.json',identity);print('RESIDENT_READY',identity,flush=True)
while app.is_running():
 p=RUNTIME/'command.json'
 if p.exists():
  cmd=json.loads(p.read_text());p.unlink();began=time.monotonic()
  try:
   if identity.get('poisoned'):raise RuntimeError('Poisoned GPU context requires evidence and controlled reconstruction')
   exec(compile(cmd['code'],'<ICL012-command>','exec'),globals());receipt={'status':'ok'}
  except BaseException as e:
   traceback.print_exc();receipt={'status':'error','error':repr(e),'traceback':traceback.format_exc()}
   if 'c' in globals() and getattr(c,'poisoned',None):identity.update(poisoned=True,status='poisoned');atomic(RUNTIME/'worker.json',identity)
  receipt.update(token=cmd['token'],pid=os.getpid(),start_ticks=identity['start_ticks'],elapsed_s=time.monotonic()-began)
  atomic(RUNTIME/'receipt.json',receipt);print('COMMAND_DONE',receipt,flush=True)
 else:time.sleep(.1)
