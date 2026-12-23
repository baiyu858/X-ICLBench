"""One task process and at most one active native scene; Kit survives source switches."""
import os,sys,json,time,traceback,fcntl,importlib,hashlib
from pathlib import Path
T=Path(__file__).resolve().parents[1];R=T/'runtime'
sys.path[:0]=[str(T/'code'),'/autodl-fs/data/kangning']
lock=(R/'resident.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def state(status,**extra):
 d=dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],status=status,updated=time.time(),**extra)
 q=R/'worker.tmp';q.write_text(json.dumps(d));q.replace(R/'worker.json')
import run_franka
state('ready')
while True:
 command=R/'command.json'
 if not command.exists():time.sleep(.2);continue
 d=json.loads(command.read_text());command.unlink();state('running',command=d)
 start=time.monotonic()
 try:
  # Reload only task code at the idle scene boundary; preserve the resident Kit app.
  importlib.invalidate_caches()
  for module in ['task_strategy','source_scene','button_evidence']:
   if module in sys.modules:importlib.reload(sys.modules[module])
  run_franka=importlib.reload(run_franka)
  sys.argv=['run_franka.py','--gpu',str(os.environ['ICL020_GPU']),'--case',str(d['case_id']),'--out',d['out']]
  rc=run_franka.main();result=dict(status='ok' if rc==0 else 'error',returncode=rc)
 except BaseException as e:
  traceback.print_exc();result=dict(status='error',error=repr(e),traceback=traceback.format_exc())
 result.update(command_id=d['id'],elapsed_s=time.monotonic()-start,pid=os.getpid())
 (R/'last_result.json').write_text(json.dumps(result,indent=2));state('ready',last_result=result)
 print('COMMAND_DONE '+json.dumps(result),flush=True)
