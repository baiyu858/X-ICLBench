"""One Isaac app and one scene; retain it for sequential source switches."""
from pathlib import Path
import os,sys,time,json,traceback,fcntl
TASK=Path(__file__).resolve().parents[1];RUNTIME=TASK/'runtime'
sys.path[:0]=[str(TASK/'code'),'/autodl-fs/data/kangning']
lock=(RUNTIME/'resident.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def state(status,**kw):
 data={'status':status,'pid':os.getpid(),'start_ticks':Path('/proc/self/stat').read_text().split()[21],'time':time.time(),**kw};p=RUNTIME/'worker.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2));t.replace(p)
state('launching');start=time.monotonic()
from icl061_launch import launch_app
app=launch_app(Path(os.environ['ROBODOJO_ROOT']),int(os.environ.get('ICL049_GPU','0')),RUNTIME/'kit.log')
import run_franka
run_franka.RESIDENT_APP=app
state('ready',launch_s=time.monotonic()-start)
while app.is_running():
 cmd=RUNTIME/'command.py'
 if cmd.exists():
  code=cmd.read_text();cmd.unlink();state('executing')
  try:exec(compile(code,str(cmd),'exec'),globals());result={'status':'ok'}
  except BaseException as e:traceback.print_exc();result={'status':'error','error':repr(e),'traceback':traceback.format_exc()}
  (RUNTIME/'last_result.json').write_text(json.dumps(result,indent=2));state('ready',last_result=result)
 else:
  # Keep Kit's main-thread event queue moving during encoding/NAS waits.
  # No capture is active; every subsequent source resets physical state.
  app.update()
  time.sleep(.05)
