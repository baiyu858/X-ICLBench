from pathlib import Path
import json,time,sys,subprocess,os
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B/'code'))
from client import live,execute
start=time.monotonic()
while True:
 try:
  pid=live()
  if pid!=104015:break
 except (OSError,AssertionError,KeyError,json.JSONDecodeError):pass
 if time.monotonic()-start>700:raise TimeoutError('Recovery resident failed to become ready')
 time.sleep(5)
r=execute((B/'code/init_command.py').read_text(),timeout=900);print('init',r,flush=True);assert r['status']=='ok',r
r=execute("import omni.kit.viewport.utility as vu\nvp=vu.get_active_viewport()\nif vp is not None:vp.updates_enabled=False\nassert len(env.capture_manager.tiled_cameras)==5",timeout=60);assert r['status']=='ok',r
p=B/'reports/batch_progress.json';d=json.loads(p.read_text());d.update(status='running',stage='resident_recovered_resuming_formal_capture',active_attempt=None,error=None,error_traceback=None,worker_pid=pid,last_worker_pid=pid,updated_at=time.time());p.write_text(json.dumps(d,indent=2))
with (B/'logs/batch_runner_20261119.log').open('ab') as log:
 proc=subprocess.Popen([sys.executable,'-u',str(B/'code/batch_runner.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('batch_pid',proc.pid,flush=True)
