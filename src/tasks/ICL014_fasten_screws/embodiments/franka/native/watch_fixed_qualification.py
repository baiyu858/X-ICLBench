from pathlib import Path
import time,json,subprocess,sys,fcntl,os
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B/'code'))
from client import live
started=time.monotonic();last_frame=None
while time.monotonic()-started<2400:
 live()
 p=B/'runtime/qualification/clean/episode003/result.json'
 try:r=json.loads(p.read_text()) if p.exists() else {}
 except json.JSONDecodeError:time.sleep(1);continue
 if r.get('accepted'):
  try:
   with (B/'runtime/client.lock').open('a') as lock:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:time.sleep(2);continue
  result=subprocess.run([sys.executable,'-u',str(B/'code/promote_scene_fix.py')],capture_output=True,text=True);print(result.stdout,flush=True);print(result.stderr,flush=True);raise SystemExit(result.returncode)
 if r.get('error'):raise RuntimeError('Qualification requires causal recovery: '+str(r['error']))
 time.sleep(5)
raise TimeoutError('Qualification monitor exceeded2400s')
