"""Retry only the observed resource admission hold. Never restart a launched worker."""
import subprocess,time,json,fcntl
from pathlib import Path
B=Path(__file__).resolve().parents[1]
with (B/'runtime/admission_wait.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  p=subprocess.run(['python3','-u',str(B/'code/launch_resident.py'),'--cached-initialization'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  if (B/'reports/resource_reservation.json').exists() and json.loads((B/'reports/resource_reservation.json').read_text()).get('status') not in ('released','completed'):
   # Launcher has actually owned a process; return for explicit diagnosis on any exit.
   (B/'logs/resident_launch.log').write_text(p.stdout);raise SystemExit(p.returncode)
  if p.returncode==0:raise RuntimeError('Launcher exited without a reservation')
  if 'other unmaterialized storage reservations' not in p.stdout and "AssertionError: {'system':" not in p.stdout and "'gpus':" not in p.stdout:
   (B/'logs/resident_launch_unexpected.log').write_text(p.stdout);raise RuntimeError('Non-resource launcher failure; inspect log')
  state={'status':'waiting_for_resource_admission','time':time.time(),'launches_started':0,'error_tail':p.stdout[-6000:]}
  (B/'reports/admission_wait.json').write_text(json.dumps(state,indent=2));print('RESOURCE_HOLD',time.time(),flush=True);time.sleep(30)
