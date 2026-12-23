from pathlib import Path
import json,os,time,uuid,fcntl
B=Path(__file__).resolve().parents[1];R=B/'runtime'
def live():
 d=json.loads((R/'worker.json').read_text());stop=B/'reports/resource_stop.json';assert not stop.exists() or json.loads(stop.read_text()).get('worker_pid')!=d['pid'],'Worker is shutting down after resource stop; cannot reuse';p=Path('/proc')/str(d['pid']);assert p.joinpath('stat').read_text().split()[21]==d['start_ticks'];assert str(B/'code/resident_worker.py').encode() in p.joinpath('cmdline').read_bytes();assert p.joinpath('status').read_text().split('State:')[1].split()[0] not in ['Z','X'];return d['pid']
def execute(code,timeout=1800):
 with (R/'client.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);pid=live();token=uuid.uuid4().hex
  assert not (R/'command.py').exists();assert not (R/'POISONED').exists()
  wrapper="import traceback,time,json,os\ntry:\n exec(compile("+repr(code)+",'<client>', 'exec'),globals())\n result={'status':'ok'}\nexcept BaseException as exc:\n traceback.print_exc();result={'status':'error','error':repr(exc),'traceback':traceback.format_exc()}\nresult.update(token="+repr(token)+",pid=os.getpid(),time=time.time())\n(RUNTIME/'receipt.json').write_text(json.dumps(result,indent=2))\n"
  p=R/'queued.py';p.write_text(wrapper);os.replace(p,R/'command.py');started=time.monotonic()
  while time.monotonic()-started<timeout:
   assert live()==pid
   if (R/'receipt.json').exists():
    d=json.loads((R/'receipt.json').read_text())
    if d['token']==token:return d
   time.sleep(2)
  raise TimeoutError('Pending command still owns resident; inspect before retry')
if __name__=='__main__':
 import sys
 start=time.monotonic()
 while not (R/'worker.json').exists():
  r=json.loads((B/'reports/resource_reservation.json').read_text());assert r['status']=='active',r
  if time.monotonic()-start>600:raise TimeoutError('Resident launch readiness timeout')
  time.sleep(2)
 print(json.dumps(execute(Path(sys.argv[1]).read_text()),indent=2))
