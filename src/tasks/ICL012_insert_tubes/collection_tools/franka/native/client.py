import sys,json,os,time,uuid,fcntl
from pathlib import Path
from guard import atomic
R=Path(__file__).resolve().parent.parent/'runtime'
def execute(code,timeout=3600):
 with (R/'client.lock').open('a') as l:
  fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
  worker=json.loads((R/'worker.json').read_text());pid=worker['pid'];start=worker['start_ticks']
  def live():
   p=Path('/proc')/str(pid);status=(p/'stat').read_text().split();assert status[2] not in ('Z','X') and status[21]==start,'Stale resident identity'
   assert str((R.parent/'code/resident.py')).encode() in (p/'cmdline').read_bytes(),'Wrong resident command'
  live();assert not worker['poisoned'];assert not (R/'command.json').exists()
  token=uuid.uuid4().hex;atomic(R/'command.json',dict(token=token,code=code));t=time.monotonic()
  while time.monotonic()-t<timeout:
   live()
   p=R/'receipt.json'
   if p.exists():
    d=json.loads(p.read_text())
    if d['token']==token:return d
   time.sleep(2)
  raise TimeoutError('Command timeout; inspect the current worker before any retry')
if __name__=='__main__':print(json.dumps(execute(Path(sys.argv[1]).read_text()),indent=2))
