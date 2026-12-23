import json,os,time,uuid,fcntl
from pathlib import Path
T=Path(__file__).resolve().parents[1];R=T/'runtime'
def identity():
 d=json.load(open(R/'worker.json'));p=Path('/proc')/str(d['pid']);status=(p/'stat').read_text().split();cmd=(p/'cmdline').read_bytes()
 if status[2] in ['Z','X'] or status[21]!=d['start_ticks'] or str(T/'code/resident_worker.py').encode() not in cmd:raise RuntimeError('Stale resident identity')
 return d

def execute(op,timeout=1800,**kwargs):
 with (R/'client.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);d=identity()
  if d['status']!='ready' or (R/'request.json').exists():raise RuntimeError('Resident is busy or unhealthy')
  rid=uuid.uuid4().hex;q=dict(op=op,request_id=rid,worker_token=d['token'],**kwargs);p=R/'request.tmp';p.write_text(json.dumps(q));os.replace(p,R/'request.json');start=time.monotonic()
  while time.monotonic()-start<timeout:
   current=identity()
   if current['token']!=d['token']:raise RuntimeError('Resident replaced during request')
   r=R/'receipt.json'
   if r.exists():
    receipt=json.load(open(r))
    if receipt['request_id']==rid:return receipt
   time.sleep(2)
  raise TimeoutError('Inspect resident heartbeat and receipt before any retry')
if __name__=='__main__':
 import sys
 print(json.dumps(execute(sys.argv[1],**(json.loads(sys.argv[2]) if len(sys.argv)>2 else {})),indent=2))
