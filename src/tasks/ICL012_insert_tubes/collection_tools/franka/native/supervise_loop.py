"""One read-only adaptive health watcher; collection retains its sole controller."""
import contextlib, fcntl, json, os, time
from pathlib import Path
from guard import atomic
from monitor_check import check

R=Path(__file__).resolve().parent.parent

def main():
 with (R/'runtime/supervisor.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  atomic(R/'runtime/supervisor.json',{'pid':os.getpid(),'start_ticks':Path('/proc/self/stat').read_text().split()[21],'started_at':time.time(),'role':'read-only adaptive monitoring'})
  while True:
   try:
    with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):state=check()
    row={k:v for k,v in state.items() if k!='resources'}
    with (R/'logs/supervision.jsonl').open('a') as audit:audit.write(json.dumps(row,ensure_ascii=False)+'\n')
    if state['phase']=='complete':return
    # Short waits remain interruptible; repeated healthy checks may be sparse.
    for _ in range(max(1,state['inspection_interval_s']//30)):time.sleep(30)
   except Exception as exc:
    with (R/'logs/supervision.jsonl').open('a') as audit:audit.write(json.dumps({'time':time.time(),'monitor_error':repr(exc)})+'\n')
    time.sleep(30)

if __name__=='__main__':main()
