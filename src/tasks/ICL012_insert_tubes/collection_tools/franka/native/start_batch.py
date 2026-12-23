"""Start one authorized serial queue after proving any prior controller exited."""
import fcntl,json,os,subprocess,time
from pathlib import Path
from guard import atomic
R=Path(__file__).resolve().parent.parent

def live(d):
 try:
  s=Path('/proc',str(d['pid']),'stat').read_text().split()
  return s[2] not in ('Z','X') and s[21]==str(d['start_ticks'])
 except OSError:return False

def main():
 assert (R/'reports/full_collection_authorization.json').is_file()
 with (R/'runtime/launcher.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  previous=R/'runtime/full_batch_launch.json'
  if previous.exists():assert not live(json.loads(previous.read_text())),'Previous batch controller is live; reuse it'
  worker=json.loads((R/'runtime/worker.json').read_text());assert live(worker) and not worker['poisoned'],'Resident needs diagnosis'
  with (R/'runtime/batch.lock').open('a') as check:fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
  stop=R/'runtime/STOP_AFTER_EPISODE'
  if stop.exists():
   assert 'Controlled handoff' in stop.read_text(),'User-requested stop must not be cleared automatically'
   stop.unlink()
  log=(R/'logs/full_batch_20261119.log').open('ab',buffering=0)
  p=subprocess.Popen(['python','-u',str(R/'code/batch.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ.copy())
  ticks=Path(f'/proc/{p.pid}/stat').read_text().split()[21]
  launch={'pid':p.pid,'start_ticks':ticks,'log':str(R/'logs/full_batch_20261119.log'),'time':time.time(),'scope':'all150 remaining; NAS-verified sources skipped','resident_pid':worker['pid']}
  atomic(previous,launch)
  with (R/'reports/controller_launches.jsonl').open('a') as audit:audit.write(json.dumps(launch)+'\n')
  co=Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination/claims/ICL012/owner.json');owner=json.loads(co.read_text());assert owner['claim_id']=='49fb78ac615247fc8f95a73513ae1774';owner.update(controller_pid=p.pid,controller_start_ticks=ticks,status='full_collection_running',updated_at=time.time());atomic(co,owner)
  print(json.dumps(launch))
if __name__=='__main__':main()
