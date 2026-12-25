"""Close the finished task's resident and release only its resource claim."""
from pathlib import Path
import fcntl,json,os,signal,sys,time
T=Path(__file__).resolve().parents[1];sys.path.insert(0,str(T/'code'))
from run_franka import atomic

def alive(w):
 p=Path('/proc/'+str(w['pid']))
 if not p.exists():return False
 s=(p/'stat').read_text().split();assert s[21]==w['start_ticks']
 return s[2]!='Z'

def main():
 d=json.loads((T/'reports/delivered_index.json').read_text());assert len(d['episodes'])==75
 assert all(x['remote_final_reverified'] and x['local_full_media_cleaned'] for x in d['episodes'])
 w=json.loads((T/'runtime/worker.json').read_text());before=dict(w);mode='already_exited'
 if alive(w):
  assert w['status']=='ready'
  assert 'resident_worker.py' in Path('/proc/'+str(w['pid'])+'/cmdline').read_bytes().decode()
  cmd=T/'runtime/command.py';assert not cmd.exists();tmp=cmd.with_suffix('.tmp');tmp.write_text('app.close()\n');tmp.replace(cmd);mode='app.close'
  for _ in range(100):
   if not alive(w):break
   time.sleep(.2)
  if alive(w):
   os.kill(w['pid'],signal.SIGTERM);mode+=' + SIGTERM'
   for _ in range(50):
    if not alive(w):break
    time.sleep(.2)
  if alive(w):os.kill(w['pid'],signal.SIGKILL);time.sleep(1);mode+=' + SIGKILL'
 assert not alive(w)
 C=Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination');claim='601deb96c8a8400ea96019189f7f5fad'
 with (C/'resources/admission.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  p=C/'resources/reservations'/('ICL049_'+claim+'.json');r=json.loads(p.read_text());assert r['claim_id']==claim
  r.update(status='released',released_at=time.time(),processes=[],gpu_memory_mib={k:0 for k in r['gpu_memory_mib']})
  for s in r['storage']:s.update(remaining_bytes=0,reserved_bytes=0)
  atomic(p,r)
  p=C/'claims/ICL049/owner.json';r=json.loads(p.read_text());assert r['claim_id']==claim;r.update(status='completed',hard_verified=75,clean='untouched per user',updated_at=time.time());atomic(p,r)
 proof={'time':time.time(),'prior_resident':before,'shutdown':mode,'resident_exited':True,'reservation_released':True,'claim_id':claim}
 atomic(T/'reports/final_resource_release.json',proof);atomic(T/'runtime/worker.json',dict(w,status='closed',time=time.time(),shutdown=mode));print(json.dumps(proof,indent=2))
if __name__=='__main__':main()
