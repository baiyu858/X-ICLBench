"""Resumable single clean pilot; wait for admission and then user acceptance."""
import os,json,time,fcntl,subprocess,hashlib,signal,sys
from pathlib import Path
from resource_gate import T,C,P,gate,save,allocated,G,runtime_guard
R=T/'runtime';lock=(R/'pilot_controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def state(phase,**kwargs):
 d=dict(phase=phase,time=time.time(),controller_pid=os.getpid(),task='ICL003_stack_blocks_three',**kwargs);save(T/'reports/pilot_progress.json',d);print(json.dumps(d),flush=True)
def worker():
 try:
  w=json.loads((R/'worker.json').read_text());p=Path('/proc')/str(w['pid'])
  if (p/'stat').read_text().split()[21]==w['start_ticks'] and (p/'stat').read_text().split()[2]!='Z':return w
 except FileNotFoundError:pass
 return None
def monitor(proc=None):
 proof=runtime_guard();reason=proof['errors']
 if reason:
  if proc and proc.poll() is None:os.killpg(proc.pid,signal.SIGSTOP)
  state('safely_paused_resources',reasons=reason,worker=worker());return False
 return True
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--attempt',type=int,default=0);parser.add_argument('--case',type=int,default=0);args=parser.parse_args()
row=next(r for r in json.loads((T/'plan.json').read_text())['rows'] if r['case_id']==args.case);assert row['split']=='clean' and row['status']=='requires_recollection'
assert args.attempt>=0
if args.attempt:assert json.loads((T/'reports'/('pilot_retry_%02d.json'%args.attempt)).read_text())['diagnosed_and_fixed']
out=P/('attempts/clean_'+row['delivery_episode']+'_pilot_try%02d'%args.attempt)
try:
 while True:
  proof=gate(reserve=True)
  if proof['passed']:break
  state('waiting_resources',source=row['source_episode'],errors=proof['errors'],resources=proof['resources'],other_pending=proof['other_pending']);time.sleep(30)
 w=worker();proc=None
 if not w:
  log=(P/'logs/resident.log').open('ab');proc=subprocess.Popen(['bash','-c','source runtime/activate.sh\nexport ICL003_GPU=0\nexec "$ROBODOJO_PYTHON" -u code/resident_worker.py'],cwd=T,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  state('launching_resident',worker_pid=proc.pid)
  started=time.time()
  while not (w:=worker()) or w['status']!='ready':
   if proc.poll() is not None:raise RuntimeError('Resident exited; see pool logs/resident.log')
   if time.time()-started>600:raise RuntimeError('Resident startup exceeds600s; preserved')
   monitor(proc);time.sleep(5)
 else:assert w['status']=='ready'
 if out.exists():raise RuntimeError('Pilot attempt already exists; inspect before resuming')
 code="import importlib,sys\nimportlib.reload(run_franka)\nrun_franka.RESIDENT_APP=app\nsys.argv="+repr(['run_franka','--gpu','0','--case',str(row['case_id']),'--out',str(out)])+"\nrc=run_franka.main()\nassert rc==0,run_franka.LAST_REPORT.get('error','collection failed')\n"
 digest=hashlib.sha256(code.encode()).hexdigest();(R/'command.tmp').write_text(code);(R/'command.tmp').replace(R/'command.py');state('collecting_pilot',source=row['source_episode'],out=str(out),duration_limit_s=row['duration_limit_s'])
 while True:
  w=worker()
  if not w:raise RuntimeError('Resident exited during pilot')
  if w['status']=='ready' and w.get('last_result',{}).get('command_sha256')==digest:
   if w['last_result']['status']!='ok':raise RuntimeError(w['last_result'])
   break
  if not monitor(proc):
   while not monitor():time.sleep(30)
   if proc:os.killpg(proc.pid,signal.SIGCONT)
  time.sleep(5)
 state('validating_pilot',out=str(out))
 with (P/'logs/pilot_validation.log').open('ab') as f:
  q=subprocess.run(['bash','-c','source runtime/activate.sh\nexec "$ROBODOJO_PYTHON" code/validate_episode.py '+str(out)],cwd=T,stdout=f,stderr=subprocess.STDOUT)
 if q.returncode:raise RuntimeError('Pilot independent validation failed; preserve media and diagnostics')
 state('awaiting_user_pilot_acceptance',source=row['source_episode'],out=str(out),validation=json.loads((out/'validation.json').read_text()))
except BaseException as exc:
 import traceback
 state('needs_diagnosis_preserved',out=str(out),error=str(exc),traceback=traceback.format_exc());raise
