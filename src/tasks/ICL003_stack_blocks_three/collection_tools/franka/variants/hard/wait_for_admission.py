"""Persist resource waiting and launch once under a global atomic reservation."""
import json,time,os,fcntl,subprocess,sys
from pathlib import Path
from resource_gate import save,T
import resource_gate,importlib
lock=(T/'runtime/controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
started=time.time();checks=0
while True:
 proof=importlib.reload(resource_gate).gate(reserve=True);checks+=1
 status=dict(task='ICL003_stack_blocks_three',phase='waiting_resources' if not proof['passed'] else 'starting_resident',checks=checks,waiting_since=started,updated_unix=time.time(),resource_gate=proof,controller_pid=os.getpid(),no_blind_experiment_retries=True)
 save(T/'reports/batch_progress.json',status)
 if proof['passed']:
  env=os.environ.copy();env['ICL003_GPU']=str(proof['chosen_gpu']);log=(T/'logs/resident.log').open('ab');worker=subprocess.Popen(['bash',str(T/'code/start.sh')],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  status.update(phase='resident_launching',resident_pid=worker.pid);save(T/'reports/batch_progress.json',status)
  print(json.dumps(dict(launched_pid=worker.pid,gpu=proof['chosen_gpu'])),flush=True);break
 print(json.dumps(dict(check=checks,errors=proof['errors'],data_available=proof['resources']['data']['available_bytes'],other_pending=proof['other_pending_storage_bytes'])),flush=True)
 time.sleep(30)
