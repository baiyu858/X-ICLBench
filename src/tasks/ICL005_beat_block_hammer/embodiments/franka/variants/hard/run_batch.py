"""Single controller: missing-only serial collection, validation, publication, cleanup.
Resource waits do not consume physical attempt budgets. No automatic blind reruns.
"""
import fcntl,importlib,json,os,re,subprocess,sys,time,traceback,uuid
from pathlib import Path
raise SystemExit('Legacy batch disabled: current user requires sample acceptance; this entry still needs current pool, coordination, and 94 noncompliant-existing candidate adaptation. Use the current single-sample controller.')
from audit_existing import T,save,POLICY
from nas_read import NASRead
R=T/'runtime';C=Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination')
PYISAAC='/root/autodl-fs/ouziyi/isaac51/bin/python'
lock=(R/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
owner=json.loads((T/'reports/owner.json').read_text());controller=dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],policy=POLICY,started=time.time());save(R/'controller.json',controller)
launcher=None;checks=0

def alive(w):
 try:
  p=Path('/proc')/str(w['pid']);s=(p/'stat').read_text().split()
  return s[2]!='Z' and s[21]==str(w['start_ticks']) and str(T/'code/resident_worker.py') in (p/'cmdline').read_text().replace('\x00',' ')
 except (FileNotFoundError,KeyError,ProcessLookupError):return False

def status(phase,row=None,**kw):
 global checks
 checks+=1
 receipts=[]
 for p in (T/'reports/nas_uploads').glob('hard_*.json'):
  d=json.loads(p.read_text())
  if d.get('status')=='remote_verified':receipts.append(d['output_episode'])
 rows=json.loads((T/'reports/source_output_mapping.json').read_text())['rows'];reused=sum(r['action']=='reuse_existing' for r in rows)
 d=dict(task='ICL005',policy=POLICY,phase=phase,controller=controller,updated=time.time(),checks=checks,reused_existing=reused,newly_remote_verified=len(receipts),remaining_missing=len(rows)-reused-len(receipts),current_source=row['source_episode'] if row else None,**kw)
 save(T/'reports/batch_progress.json',d);print(json.dumps(d,ensure_ascii=False),flush=True)

def verify_claim():assert json.loads((C/'claims/ICL005/owner.json').read_text())['claim_id']==owner['claim_id']
def worker():
 try:w=json.loads((R/'worker.json').read_text())
 except (FileNotFoundError,json.JSONDecodeError):return None
 return w if alive(w) else None

def ensure_worker(row):
 global launcher
 while True:
  verify_claim();w=worker()
  if w and w['state']=='ready':return w
  if w and w['state']=='poisoned':
   status('analysis_required',row,error='GPU context unhealthy; owned supervisor will require rebuild');time.sleep(30);continue
  if w:status('waiting_resident',row,worker=w);time.sleep(10);continue
  if launcher is not None and launcher.poll() is None:status('waiting_resident_launch',row);time.sleep(10);continue
  # Launcher performs the atomic shared resource admission before spawning Kit.
  log=(T/'logs/admission.log').open('a');launcher=subprocess.Popen([sys.executable,str(T/'code/launch_resident.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True);log.close()
  try:launcher.wait(timeout=2)
  except subprocess.TimeoutExpired:pass
  if launcher.poll() is not None:
   gate=json.loads((T/'reports/resource_admission.json').read_text());status('waiting_resources',row,resource_gate=gate);time.sleep(30)
  else:status('resident_launching',row,supervisor_pid=launcher.pid);time.sleep(10)

def existing_now(row):
 split=row['output_episode'].split('/')[0]
 with NASRead('/') as c:
  listing=c.list('/nas/ouziyi/datasets/sim_franka/ICL005_beat_block_hammer/'+split,1000)
 return any(e.get('directory') and re.fullmatch(r'(?:episode_?|ep_|epiosde)0*'+str(row['source_number']),e['name']) for e in listing['entries'])

def check_nas(row):
 delay=30
 while True:
  try:return existing_now(row)
  except Exception as exc:status('waiting_nas_read',row,error=repr(exc),retry_in_s=delay);time.sleep(delay);delay=min(300,delay*2)

def collect(row,attempt):
 import resource_episode
 gate=importlib.reload(resource_episode).gate
 while True:
  proof=gate()
  if proof['passed']:break
  status('waiting_resources',row,resource_gate=proof);time.sleep(30)
 w=ensure_worker(row)
 # Recheck availability immediately before dispatch, including after resource waits.
 if check_nas(row):return 'appeared'
 job=dict(op='collect',case=row['output_episode'].split('/')[0]+f":{row['source_number']:03d}",attempt=attempt.name,token=w['token'],request_id=uuid.uuid4().hex)
 save(R/'request.json',job);status('collecting',row,attempt=str(attempt),resident_pid=w['pid'],request_id=job['request_id']);started=time.time()
 while True:
  time.sleep(5)
  try:receipt=json.loads((R/'receipt.json').read_text())
  except (FileNotFoundError,json.JSONDecodeError):receipt={}
  if receipt.get('request_id')==job['request_id']:
   save(T/'reports/attempt_receipts'/f'{attempt.name}.json',receipt);return receipt
  if not alive(w):return dict(status='resource_interrupted' if (T/'reports/resource_stop.json').exists() else 'worker_died',request_id=job['request_id'])
  if time.time()-started>3600:
   status('analysis_required',row,error='Owned collection exceeded 1h; preserving active process and evidence');time.sleep(30)

def validate(attempt,row):
 log=(T/'logs'/f'validate_{attempt.name}.log').open('a')
 p=subprocess.run([PYISAAC,str(T/'code/validate_independent.py'),str(attempt),row['source_episode']],stdout=log,stderr=subprocess.STDOUT,timeout=600);log.close()
 return p.returncode==0

def publish(attempt,row):
 from publish_one import publish as one
 delay=30
 while True:
  try:return one(attempt,row)
  except Exception as exc:
   status('waiting_publication',row,error=repr(exc),attempt=str(attempt),retry_in_s=delay)
   # Preserve candidate. Connectivity checks precede any retry; no physical rerun.
   time.sleep(delay);delay=min(300,delay*2)
   check_nas(row)

def wait_attempt(attempt,row):
 while True:
  w=worker()
  if not w or w['state'] not in ('busy','launching'):return
  request=w.get('request',{})
  if request and request.get('attempt')!=attempt.name:raise RuntimeError('Another owned episode is active; no duplicate dispatch')
  status('resuming_active_collection',row,attempt=str(attempt),worker=w);time.sleep(10)

def diagnosis(attempt,row,error):
 save(T/'reports/needs_analysis'/f"{attempt.name}.json",dict(row=row,attempt=str(attempt),error=error,time=time.time()))
 authorization=R/'retry_authorizations'/f"{attempt.name}.json"
 while True:
  if authorization.exists():
   repair=json.loads(authorization.read_text());assert repair.get('reason') and repair.get('change') and repair.get('diagnosis')
   save(T/'reports/applied_repairs'/authorization.name,repair);authorization.unlink();return repair
  status('waiting_diagnosis',row,attempt=str(attempt),error=error);time.sleep(30)

def main():
 mapping=json.loads((T/'reports/source_output_mapping.json').read_text());assert mapping['policy']==POLICY and mapping['quality_audit_disabled']
 pending=[r for r in mapping['rows'] if r['action']=='collect_missing'];assert all(r['existing_path'] is None for r in pending)
 for row in pending:
  split,name=row['output_episode'].split('/');rec=T/'reports/nas_uploads'/(split+'_'+name+'.json')
  if rec.exists() and json.loads(rec.read_text()).get('status')=='remote_verified':
   receipt=json.loads(rec.read_text())
   if not receipt.get('cleanup_complete'):
    from publish_one import cleanup_verified
    receipt=cleanup_verified(receipt['local_attempt'],receipt,rec)
   row.update(status='newly_delivered',delivery_receipt=str(rec),duration_record=receipt.get('duration_record'));save(T/'reports/source_output_mapping.json',mapping)
   continue
  if check_nas(row):
   row.update(status='reused_existing_after_refresh',existing_path='/nas/ouziyi/datasets/sim_franka/ICL005_beat_block_hammer/'+row['output_episode'],action='reuse_existing');save(T/'reports/source_output_mapping.json',mapping);continue
  attempts=sorted((T/'attempts').glob('hard_'+f"{row['source_number']:03d}"+'_try*'))
  attempt=attempts[-1] if attempts else T/'attempts'/f"hard_{row['source_number']:03d}_try00"
  # A repair is durably recorded before waiting for next-attempt resources.
  # Recover that authorized transition if the controller was replaced while
  # no new output directory had been created yet.
  applied=T/'reports/applied_repairs'/f'{attempt.name}.json'
  if attempt.exists() and applied.exists():
   repair=json.loads(applied.read_text())
   if not repair.get('revalidate_same_candidate'):
    number=int(attempt.name.split('_try')[-1])+1;assert number<=6
    attempt=T/'attempts'/f"hard_{row['source_number']:03d}_try{number:02d}"
  while True:
   if not attempt.exists():result=collect(row,attempt)
   else:wait_attempt(attempt,row);result=dict(status='resuming_existing_attempt')
   if result=='appeared':
    row.update(status='reused_existing_after_refresh',existing_path='/nas/ouziyi/datasets/sim_franka/ICL005_beat_block_hammer/'+row['output_episode'],action='reuse_existing');save(T/'reports/source_output_mapping.json',mapping);break
   try:r=json.loads((attempt/'result.json').read_text())
   except (FileNotFoundError,json.JSONDecodeError):r={}
   error=None
   if not r.get('accepted') or r.get('status')!='completed':error=r.get('error',r.get('finalization_error','incomplete physical attempt'))
   else:
    status('validating',row,attempt=str(attempt))
    if not validate(attempt,row):error='Independent validation failed; preserve candidate'
   if error:
    repair=diagnosis(attempt,row,error)
    if repair.get('revalidate_same_candidate'):continue
    number=int(attempt.name.split('_try')[-1])+1;assert number<=6,'Repeated failures require controller diagnosis'
    attempt=T/'attempts'/f"hard_{row['source_number']:03d}_try{number:02d}";continue
   status('publishing',row,attempt=str(attempt));receipt=publish(attempt,row)
   row.update(status='newly_delivered',delivery_receipt=str(rec),duration_record=receipt.get('duration_record'));save(T/'reports/source_output_mapping.json',mapping);status('delivered_and_cleaned',row);break
 status('all_available_sources_delivered')
if __name__=='__main__':main()
