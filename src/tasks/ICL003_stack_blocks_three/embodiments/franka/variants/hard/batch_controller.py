"""One serial missing-only controller; diagnostic holds remain recoverable."""
import json,time,os,sys,fcntl,hashlib,subprocess,uuid,traceback,importlib
from pathlib import Path
from resource_gate import T,gate,save
from selection_policy import assert_missing,ExistingOutputReused,POLICY
R=T/'runtime';(R/'jobs').mkdir(exist_ok=True);lock=(R/'batch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def state(phase,**kw):
 p=dict(task='ICL003_stack_blocks_three',phase=phase,controller_pid=os.getpid(),updated_unix=time.time(),selection_policy=POLICY,reused_existing=75,**kw);save(T/'reports/execution_progress.json',p)
 if owns_admission:save(T/'reports/batch_progress.json',p)
 print(json.dumps(p,ensure_ascii=False),flush=True)
def worker():
 try:
  w=json.loads((R/'worker.json').read_text());p=Path('/proc')/str(w['pid'])
  if p.exists() and (p/'stat').read_text().split()[21]==w['start_ticks'] and str(T/'code/resident_worker.py') in (p/'cmdline').read_bytes().decode():return w
 except (FileNotFoundError,KeyError,ProcessLookupError):pass
 return None
def command(code,phase):
 w=worker();assert w and w['status']=='ready','Owned resident is not ready'
 assert not (R/'command.py').exists();code+='\n# command_id '+uuid.uuid4().hex+'\n';data=code.encode();digest=hashlib.sha256(data).hexdigest();q=R/'command.tmp';q.write_bytes(data);q.replace(R/'command.py');started=time.time()
 while True:
  w=worker()
  if not w:raise RuntimeError('Resident exited during '+phase)
  if w['status']=='ready' and w.get('last_result',{}).get('command_sha256')==digest:
   assert w['last_result']['status']=='ok',w['last_result'];return w['last_result']
  if time.time()-started>2400:raise RuntimeError('No completion after 2400s; preserve active executor for diagnosis')
  time.sleep(2)
def analysis_hold(row,error):
 state('waiting_diagnosis',source=row['source_episode'],error=str(error))
 (R/'resume.json').unlink(missing_ok=True)
 while True:
  p=R/'resume.json'
  if p.exists():
   auth=json.loads(p.read_text())
   if auth.get('source_episode')==row['source_episode'] and auth.get('reason') and auth.get('diagnosed_and_fixed'):
    p.unlink();save(T/'reports'/('resume_'+str(int(time.time()))+'.json'),auth);return
  time.sleep(30)
def run_step(cmd,log):
 with (T/'logs'/log).open('ab') as f:
  p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=T,timeout=2100)
 if p.returncode:raise RuntimeError('Stage failed; see '+log)

owns_admission=False
admission=(R/'controller.lock').open('a')
while True:
 try:fcntl.flock(admission,fcntl.LOCK_EX|fcntl.LOCK_NB);owns_admission=True;break
 except BlockingIOError:
  state('waiting_existing_resource_waiter');time.sleep(30)
while not (w:=worker()) or w['status']!='ready':
 state('waiting_owned_resident_ready',worker=w);time.sleep(15)
rows=json.loads((T/'plan.json').read_text())['rows'];assert all(x['status']=='missing' and x['split']=='hard' for x in rows)
for row in rows:
 while True:
  key=row['split']+'_'+row['delivery_episode'];receipt=T/'reports/nas_uploads'/(key+'.json');jobfile=R/'jobs'/(key+'.json')
  job=json.loads(jobfile.read_text()) if jobfile.exists() else {}
  if receipt.exists():
   rec=json.loads(receipt.read_text());out=Path(rec['local_path'])
   if rec.get('full_SHA256_after_publication') and rec.get('local_cleanup'):break
  else:
   try:assert_missing(row,live=True)
   except ExistingOutputReused:
    state('reused_newly_existing',source=row['source_episode']);break
   except Exception as e:analysis_hold(row,e);continue
   out=Path(job['out']) if job.get('out') else None
   if out is not None and (out/'result.json').exists() and json.loads((out/'result.json').read_text()).get('status')=='failed':
    analysis_hold(row,'Recover interrupted failed attempt; diagnosis required')
    command('from scene_lifecycle import release\nrelease()\n','release_failed_scene');job={};out=None;save(jobfile,job)
  if out is None:
   import resource_gate
   proof=importlib.reload(resource_gate).gate()
   if not proof['passed']:
    state('waiting_resources',source=row['source_episode'],resource_gate=proof);time.sleep(30);continue
   prior=sorted((T/'attempts').glob(key+'_try*'))
   # Failure retries only after an explicit recorded diagnosis supplied below.
   out=T/'attempts'/(key+'_try%02d'%len(prior))
   save(jobfile,dict(out=str(out),source_episode=row['source_episode'],phase='collecting'))
   state('collecting',source=row['source_episode'],out=str(out),source_duration_s=row['source_duration_s'],duration_limit_s=row['duration_limit_s'])
   try:
    code="import importlib,sys\nimportlib.reload(run_franka)\nrun_franka.RESIDENT_APP=app\nsys.argv="+repr(['run_franka','--gpu',str(json.loads((R/'gpu_launch.json').read_text())['physical_gpu']),'--case',str(row['case_id']),'--out',str(out)])+"\nrc=run_franka.main()\nassert rc==0,run_franka.LAST_REPORT\n"
    command(code,'collection')
   except Exception as e:
    state('collection_failed',source=row['source_episode'],out=str(out),error=str(e))
    analysis_hold(row,e)
    # Diagnosed attempts are released before the next full-source run.
    try:command('from scene_lifecycle import release\nrelease()\n','release_failed_scene')
    except Exception as ex:analysis_hold(row,ex)
    save(jobfile,{})
    continue
  try:
   if not (out/'validation.json').exists():
    state('validating',source=row['source_episode'],out=str(out));run_step([sys.executable,str(T/'code/validate_episode.py'),str(out)],key+'_validate.log')
   if row==rows[0] and not (T/'reports/pilot_visual_review.json').exists():
    state('waiting_agent_pilot_visual_review',source=row['source_episode'],out=str(out))
    while not (T/'reports/pilot_visual_review.json').exists():time.sleep(5)
    review=json.loads((T/'reports/pilot_visual_review.json').read_text());assert review['passed'] and review['out']==str(out)
   if not receipt.exists():
    state('uploading',source=row['source_episode'],out=str(out));run_step([sys.executable,str(T/'code/publish_episode.py'),str(out)],key+'_publish.log')
   if not (out/'scene_released.json').exists():command('from scene_lifecycle import release\nrelease()\n','scene_release')
   state('cleaning_verified',source=row['source_episode'],out=str(out));run_step([sys.executable,str(T/'code/cleanup_verified.py'),str(out)],key+'_cleanup.log')
   state('episode_delivered',source=row['source_episode'],nas_path=json.loads(receipt.read_text())['nas_path']);break
  except Exception as e:analysis_hold(row,e)
state('all_missing_delivered',new_deliveries=len(list((T/'reports/nas_uploads').glob('*.json'))),target_existing_reused=75)
