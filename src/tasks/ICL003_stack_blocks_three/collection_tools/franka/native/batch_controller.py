"""One owned resident, one source at a time, verified publication before cleanup.

Unexplained failures remain in a diagnosis queue rather than being blindly retried.
The live supervising agent can authorize one diagnosed retry per source/version.
"""
import fcntl,hashlib,json,os,shlex,signal,subprocess,sys,time,traceback,uuid
from pathlib import Path
from resource_gate import T,C,P,gate,runtime_guard,save

R=T/'runtime';REPORT=T/'reports/full_batch_progress.json';J=T/'reports/batch_episodes'
LOCK=(R/'pilot_controller.lock').open('a')
fcntl.flock(LOCK,fcntl.LOCK_EX|fcntl.LOCK_NB)
OWNER=json.loads((T/'reports/owner.json').read_text())
ACCEPT=json.loads((T/'reports/user_pilot_acceptance.json').read_text())
PLAN=json.loads((T/'plan.json').read_text())
assert ACCEPT['franka_config_sha256']==PLAN['franka_config_sha256']
START=time.time();PROCESS=None

def key(row):return row['split']+'_'+row['delivery_episode']
def journal(row):
 p=J/(key(row)+'.json')
 return json.loads(p.read_text()) if p.exists() else dict(source_episode=row['source_episode'],case_id=row['case_id'],status='pending',attempts=[])
def write_journal(row,d):d['updated_unix']=time.time();save(J/(key(row)+'.json'),d)
def current_worker():
 try:
  w=json.loads((R/'worker.json').read_text());s=Path('/proc',str(w['pid']),'stat').read_text().split()
  if s[21]==w['start_ticks'] and s[2]!='Z' and w['status']!='stopped':return w
 except (FileNotFoundError,KeyError):pass
 return None
def refresh_owner(phase):
 with (C/'maintenance.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  owner=json.loads((T/'reports/owner.json').read_text())
  assert json.loads((C/'claims/ICL003/owner.json').read_text())['claim_id']==OWNER['claim_id']==owner['claim_id']
  assert owner['auto_resume_allowed'] and not owner['compute_stop_requested'],'User stop requested'
  w=current_worker()
  owner.update(controller_pid=os.getpid(),controller_start_ticks=Path('/proc/self/stat').read_text().split()[21],controller_status=phase,heartbeat_unix=time.time(),updated_unix=time.time(),worker_pid=w['pid'] if w else None,resident_start_ticks=w['start_ticks'] if w else None,status='full_batch_'+phase,batch_started=True)
  for p in [T/'reports/owner.json',C/'claims/ICL003/owner.json']:save(p,owner)
def state(phase,row=None,**extra):
 episodes={}
 for r in PLAN['rows']:
  d=journal(r);episodes[r['source_episode']]={k:d.get(k) for k in ['status','case_id','out','error','updated_unix']}
 reused=sum(r['status']=='reuse_candidate' for r in PLAN['rows'])
 index=json.loads((T/'reports/delivered_index.json').read_text())
 d=dict(phase=phase,time=time.time(),started_unix=START,controller_pid=os.getpid(),controller_start_ticks=Path('/proc/self/stat').read_text().split()[21],accepted_sample='026',target=150,current_source=row['source_episode'] if row else None,current_case=row['case_id'] if row else None,new_verified=index.get('new_verified',0),previously_verified_reused=reused,verified_total=index.get('delivered',0),cleaned=sum(x['status']=='cleaned' for x in episodes.values()),needs_diagnosis=sum(x['status']=='needs_diagnosis' for x in episodes.values()),episodes=episodes,**extra)
 save(REPORT,d);save(R/'full_batch_status.json',{k:v for k,v in d.items() if k!='episodes'});refresh_owner(phase)
 print(json.dumps({k:v for k,v in d.items() if k!='episodes'}),flush=True)
def wait_resources(row=None):
 while True:
  p=gate(reserve=True)
  if p['passed']:return
  state('waiting_resources',row,reasons=p['errors']);time.sleep(30)
def wait_command(digest,row=None,timeout=2100):
 started=time.monotonic();heartbeat=0
 while True:
  w=current_worker()
  if not w:raise RuntimeError('Owned resident exited during command; preserve current source')
  if w['status']=='ready' and w.get('last_result',{}).get('command_sha256')==digest:return w['last_result']
  if time.monotonic()-started>timeout:raise RuntimeError('Resident command deadline exceeded; do not create a second executor')
  if time.monotonic()-heartbeat>30:
   heartbeat=time.monotonic();refresh_owner('running');runtime_guard()
  time.sleep(3)
def send(code,row=None,timeout=2100):
 w=current_worker();assert w and w['status']=='ready' and not (R/'command.py').exists()
 code+='\n# batch_command_nonce '+uuid.uuid4().hex+'\n';digest=hashlib.sha256(code.encode()).hexdigest()
 save(R/'batch_command.json',dict(time=time.time(),worker_pid=w['pid'],start_ticks=w['start_ticks'],command_sha256=digest,source=row['source_episode'] if row else None,code=code))
 p=R/'command.tmp';p.write_text(code);p.replace(R/'command.py')
 return wait_command(digest,row,timeout)
def ensure_worker(row):
 global PROCESS
 wait_resources(row);w=current_worker()
 if w:
  assert w['status']=='ready','Existing owned worker busy; refusing another executor'
  return
 assert not (R/'command.py').exists(),'Unconsumed command requires diagnosis'
 log=(P/'logs/resident.log').open('ab')
 PROCESS=subprocess.Popen(['bash','-c','source runtime/activate.sh\nexport ICL003_GPU=0\nexec "$ROBODOJO_PYTHON" -u code/resident_worker.py'],cwd=T,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 state('launching_resident',row,worker_pid=PROCESS.pid)
 started=time.monotonic()
 while True:
  w=current_worker()
  if w and w['status']=='ready':return
  if PROCESS.poll() is not None:raise RuntimeError('Resident startup exited; inspect resident.log')
  if time.monotonic()-started>600:raise RuntimeError('Resident startup deadline; preserve process for diagnosis')
  refresh_owner('launching_resident');time.sleep(5)
def release_scene(row,force=False):
 w=current_worker()
 if not w:return
 active=json.loads((R/'active_scene.json').read_text()) if (R/'active_scene.json').exists() else {}
 if not force and active.get('scene_released') and not active.get('active'):return
 r=send('import importlib,scene_lifecycle\nimportlib.reload(scene_lifecycle)\nscene_lifecycle.release()\n',row,180)
 assert r['status']=='ok',r
 assert json.loads((R/'active_scene.json').read_text())['scene_released']
def stage_command(script,args,log):
 cmd='source runtime/activate.sh\nexec "$ROBODOJO_PYTHON" '+shlex.join([script,*map(str,args)])
 with log.open('ab') as f:return subprocess.run(['bash','-c',cmd],cwd=T,stdout=f,stderr=subprocess.STDOUT).returncode
def receipt(row):
 p=T/'reports/nas_uploads'/(key(row)+'.json')
 return json.loads(p.read_text()) if p.exists() else None
def preserve_review(row,out):
 if row['case_id'] not in [0,26]:return
 import shutil
 view=P/'review_strict_20261126';kept=view/('retained_'+row['delivery_episode']);kept.mkdir(exist_ok=True)
 for p in out.iterdir():
  if p.is_file() and (p.name.startswith('video') and p.suffix=='.mp4' or p.suffix in ['.json','.yml'] and p.name not in ['code_snapshot.tar.gz']):
   q=kept/p.name
   if not q.exists():shutil.copy2(p,q)
 link=view/('case%03d'%row['case_id'])
 assert link.is_symlink()
 if link.resolve()!=kept.resolve():
  tmp=view/(link.name+'.tmp');tmp.symlink_to(kept,target_is_directory=True);tmp.replace(link)
def finish(row,d,out):
 # Retry transfer/verification on transient network failures, with fixed payload.
 # A source never advances before its verified upload and cleanup complete.
 if not receipt(row):
  state('uploading',row,out=str(out));d.update(status='uploading',out=str(out));write_journal(row,d)
  rc=stage_command('code/publish_episode.py',[out],P/'logs'/('batch_publish_'+key(row)+'.log'))
  if rc:raise RuntimeError('Publication failed; preserve source and inspect batch_publish log')
 proof=receipt(row);assert proof['full_SHA256_after_publication'] and proof['source_episode']==row['source_episode'] and proof['local_path']==str(out)
 d.update(status='uploaded_verified',out=str(out),nas_path=proof['nas_path'],manifest_id=proof['manifest_id']);write_journal(row,d)
 release_scene(row)
 if not proof.get('local_cleanup',{}).get('verified_payload_media_removed'):
  preserve_review(row,out);state('cleaning_verified',row,out=str(out))
  rc=stage_command('code/cleanup_verified.py',[out],P/'logs'/('batch_cleanup_'+key(row)+'.log'))
  if rc:raise RuntimeError('Verified cleanup rejected; preserve current source and diagnose references')
 d.update(status='cleaned',out=str(out),error=None);write_journal(row,d);state('source_closed_loop_completed',row,out=str(out))
def failure(row,d,out,error):
 d.update(status='needs_diagnosis',out=str(out) if out else None,error=str(error),traceback=traceback.format_exc(),failed_unix=time.time())
 write_journal(row,d)
 if out and out.exists():
  raw=json.loads((out/'result.json').read_text()) if (out/'result.json').exists() else {}
  save(out/'independent_rejection.json',dict(time=time.time(),error=str(error),status=raw.get('status'),source_episode=row['source_episode'],frames=raw.get('frames'),duration_limit_s=row['duration_limit_s']))
 state('source_needs_diagnosis',row,error=str(error),out=str(out) if out else None)
 try:release_scene(row,force=True)
 except Exception as exc:state('resident_release_needs_diagnosis',row,error=repr(exc));raise
def run_source(row):
 d=journal(row);proof=receipt(row)
 if d['status']=='cleaned':return
 if proof:
  finish(row,d,Path(proof['local_path']));return
 if d['status']=='reuse_verified':return
 if row['status']=='reuse_candidate':
  d.update(status='reuse_verified',proof='reports/reused_hard/hard_'+row['delivery_episode']+'.json');write_journal(row,d);return
 if d['status']=='needs_diagnosis':
  auth=T/'reports/retry_authorizations'/(key(row)+'.json')
  if not auth.exists():return
  a=json.loads(auth.read_text())
  if a.get('consumed') or a.get('failure_updated_unix')!=d['updated_unix']:return
  assert a['diagnosed_and_fixed'] and a['source_episode']==row['source_episode'] and a['reason']
  a.update(consumed=True,consumed_unix=time.time());save(auth,a);d.update(status='pending',retry_authorization=a);write_journal(row,d)
 # Existing new pilot media is reusable only with exact current source binding.
 candidates={0:P/'attempts/clean_episode_000_pilot_try03',26:P/'attempts/clean_episode_026_pilot_try00'}
 if d['status']=='pending' and row['case_id'] in candidates:
  out=candidates[row['case_id']];source=json.loads((out/'source_correspondence.json').read_text())
  assert source['source_episode']==row['source_episode'] and source['source_files_sha256']==row['source_files_sha256'] and source['source_appearance']==row['source_appearance']
  assert json.loads((out/'validation.json').read_text())['passed'] and json.loads((out/'strict_configuration_audit.json').read_text())['recording_checks_passed']
  finish(row,d,out);return
 if d['status'] not in ['pending','collecting','collected','validating','validated','uploading','uploaded_verified']:return
 out=Path(d['out']) if d.get('out') else None
 if d['status']=='pending':
  ensure_worker(row);release_scene(row)
  n=len(d['attempts']);out=P/'attempts'/(key(row)+'_batch_try%02d'%n)
  assert not out.exists(),'Existing attempt must be diagnosed, not overwritten'
  code="import importlib,sys\nimportlib.reload(run_franka)\nrun_franka.RESIDENT_APP=app\nsys.argv="+repr(['run_franka','--gpu','0','--case',str(row['case_id']),'--out',str(out)])+"\nrc=run_franka.main()\nassert rc==0,run_franka.LAST_REPORT.get('error','collection failed')\n"
  nonce=uuid.uuid4().hex;code+='\n# batch_collect '+nonce+'\n';digest=hashlib.sha256(code.encode()).hexdigest()
  d.update(status='collecting',out=str(out),command_sha256=digest,collection_started_unix=time.time());d['attempts'].append(dict(out=str(out),command_sha256=digest,time=time.time()));write_journal(row,d);state('collecting',row,out=str(out))
  w=current_worker();assert w and w['status']=='ready' and not (R/'command.py').exists()
  q=R/'command.tmp';q.write_text(code);q.replace(R/'command.py')
 if d['status']=='collecting':
  result=wait_command(d['command_sha256'],row)
  if result['status']!='ok':raise RuntimeError(result)
  raw=json.loads((out/'result.json').read_text());assert raw['status']=='completed' and raw['writers_closed'],raw.get('error')
  d.update(status='collected',collection_finished_unix=time.time());write_journal(row,d)
 if d['status'] in ['collected','validating']:
  state('validating',row,out=str(out));d['status']='validating';write_journal(row,d)
  rc=stage_command('code/validate_episode.py',[out],P/'logs'/('batch_validate_'+key(row)+'.log'))
  if rc:raise RuntimeError('Independent physical/storage/source validation failed')
  rc=stage_command('code/recheck_pilot_configuration.py',[out],P/'logs'/('batch_config_'+key(row)+'.log'))
  if rc:raise RuntimeError('Independent configuration audit failed')
  audit=json.loads((out/'strict_configuration_audit.json').read_text());assert audit['recording_checks_passed'],[k for k,v in audit['checks'].items() if not v['passed']]
  d.update(status='validated',validation_finished_unix=time.time());write_journal(row,d)
 finish(row,d,out)

def main():
 source_check=json.loads((T/'reports/resume_live_source_content_check.json').read_text())
 assert source_check['passed'] and source_check['time']>=ACCEPT['time']
 priority={26:-5,0:-4,1:-3,2:-2,1017:-1}
 rows=sorted(PLAN['rows'],key=lambda r:(priority.get(r['case_id'],r['case_id']),r['case_id']))
 state('started')
 while True:
  progressed=False
  for row in rows:
   d=journal(row)
   if d['status'] in ['cleaned','reuse_verified']:continue
   before=d.get('updated_unix')
   try:run_source(row)
   except Exception as exc:
    d=journal(row);out=Path(d['out']) if d.get('out') else None
    # Upload and cleanup are mandatory sequential barriers, never skipped.
    if d['status'] in ['uploading','uploaded_verified'] or receipt(row):
     state('waiting_delivery_diagnosis',row,error=repr(exc),out=str(out) if out else None)
     while True:
      time.sleep(30);refresh_owner('waiting_delivery_diagnosis')
      try:finish(row,journal(row),out);break
      except Exception as retry:state('waiting_delivery_diagnosis',row,error=repr(retry),out=str(out) if out else None)
    else:failure(row,d,out,exc)
   progressed=progressed or journal(row).get('updated_unix')!=before
  done=all(journal(r)['status'] in ['cleaned','reuse_verified'] for r in rows)
  reuse=json.loads((T/'reports/verified_existing_hard_index.json').read_text())
  if done and reuse.get('verified')==16 and reuse.get('time',0)>=ACCEPT['time']:
   release_scene(None);state('completed');return
  state('waiting_diagnosis_or_reuse_revalidation',unresolved=[dict(case=r['case_id'],source=r['source_episode'],status=journal(r)['status']) for r in rows if journal(r)['status'] not in ['cleaned','reuse_verified']])
  time.sleep(30 if progressed else 60)

if __name__=='__main__':
 try:main()
 except BaseException as exc:
  save(R/'batch_fatal.json',dict(time=time.time(),controller_pid=os.getpid(),error=repr(exc),traceback=traceback.format_exc()))
  raise
