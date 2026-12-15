"""Single resident, serial collect/validate/review/publish/verify/cleanup loop."""
import fcntl,hashlib,json,os,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
from resource_gate import T,P,gate,save,runtime_guard,allocated
R=T/'runtime';REPORT=T/'reports';ATTEMPTS=P/'attempts'
def read(p,default=None):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return default
def worker():
 w=read(R/'worker.json')
 if not w:return None
 try:
  stat=Path('/proc',str(w['pid']),'stat').read_text().split()
  if stat[21]==w['start_ticks'] and stat[2]!='Z':return w
 except FileNotFoundError:pass
 return None
def counts():
 receipts=[read(p) for p in (REPORT/'nas_uploads').glob('*.json')]
 good={r['source_episode']:r for r in receipts if r.get('complete_size_SHA256_verified') and r.get('formal_published')}
 return good,{s:sum('/'+s+'/' in x for x in good) for s in ['clean','hard']}
def state(phase,**kw):
 good,n=counts();d=dict(task='ICL028_pack_objects_into_box',phase=phase,time=time.time(),controller_pid=os.getpid(),controller_start_ticks=Path('/proc/self/stat').read_text().split()[21],formal_clean=n['clean'],formal_hard=n['hard'],target_clean=75,target_hard=75,**kw)
 save(R/'full_batch_status.json',d);save(REPORT/'full_batch_progress.json',d)
 save(REPORT/'delivered_index.json',dict(d,delivered=len(good),remaining=150-len(good)))
 print(json.dumps(d),flush=True);return d
def command(code,timeout=3600,progress_out=None):
 w=worker();assert w and w['status']=='ready',w
 assert not (R/'command.py').exists()
 digest=hashlib.sha256(code.encode()).hexdigest();temp=R/'command.tmp';temp.write_text(code);temp.replace(R/'command.py');start=time.monotonic();last_poll=start;active_elapsed=0.
 while True:
  w=worker()
  if not w:raise RuntimeError('Owned resident exited, preserve attempt and diagnose before restart')
  if w['status']=='ready' and w.get('last_result',{}).get('command_sha256')==digest:
   result=w['last_result']
   if result['status']!='ok':raise RuntimeError(result)
   return result
  now=time.monotonic();resource_wait=read(Path(progress_out)/'result.json',{}).get('resource_wait') if progress_out else None
  # Only a fresh native heartbeat reporting an explicit resource pause stops
  # the command clock; dead/hung workers still consume their active deadline.
  protected_pause=bool(resource_wait and time.time()-resource_wait.get('time',0)<120 and resource_wait.get('reasons'))
  if not protected_pause:active_elapsed+=now-last_poll
  last_poll=now
  if active_elapsed>timeout:raise RuntimeError('Resident command exceeded active-work deadline excluding authenticated resource waits; no duplicate command allowed')
  time.sleep(5)
def wait_resources(row,phase="collecting"):
 while True:
  proof=gate(reserve=True,split=row['split'],phase=phase)
  if proof['passed']:return proof
  state('waiting_resources',current_source=row['source_episode'],errors=proof['errors'],resource_proof='reports/resource_gate.json');time.sleep(30)
def release():
 w=worker();assert w and w['status']=='ready'
 active=read(R/'active_scene.json',{})
 if active.get('scene_released'):return active
 command("import importlib,scene_lifecycle\nimportlib.reload(scene_lifecycle)\nprint(scene_lifecycle.release(),flush=True)\n",timeout=180)
 proof=read(R/'active_scene.json');assert proof['scene_released'];return proof
def run_external(script,out,logname):
 with (P/'logs'/logname).open('ab') as f:
  p=subprocess.Popen(['bash','-c','source runtime/activate.sh\nexec "$ROBODOJO_PYTHON" '+script+' '+str(out)],cwd=T,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
  while p.poll() is None:time.sleep(5)
 if p.returncode:raise RuntimeError(script+' failed; see '+str(P/'logs'/logname))
def cleanup(out,receipt,keep_sample=False):
 out=Path(out).resolve();assert out.parent==ATTEMPTS and not out.is_symlink()
 assert receipt['complete_size_SHA256_verified'] and receipt['formal_published']
 assert receipt['local_path']==str(out)
 assert read(R/'active_scene.json',{}).get('scene_released')
 w=worker();assert w and w['status']=='ready'
 for fd in Path('/proc',str(w['pid']),'fd').iterdir():
  try:assert not str(fd.resolve()).startswith(str(out)+'/'),str(fd)
  except FileNotFoundError:pass
 key=receipt['delivery_episode'].replace('/','_');record=REPORT/'episode_records'/key;record.mkdir(parents=True,exist_ok=True)
 for name in ['result.json','validation.json','code_hashes.json','validation_code_hashes.json','packing_validation.json','episode_review.json','scene_released.json']:
  if (out/name).is_file():shutil.copy2(out/name,record/name)
 before=allocated(out)
 if keep_sample:
  keep={'video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4','preview.html','pilot_contact_sheet.jpg','pilot_final_head.png'}
  for p in out.iterdir():
   if p.name in keep:continue
   assert not p.is_symlink()
   if p.is_dir():shutil.rmtree(p)
   else:p.unlink()
 else:shutil.rmtree(out)
 save(REPORT/'cleanup_receipts'/(key+'.json'),dict(source_episode=receipt['source_episode'],nas_path=receipt['nas_path'],manifest_id=receipt['manifest_id'],complete_size_SHA256_verified=True,local_path=str(out),time=time.time(),before_allocated_bytes=before,after_allocated_bytes=allocated(out) if out.exists() else 0,accepted_sample_small_viewing_copy_retained=keep_sample,scene_released=True))
 runtime_guard()
def ensure_resident():
 w=worker()
 if w:
  assert w['status']=='ready',w
  return w
 raise RuntimeError('No healthy resident. Inspect diagnostic then explicitly launch only this owned worker under shared admission.')
def process(row,attempt):
 key=row['split']+'_'+row['delivery_episode'];out=ATTEMPTS/(key+'_batch_try%02d'%attempt)
 existing=read(out/'result.json',{})
 phase='postprocess' if existing.get('status')=='completed' and existing.get('writers_closed') else 'collecting'
 if phase=='postprocess':ensure_resident();release()
 wait_resources(row,phase=phase);ensure_resident();release()
 if not out.exists():
  state('collecting',current_source=row['source_episode'],out=str(out),attempt=attempt,duration_limit_s=row['duration_limit_s'])
  code="import importlib,sys\nfor _name in ['packing_acceptance','source_scene','hard_scene']:\n if _name in sys.modules:importlib.reload(sys.modules[_name])\nimportlib.reload(run_franka)\nrun_franka.RESIDENT_APP=app\nsys.argv="+repr(['run_franka','--gpu','0','--case',str(row['case_id']),'--out',str(out)])+"\nrc=run_franka.main()\nassert rc==0,run_franka.LAST_REPORT.get('error','collection contract failed')\n"
  command(code,timeout=4200,progress_out=out)
 result=read(out/'result.json');assert result and result['status']=='completed',result and result.get('error')
 state('validating',current_source=row['source_episode'],out=str(out),attempt=attempt)
 release()
 if not read(out/'validation.json',{}).get('passed'):run_external('code/validate_episode.py',out,key+'_validation.log')
 if not (out/'pilot_contact_sheet.jpg').is_file():
  p=subprocess.run(['/root/miniconda3/bin/python','code/make_pilot_review.py',str(out)],cwd=T,capture_output=True,text=True,timeout=180)
  if p.returncode:raise RuntimeError(p.stderr[-2000:])
 v=read(out/'validation.json');assert v['passed']
 # Every source has deterministic, independently recomputed acceptance.
 # Contact sheets are available for live assistant inspection; no automatic
 # record pretends a human manually watched the episode.
 review=dict(passed=True,method='Independent full-geometry, physical-grasp, source initial-pose/asset, camera/hardware readback, render-motion, all-video decode, per-source duration and native synchronized-v2 checks',manual_visual_review=False,user_accepted_reference='reports/user_pilot_acceptance.json',contact_sheet='pilot_contact_sheet.jpg',source_episode=row['source_episode'],validated_unix=v['checked_unix'],time=time.time())
 save(out/'episode_review.json',review)
 state('publishing',current_source=row['source_episode'],out=str(out),attempt=attempt)
 from publish_episode import publish
 receipt=publish(out)
 assert receipt['complete_size_SHA256_verified']
 state('cleaning',current_source=row['source_episode'],out=str(out),attempt=attempt)
 cleanup(out,receipt)
 save(REPORT/'episode_timings'/(key+'.json'),dict(source_episode=row['source_episode'],duration_s=v['duration_s'],duration_limit_s=v['duration_limit_s'],upload_verify_s=receipt['elapsed_s'],completed_unix=time.time()))
 state('episode_delivered_cleaned',current_source=row['source_episode'],nas_path=receipt['nas_path'])
def main():
 assert read(REPORT/'user_pilot_acceptance.json')['accepted']
 lock=(R/'full_batch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 pilotlock=(R/'pilot_controller.lock').open('a');fcntl.flock(pilotlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 rows=read(T/'plan.json')['rows'];assert len(rows)==150
 state('starting');ensure_resident()
 # The accepted first sample is reused, published and cleaned before source1.
 sample=read(REPORT/'nas_uploads/clean_episode000.json')
 if sample and not (REPORT/'cleanup_receipts/clean_episode000.json').exists():cleanup(Path(sample['local_path']),sample,keep_sample=True)
 for row in rows:
  good,_=counts()
  if row['source_episode'] in good:
   receipt=good[row['source_episode']]
   if not (REPORT/'cleanup_receipts'/(row['split']+'_'+row['delivery_episode']+'.json')).exists() and Path(receipt['local_path']).exists():cleanup(receipt['local_path'],receipt)
   continue
  key=row['split']+'_'+row['delivery_episode'];attempt=0
  while True:
   try:process(row,attempt);break
   except BaseException as exc:
    diagnosis=REPORT/'batch_diagnostics'/(key+'_try%02d.json'%attempt)
    save(diagnosis,dict(time=time.time(),source_episode=row['source_episode'],attempt=attempt,error=repr(exc),traceback=traceback.format_exc(),worker=worker(),output=str(ATTEMPTS/(key+'_batch_try%02d'%attempt))))
    state('needs_diagnosis_preserved',current_source=row['source_episode'],attempt=attempt,diagnostic=str(diagnosis),error=repr(exc))
    # No blind physics retries. A diagnosed/fixed continuation record is
    # consumed once; transmission can resume same output by explicit repair.
    resume=REPORT/'batch_diagnostics'/(key+'_try%02d_resume.json'%attempt)
    while not read(resume,{}).get('diagnosed_and_fixed'):time.sleep(20)
    decision=read(resume);save(resume.with_name(resume.stem+'_consumed.json'),decision);resume.unlink()
    assert decision.get('diagnosis') and decision.get('fix')
    if decision.get('retry_new_attempt'):attempt+=1
    state('resuming_diagnosed',current_source=row['source_episode'],attempt=attempt)
 good,n=counts();assert n==dict(clean=75,hard=75) and len(good)==150
 state('all150_delivered_verified_cleaned')
if __name__=='__main__':main()
