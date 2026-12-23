"""One serial collection -> independent proof -> NAS publish -> cleanup controller."""
from batch_common import *
import hashlib,traceback,shutil
from resource_policy import ADMISSION_RECHECK_SECONDS,evidence as resource_policy_evidence
PYTHON='/root/autodl-fs/ouziyi/isaac51/bin/python'
PROGRESS=T/'reports/batch_progress.json'
def state(stage,**kwargs):
 d=json.load(open(PROGRESS));d.pop('error',None) if stage!='paused_on_error' else None;d.update(stage=stage,updated_at=time.time(),controller_pid=os.getpid(),controller_start_ticks=Path('/proc/self/stat').read_text().split()[21],**kwargs);atomic(PROGRESS,d)
 print(json.dumps(dict(stage=stage,**kwargs)),flush=True)
def sync_index():
 entries=[]
 for p in sorted((T/'reports/nas_uploads').glob('*.json')):
  d=json.load(open(p))
  if d.get('status')=='verified':entries.append({k:d.get(k) for k in ['source_episode','nas_path','manifest_id','total_bytes','verified_unix','local_cleanup']})
 atomic(T/'reports/delivered_index.json',dict(task=T.name,entries=entries))
 n=len(entries);cleaned=sum(bool(e.get('local_cleanup',{}).get('completed')) for e in entries)
 d=json.load(open(PROGRESS));d.update(accepted=n,uploaded=n,remote_verified=n,cleaned_success=cleaned);atomic(PROGRESS,d)
 holds_path=T/'reports/delivery_quality_holds.json';holds=json.load(open(holds_path)) if holds_path.exists() else {}
 d=json.load(open(PROGRESS));d.update(qualified_deliveries=sum(e['source_episode'] not in holds and bool(e.get('local_cleanup',{}).get('completed')) for e in entries),quality_holds=list(holds));atomic(PROGRESS,d)
 return {e['source_episode'] for e in entries if e.get('local_cleanup',{}).get('completed') and e['source_episode'] not in holds}
def run():
 d=json.load(open(PROGRESS));assert d.get('bulk_authorized') and d.get('pilot_human_accepted')
 worker=identity();assert worker['status']=='ready';assert execute('status')['result']['poisoned'] is False
 state('batch_starting',worker_pid=worker['pid'])
 done=sync_index()
 for p in sorted((T/'inputs/franka').glob('*/episode*/effective_scene.json')):
  case=str(p.parent.relative_to(T/'inputs/franka'))
  if case in done:continue
  deferred_path=T/'reports/deferred_sources.json'
  deferred=json.load(open(deferred_path)) if deferred_path.exists() else {}
  if case in deferred:
   state('advancing_past_documented_diagnostic_source',source=case,deferred_reason=deferred[case]['reason']);continue
  split,name=case.split('/');episode=int(name[7:])
  # Never proceed past an unresolved prior attempt or partial delivery.
  leftovers=[]
  for q in (T/'attempts').glob('*/result.json'):
   r=json.load(open(q))
   if r.get('source_episode')==case:leftovers.append(q.parent)
  if leftovers:raise RuntimeError('Prior attempt requires diagnosis/resume: '+str(leftovers))
  while True:
   try:
    reserve(existing=identity());break
   except RuntimeError as admission_error:
    if 'Admission hold:' not in str(admission_error):raise
    state('waiting_resource_admission',source=case,admission_hold=str(admission_error),resource_policy=resource_policy_evidence())
    time.sleep(ADMISSION_RECHECK_SECONDS)
  atomic(T/'reports/last_resource_snapshot.json',dict(time=time.time(),resources=resources()))
  state('switching_source',source=case)
  atomic(R/'next_source.json',dict(source=case))
  script=T/'code/repairs/switch_source.py';tick=time.monotonic()
  receipt=execute('maintenance',script=script.name,sha256=hashlib.sha256(script.read_bytes()).hexdigest())
  atomic(T/'reports'/f'{split}_{name}_switch.json',receipt)
  if receipt['status']!='ok':raise RuntimeError(receipt)
  timings={'scene_switch_s':time.monotonic()-tick}
  calibration_path=T/'reports/grasp_calibrations'/case.replace('/','_')/'result.json'
  if calibration_path.exists():
   calibration=json.load(open(calibration_path))
   if time.time()-calibration.get('created_unix',0)<timings['scene_switch_s']+5:
    timings['grasp_calibration_s']=calibration['wall_s'];timings['scene_switch_s']=max(0.,timings['scene_switch_s']-calibration['wall_s'])
  diagnosed_failures=list((T/'attempts/diagnostics').glob(split+'_'+name+'_*/result.json'))
  recipe=json.load(open(T/'configs/motion_recipe.json'))
  if diagnosed_failures or recipe.get('status')!='validated':
   state('qualifying_motion_without_media',source=case)
   reuse_path=R/'reuse_qualification_once.json'
   reuse=json.load(open(reuse_path)) if reuse_path.exists() else None
   if reuse and reuse['source']==case:
    from qualification_identity import motion_sha
    qualified_path=Path(reuse['qualification']);qualified=json.load(open(qualified_path))
    assert qualified_path.is_relative_to(T/'reports/qualifications') and qualified['status']=='qualification_passed'
    assert hashlib.sha256(qualified_path.read_bytes()).hexdigest()==reuse['qualification_sha256']
    assert motion_sha(T/'code/key_control.py')==reuse['motion_sha256'] and recipe==reuse['recipe']
    if reuse.get('compatibility_evidence'):
     compatibility=json.load(open(reuse['compatibility_evidence']))
     if compatibility['kind']=='failure_only_measured_side_descent':
      from qualification_compatibility import verify_measured_side_descent
      verify_measured_side_descent(T,compatibility,qualified)
     else:
      compatibility=json.load(open(reuse['compatibility_evidence']));old_code=Path(compatibility['before_path']).read_text();inserted=Path(compatibility['block_path']).read_text();new_code=(T/'code/key_control.py').read_text()
      assert compatibility['kind'] in ['failure_only_stationary_grasp_settle_recovery','failure_only_stationary_settle_or_near_table_release'] and compatibility['max_added_stationary_frames']<=30
      compatible_code=new_code.replace(inserted,'')
      for replacement in compatibility.get('failure_recovery_replacements',[]):
       assert replacement['before']=="if height>.025 or ('Planning failed place_'+label) not in str(exc):raise" and replacement['after']=="if ('Planning failed place_'+label) not in str(exc):raise"
       compatible_code=compatible_code.replace(replacement['after'],replacement['before'])
      assert compatible_code==old_code and hashlib.sha256(old_code.encode()).hexdigest()==qualified['code_sha256']['key_control.py']
      if compatibility.get('near_table_release_probe'):
       release_proof=json.load(open(compatibility['near_table_release_probe']));assert release_proof['passed'] and release_proof['initial_gap_m']<=.035
      assert hashlib.sha256(new_code.encode()).hexdigest()==compatibility['new_sha256'] and json.load(open(compatibility['actual_recovery_probe']))['passed']
    current_policy=json.load(open(T/'configs/acceptance_policy.json'));proven_policy=qualified['acceptance_policy']
    if proven_policy!=current_policy:
     compatible=json.loads(json.dumps(proven_policy));old_trial=compatible['added_numeric_gates']['trial_lift_min_m'];new_trial=current_policy['added_numeric_gates']['trial_lift_min_m']
     assert .003<=new_trial<=old_trial
     compatible['added_numeric_gates']['trial_lift_min_m']=new_trial
     assert compatible==current_policy,'Only the added trial-origin proxy may be relaxed when reusing stricter passed proof'
     atomic(T/'reports/stricter_qualification_policy_reuse.json',dict(source=case,old_trial_proxy_m=old_trial,new_trial_proxy_m=new_trial,all_source_semantics_unchanged=True))
    state('reusing_applicable_completed_physical_qualification',source=case)
    atomic(T/'reports/qualification_reuse.json',reuse);reuse_path.unlink();timings['no_media_qualification_s']=0.
   else:
    script=T/'code/repairs/qualify_motion.py';tick=time.monotonic()
    applied_recoveries=set()
    for recovery_index in range(5):
     proof=execute('maintenance',script=script.name,sha256=hashlib.sha256(script.read_bytes()).hexdigest(),timeout=1800)
     if proof['status']=='ok':break
     if recovery_index==4:raise RuntimeError(proof)
     recovery_kind=None
     if 'key' not in applied_recoveries:
      from key_grasp_recovery import recover as recover_key
      if recover_key(T,case,execute):recovery_kind='key'
     if recovery_kind is None and 'inverted_slot' not in applied_recoveries:
      from inverted_slot_recovery import recover as recover_inverted_slot
      if recover_inverted_slot(T,case,execute):recovery_kind='inverted_slot'
     if recovery_kind is None and 'palm' not in applied_recoveries:
      from palm_recovery import recover
      if recover(T,case,execute):recovery_kind='palm'
     if recovery_kind is None and 'post_unlock_release' not in applied_recoveries:
      from post_unlock_release_recovery import recover as recover_release
      if recover_release(T,case,execute):recovery_kind='post_unlock_release'
     if recovery_kind is None:raise RuntimeError(proof)
     applied_recoveries.add(recovery_kind)
     state('resetting_after_bounded_'+recovery_kind+'_adjustment',source=case)
     reset_script=T/'code/repairs/switch_source.py'
     reset=execute('maintenance',script=reset_script.name,sha256=hashlib.sha256(reset_script.read_bytes()).hexdigest())
     if reset['status']!='ok':raise RuntimeError(reset)
     state('qualifying_motion_without_media',source=case)
    timings['no_media_qualification_s']=time.monotonic()-tick
   # A passed probe has moved real objects. Reset the exact source before recording.
   state('resetting_after_qualification',source=case)
   script=T/'code/repairs/switch_source.py'
   reset=execute('maintenance',script=script.name,sha256=hashlib.sha256(script.read_bytes()).hexdigest())
   if reset['status']!='ok':raise RuntimeError(reset)
  attempt=split+'_'+name+'_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+uuid.uuid4().hex[:6]
  state('collecting',source=case,attempt=attempt)
  tick=time.monotonic();receipt=execute('collect',attempt=attempt,timeout=3600);timings['collection_encoding_s']=time.monotonic()-tick
  atomic(T/'reports'/f'{split}_{name}_collection.json',receipt)
  if receipt['status']!='ok':raise RuntimeError(receipt)
  a=T/'attempts'/attempt
  state('independent_validation',source=case)
  tick=time.monotonic();env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TMPDIR=str(R))
  with (T/'logs'/f'{attempt}_validation.log').open('w') as log:
   validation=subprocess.run([PYTHON,str(T/'code/validate_sample.py'),str(a)],stdout=log,stderr=subprocess.STDOUT,env=env,timeout=1200)
  timings['validation_s']=time.monotonic()-tick
  assert validation.returncode==0,'Independent validation failed: '+str(a)
  assert json.load(open(a/'validation.json'))['passed'] is True
  r=json.load(open(a/'result.json'));assert r['robot_task_success'];r.update(accepted=True,status='completed',acceptance_authority='User-approved pilot and full batch authorization 2026-11-19');atomic(a/'result.json',r)
  destination=T/split/name;destination.mkdir(exist_ok=False)
  for q in a.rglob('*'):
   dest=destination/q.relative_to(a)
   if q.is_dir():dest.mkdir(exist_ok=True)
   else:os.link(q,dest)
  state('publishing_and_reverifying',source=case)
  tick=time.monotonic()
  with (T/'logs'/f'{attempt}_publish.log').open('w') as log:
   pub=subprocess.run([sys.executable,str(T/'code/publish_nas.py'),split,str(episode),'--cleanup-local'],stdout=log,stderr=subprocess.STDOUT,timeout=9000)
  assert pub.returncode==0,'NAS publish/cleanup failed; payload retained'
  timings['publish_verify_cleanup_s']=time.monotonic()-tick
  atomic(T/'reports'/f'{split}_{name}_timings.json',timings)
  done=sync_index();atomic(T/'reports/last_resource_snapshot.json',dict(time=time.time(),resources=resources()))
  state('episode_closed',source=case)
 remaining_deferred=[case for case in (json.load(open(T/'reports/deferred_sources.json')) if (T/'reports/deferred_sources.json').exists() else {}) if case not in done]
 state('remaining_deferred_sources' if remaining_deferred else 'complete',source=None,deferred_sources=remaining_deferred)
try:run()
except BaseException as e:
 state('paused_on_error',error=repr(e));atomic(T/'reports/batch_error.json',dict(time=time.time(),error=repr(e),traceback=traceback.format_exc(),resources=resources()));raise
