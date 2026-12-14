"""One serial controller; resumable receipts; halt on NAS/resource/qualification errors."""
from pathlib import Path
import json,sys,os,time,fcntl,subprocess,traceback,hashlib
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B/'code'))
from client import execute,live
from defer_motion import index as deferred_index,defer,HINTS
from defer_capture_failure import defer_capture
from capture_admission import gate
from layout_identity import plan_matches
PYTHON='/root/autodl-fs/ouziyi/isaac51/bin/python'
def save(stage,**fields):
 p=B/'reports/batch_progress.json';d=json.loads(p.read_text());idx=B/'reports/delivered_index.json'
 if idx.exists():fields.setdefault('delivered_count',json.loads(idx.read_text())['delivered'])
 d.update(stage=stage,status='running',updated_at=time.time(),sample_accepted=True);d.update(fields);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,p)
def command(name):
 r=execute((B/'code'/name).read_text(),timeout=2400)
 if r['status']!='ok':raise RuntimeError(json.dumps(r))
 return r
def run_script(name,*args):
 p=subprocess.run([PYTHON,str(B/'code'/name),*map(str,args)],capture_output=True,text=True)
 if p.returncode:raise RuntimeError(p.stderr[-5000:]+'\n'+p.stdout[-1500:])
 return p.stdout

def pending_replacements():
 queue_path=B/'runtime/legacy_replacement_queue.json'
 if not queue_path.exists():return set()
 queue=json.loads(queue_path.read_text());allowed={'clean/episode000','hard/episode000','clean/episode001','hard/episode001'}
 assert isinstance(queue,list) and set(queue)<=allowed and len(queue)==len(set(queue))
 pending=set()
 for rel in queue:
  receipt=json.loads((B/'reports/nas_uploads'/(rel.replace('/','_')+'.json')).read_text())
  if not (receipt.get('legacy_replacement',{}).get('original_full_sha256_verified') and receipt.get('post_publish_full_sha256') and receipt.get('local_cleanup',{}).get('completed')):pending.add(rel)
 return pending

def publication_script(attempt):
 rel=json.loads((Path(attempt)/'result.json').read_text())['delivery_relative']
 return 'publish_legacy_replacement.py' if rel in pending_replacements() else 'publish_episode.py'

def reusable_plan(data,wanted):
 if data.get('reference_kind')!='diagnostic' or not plan_matches(data,wanted):return False
 baseline=Path(data.get('baseline',''))
 try:
  result=json.loads((baseline/'result.json').read_text());audit=json.loads((baseline/'scene_isolation_audit.json').read_text())
 except (OSError,json.JSONDecodeError):return False
 return bool(result.get('accepted') and result.get('source_layout_sha256')==wanted.get('original_layout_sha256') and audit.get('passed') and audit.get('delivery')==result.get('delivery_relative'))
def quarantine_plan(rel,plan,data):
 digest=hashlib.sha256(plan.read_bytes()).hexdigest();archive=B/'reports/invalid_replay_plans';archive.mkdir(exist_ok=True)
 target=archive/(rel.replace('/','_')+'_'+digest+'.json');os.replace(plan,target)
 (target.with_suffix('.audit.json')).write_text(json.dumps({'delivery':rel,'source_path':str(plan),'quarantined_path':str(target),'sha256':digest,'reason':'Replay plan lacks an accepted isolated diagnostic qualification','reference_kind':data.get('reference_kind'),'baseline':data.get('baseline'),'time':time.time()},indent=2))
def resolve_plan(rel):
 plan=B/'inputs/franka'/rel/'replay_plan.json';wanted=json.loads((plan.parent/'effective_scene.json').read_text())
 if plan.exists():
  current=json.loads(plan.read_text())
  if not reusable_plan(current,wanted):quarantine_plan(rel,plan,current)
 if not plan.exists():
  for existing in sorted((B/'inputs/franka').glob('*/*/replay_plan.json')):
   d=json.loads(existing.read_text())
   if existing==plan or not reusable_plan(d,wanted):continue
   d['exact_layout_reuse_for']=rel;d['exact_layout_reuse_from']=str(existing.relative_to(B));plan.write_text(json.dumps(d,separators=(',',':')));break
 return plan
def staging_budget(plan,capture_policy=None):
 # Use measured allocated staging peaks, including temporary media, rather
 # than final payload alone. Keep50% headroom, round up in0.05GiB units,
 # retain a0.35GiB minimum, and account for every other task at the gate.
 import math
 if not plan.exists():return int(.65*2**30)
 data=json.loads(plan.read_text())
 if capture_policy is None:
  rel=str(plan.parent.relative_to(B/'inputs/franka'));policy_path=B/'runtime/capture_policy_overrides.json';policies=json.loads(policy_path.read_text()) if policy_path.exists() else {};capture_policy=policies.get(rel,'replay_policy.py')
  if capture_policy=='replay_policy.py' and data.get('reference_kind')=='diagnostic':
   qualified=json.loads((Path(data['baseline'])/'result.json').read_text())
   if qualified.get('accepted') and qualified.get('qualification_policy') in ('measured_feed_strategy_v8.py','deeper_grip_strategy_v9.py','source_contract_strategy_v10.py','integrated_helix_strategy_v11.py','integrated_helix_pregrasp_strategy_v14.py','integrated_helix_pregrasp_IK_strategy_v15.py','in_place_hex_helix_strategy_v16.py','adaptive_hex_helix_strategy_v17.py','deeper_seating_adaptive_hex_strategy_v18.py','segment_feedback_hex_strategy_v19.py','adaptive_segment_feedback_strategy_v20.py'):capture_policy=qualified['qualification_policy']
 exact_replay=capture_policy=='exact_qualified_replay'
 if exact_replay:capture_policy='replay_policy.py'
 frames=2400 if capture_policy!='replay_policy.py' else data['frames'];rates=[];replay_peaks=[];replay_counts=[]
 for result_path in (B/'reports/recovery').glob('*/result.json'):
  result=json.loads(result_path.read_text());peak=result.get('peak_staging_allocated_bytes',0);count=result.get('frames',0)
  if result.get('accepted') and count and peak:
   rates.append(peak/count)
   if result.get('capture_policy')=='replay_policy.py':replay_peaks.append(peak);replay_counts.append(count)
 if len(rates)<3:return int(.65*2**30)
 # Exact replay: fixed episode overhead must not be scaled from short clips.
 # Use the largest measured whole-episode peak, with 50% headroom, only
 # within the measured frame range; all other policies keep the old budget.
 if exact_replay and len(replay_peaks)>=3 and min(replay_counts)<=frames<=max(replay_counts):
  # Both envelopes bound every measured replay: whole-episode peak and
  # frame-count times maximum measured bytes/frame. Retain 50% margin.
  bounded_peak=min(max(replay_peaks),frames*max(peak/count for peak,count in zip(replay_peaks,replay_counts)))
  need=max(.35*2**30,bounded_peak*1.5)
 else:need=max(.35*2**30,frames*max(rates)*1.5)
 quantum=.05*2**30
 return int(math.ceil(need/quantum)*quantum)
def admit(need,rel):
 admission=gate(need)
 while not admission['passed']:
  save('waiting_shared_resource_admission',active_source=rel,resource_admission=admission);time.sleep(20);live();admission=gate(need)
 save('shared_resource_admitted',active_source=rel,resource_admission=admission)
 return admission

def main():
 previous=json.loads((B/'reports/batch_progress.json').read_text());pending=previous.get('active_attempt')
 if pending and Path(pending).is_dir():
  attempt=Path(pending);assert attempt.parent==B/'attempts'
  result=json.loads((attempt/'result.json').read_text())
  if result.get('accepted') and (attempt/'validation.json').is_file() and json.loads((attempt/'validation.json').read_text())['passed']:
   save('resuming_nas_closed_loop',active_attempt=str(attempt),error=None,error_traceback=None);resume_started=time.monotonic();run_script(publication_script(attempt),attempt,'--cleanup-local')
   context_path=B/'runtime/resume_timing_context.json';context=json.loads(context_path.read_text()) if context_path.exists() else {}
   if context.get('delivery_relative')!=result['delivery_relative']:context={}
   closed=time.time();stages=dict(previous.get('completed_phase_timings') or context.get('phases',{}));origin=previous.get('episode_started_at') or context.get('episode_started_at')
   stages['nas_resume_publish_verify_cleanup_s']=time.monotonic()-resume_started
   if origin:stages['episode_total_s']=closed-origin
   timing_path=B/'reports/batch_timings.jsonl';old_rows=[json.loads(line) for line in timing_path.read_text().splitlines() if line.strip()]
   if origin and not any(row['delivery_relative']==result['delivery_relative'] for row in old_rows):
    with timing_path.open('a') as stream:stream.write(json.dumps({'delivery_relative':result['delivery_relative'],'phases':stages,'completed_at':closed,'resumed_after_NAS_failure':True,'timing_note':context.get('timing_note')})+'\n')
   save('episode_closed_loop_complete',active_attempt=None,last_timing_s=stages)
 delivered=set()
 for p in (B/'reports/nas_uploads').glob('*.json'):
  d=json.loads(p.read_text())
  if d.get('status')=='verified' and d.get('post_publish_full_sha256') and d.get('local_cleanup',{}).get('completed'):delivered.add(d['split']+'/'+d['episode'])
 priority_path=B/'runtime/batch_priority.json'
 priority=json.loads(priority_path.read_text()) if priority_path.exists() else ['clean/episode003','clean/episode002','clean/episode004']
 assert len(priority)==len(set(priority)) and all(rel in {f'{split}/episode{i:03d}' for i in range(75) for split in ('clean','hard')} for rel in priority)
 ordered=priority+[f'{split}/episode{i:03d}' for i in range(75) for split in ('clean','hard') if f'{split}/episode{i:03d}' not in priority]
 for rel in ordered:
   split,episode_name=rel.split('/');i=int(episode_name.removeprefix('episode'))
   if rel in delivered and rel not in pending_replacements():continue
   input_data=json.loads((B/'inputs/franka'/rel/'effective_scene.json').read_text())
   if input_data['original_layout_sha256'] in deferred_index()['by_layout_sha256']:continue
   stages={};episode_start=time.monotonic();episode_started_at=time.time();live()
   early_plan=resolve_plan(rel);admit(staging_budget(early_plan) if early_plan.exists() else int(.25*2**30),rel)
   request={'delivery_relative':rel,'policy':'replay_policy.py'};(B/'runtime/episode_request.json').write_text(json.dumps(request))
   save('switching_layout',active_source=rel,active_attempt=None,error=None,error_traceback=None,delivered_count=len(delivered),episode_started_at=episode_started_at,completed_phase_timings={});t=time.monotonic();command('switch_layout_command.py');stages['scene_switch_s']=time.monotonic()-t
   plan=B/'inputs/franka'/rel/'replay_plan.json'
   if not plan.exists():
    wanted=json.loads((plan.parent/'effective_scene.json').read_text())
    for existing in sorted((B/'inputs/franka').glob('*/*/replay_plan.json')):
     d=json.loads(existing.read_text())
     if reusable_plan(d,wanted):
      d['exact_layout_reuse_for']=rel;d['exact_layout_reuse_from']=str(existing.relative_to(B));plan.write_text(json.dumps(d,separators=(',',':')));break
   if not plan.exists():
    save('qualifying_physical_policy',active_source=rel);t=time.monotonic()
    qualification=B/'runtime/qualification'/rel/'result.json'
    if not qualification.exists() or not json.loads(qualification.read_text()).get('accepted'):
     try:command('qualify_layout_command.py')
     except RuntimeError as motion_error:
      live()
      if (B/'runtime/POISONED').exists() or not any(h in str(motion_error) for h in HINTS):raise
      defer(rel,str(motion_error));save('motion_layout_deferred',active_source=rel,deferred_layouts=len(deferred_index()['by_layout_sha256']));continue
    stages['qualification_s']=time.monotonic()-t
    run_script('build_layout_replay.py',rel)
    assert json.loads(plan.read_text())['frames']<=2400,'Qualified path requires further retiming to fit80s'
    command('switch_layout_command.py')
   assert json.loads(plan.read_text())['frames']<=2400
   admit(staging_budget(plan),rel)
   save('collecting',active_source=rel);t=time.monotonic()
   try:command('capture_command.py')
   except RuntimeError as motion_error:
    live()
    if (B/'runtime/POISONED').exists() or not any(h in str(motion_error) for h in HINTS):raise
    failed_attempt=Path(json.loads((B/'runtime/heartbeat.json').read_text())['attempt'])
    defer_capture(failed_attempt,str(motion_error));save('motion_layout_deferred',active_source=rel,active_attempt=None,deferred_layouts=len(deferred_index()['by_layout_sha256']));continue
   stages['capture_s']=time.monotonic()-t
   heartbeat=json.loads((B/'runtime/heartbeat.json').read_text());attempt=Path(heartbeat['attempt']);assert attempt.parent==B/'attempts'
   save('validating',active_source=rel,active_attempt=str(attempt),completed_phase_timings=stages.copy());t=time.monotonic();report=run_script('validate_sample.py',attempt)
   if not json.loads(report)['passed']:
    defer_capture(attempt,'Independent physical acceptance failed: '+report);save('motion_layout_deferred',active_source=rel,active_attempt=None,deferred_layouts=len(deferred_index()['by_layout_sha256']));continue
   stages['validation_s']=time.monotonic()-t
   save('nas_publish_verify_cleanup',active_source=rel,completed_phase_timings=stages.copy());t=time.monotonic();run_script(publication_script(attempt),attempt,'--cleanup-local');stages['publish_verify_cleanup_s']=time.monotonic()-t
   receipt=json.loads((B/f'reports/nas_uploads/{split}_episode{i:03d}.json').read_text());assert receipt['post_publish_full_sha256'] and receipt['local_cleanup']['completed'];delivered.add(rel)
   stages['episode_total_s']=time.monotonic()-episode_start;(B/'reports/batch_timings.jsonl').open('a').write(json.dumps({'delivery_relative':rel,'phases':stages,'completed_at':time.time()})+'\n')
   # Release only this task's remaining disk reservation after verified cleanup.
   p=B/'reports/resource_reservation.json';d=json.loads(p.read_text());coord=Path('/root/autodl-tmp/ljx-f/仿真自动化执行测试/coordination')
   with (coord/'resources/admission.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    for entry in d.get('storage',[]):entry['remaining_bytes']=0
    d['updated_at']=time.time();p.write_text(json.dumps(d,indent=2));(coord/'resources/reservations'/(d['reservation_id']+'.json')).write_text(json.dumps(d,indent=2))
   save('episode_closed_loop_complete',active_attempt=None,active_source=rel,delivered_count=len(delivered),last_timing_s=stages)
 if len(delivered)==150 and not pending_replacements():save('all_150_delivered',delivered_count=150,status='completed')
 else:save('ready_sweep_finished_deferred_pending',delivered_count=len(delivered),status='needs_motion_recovery',deferred_layouts=deferred_index())
if __name__=='__main__':
 with (B/'runtime/batch_controller.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  (B/'runtime/batch_controller.json').write_text(json.dumps({'pid':os.getpid(),'start_ticks':Path('/proc/self/stat').read_text().split()[21],'started_at':time.time()}))
  try:main()
  except BaseException as e:
   save('recoverable_error',status='needs_recovery',error=repr(e),error_traceback=traceback.format_exc());raise
