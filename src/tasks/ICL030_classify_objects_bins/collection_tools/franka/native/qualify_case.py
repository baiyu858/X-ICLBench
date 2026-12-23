"""Qualify source-specific physical actions without producing failed media."""
import copy,gzip,hashlib,json,time,traceback
import numpy as np
from semantic_success import evaluate
from batch_runtime import select_case

def qualify(c,case,max_attempts=18):
 import strategy
 settings_path=c.TASK/'inputs/franka'/case/'motion_settings.json'
 settings=json.loads(settings_path.read_text()) if settings_path.exists() else {}
 settings.setdefault('compact_motion',False);settings.setdefault('omit_final_home',True);settings.setdefault('prefer_short_routes',True);settings.setdefault('final_stability_frames',36)
 settings.setdefault('path_settle_tolerance_rad',.12);settings.setdefault('home_settle_tolerance_rad',.08);settings.setdefault('joint_velocity_limits_rad_s',[2.175]*4+[2.61]*3);settings.setdefault('release_frames',8)
 settings.setdefault('policy','Preserve per-object home routing; prefer shorter collision-checked grasps; omit only final empty home; independently verify final1s category-bin stability')
 settings_path.write_text(json.dumps(settings,indent=2))
 c.compact_motion=bool(settings.get('compact_motion',False));c.omit_final_home=bool(settings.get('omit_final_home',False))
 c.prefer_short_routes=bool(settings.get('prefer_short_routes',False))
 c.final_stability_frames=int(settings.get('final_stability_frames',66));assert c.final_stability_frames>=36
 c.path_settle_tolerance_rad=float(settings.get('path_settle_tolerance_rad',.05));c.home_settle_tolerance_rad=float(settings.get('home_settle_tolerance_rad',.025))
 c.timing_joint_velocity_limits=settings.get('joint_velocity_limits_rad_s',[2.,2.,2.,2.,2.5,2.5,2.5]);c.release_frames=int(settings.get('release_frames',12))
 adjustments={};variants={};history=[];began=time.perf_counter();c.qualification_priority_object=settings.get('initial_priority_object')
 angles=[-30,30,-60,60,-90,90]
 # Translation branches follow repeated diagnosed failures, retaining source height and role.
 pose_branches=[(-30,0),(30,0),(0,.03),(-60,.03),(60,.04),(90,.05)]
 old_history=c.TASK/'reports/qualification'/case/'history.json'
 if old_history.exists():
  previous=json.loads(old_history.read_text());counts={}
  if previous:
   stamp=str(int(time.time()));(old_history.parent/('history_before_'+stamp+'.json')).write_text(json.dumps(previous,indent=2))
   for entry in previous:
    if 'Cooperative qualification stop' in (entry.get('error') or ''):continue
    label=entry.get('active')
    if label and any(term in (entry.get('error') or '') for term in ('Physical grasp','No complete continuous','No collision-checked continuous','Held object slipped')):c.qualification_priority_object=label
    if label:counts[label]=counts.get(label,0)+1
   for change in previous[-1].get('adjustments',[]):adjustments[change['object']]=change
   for label,count in counts.items():
    variants[label]=min(count,3)
    if count>=1 and label not in adjustments and label in c.rigid and any(e.get('active')==label and 'No complete continuous grasp-transfer' in (e.get('error') or '') for e in previous):
     original=next(inst for group in json.loads((c.TASK/'inputs/franka'/case/'effective_scene.json').read_text())['effective_layout']['Rigid'].values() for inst in group if inst['label']==label)
     xy=np.asarray(original['default_pos'][:2]);direction=xy-np.array([-.35 if xy[0]<0 else .35,-.45]);direction/=max(np.linalg.norm(direction),1e-9)
     adjustments[label]={'object':label,'yaw_delta_rad':adjustments.get(label,{}).get('yaw_delta_rad',0),'position_delta_m':np.r_[direction*.04,0.].tolist(),'reason':'Repeated physical/planning failures in preserved prior qualification history','prior_failure_count':count}

 for attempt in range(max_attempts):
  if (c.RUNTIME/'STOP_QUALIFICATION').exists():raise RuntimeError('Cooperative qualification stop requested; scene retained')
  started=time.perf_counter();error=None;verdict=None;receipt=None;c.record_diagnostic=False
  try:
   receipt=select_case(c,case,list(adjustments.values()));c.report={};c.frames=0;c.step=0;c.diagnostic_rows=[];c.diagnostic_samples=[];c.record_diagnostic=True
   strategy.run(c)
   verdict=evaluate(c.diagnostic_samples,c.manifest)
   if not verdict['success']:raise RuntimeError('Semantic final failure '+json.dumps(verdict))
   if len(c.diagnostic_rows)>=1797:raise RuntimeError('Qualified physical duration exceeds59.9s')
  except Exception as exc:
   error=str(exc)
   if isinstance(exc,AssertionError) and exc.args and isinstance(exc.args[0],list) and exc.args[0] and all(isinstance(row,dict) and 'label' in row and 'error_m' in row for row in exc.args[0]):
    displaced=max(exc.args[0],key=lambda row:row['error_m'])
    if displaced['label'] in c.rigid:c.active=displaced['label'];error='Initial settling displaced '+c.active+': '+json.dumps(exc.args[0])
   if verdict is None:verdict={'success':False,'error':error}
  finally:c.record_diagnostic=False;c.held=None
  entry={'attempt':attempt,'wall_s':time.perf_counter()-started,'frames':len(c.diagnostic_rows),'error':error,'active':c.active,'adjustments':copy.deepcopy(list(adjustments.values())),'report':copy.deepcopy(c.report),'verdict':verdict};history.append(entry)
  folder=c.TASK/'reports/qualification'/case;folder.mkdir(parents=True,exist_ok=True);(folder/'history.json').write_text(json.dumps(history,indent=2))
  if error=='Qualified physical duration exceeds59.9s' and verdict.get('success') and (not c.prefer_short_routes or not c.omit_final_home or c.final_stability_frames>36):
   # Preserve successful object poses/order; refine only nonsemantic route/tail overhead.
   c.prefer_short_routes=True;c.omit_final_home=True;c.final_stability_frames=36
   c.qualification_priority_object=c.report['object_order'][0]
   settings.update(prefer_short_routes=True,omit_final_home=True,final_stability_frames=36,initial_priority_object=c.qualification_priority_object,recovery_reason='Semantic success exceeded59.9s; use clean008-verified shorter valid routes and final-tail refinement')
   settings_path.write_text(json.dumps(settings,indent=2));continue
  if not error:
   raw=json.dumps({'source_episode':c.effective['source_episode'],'source_layout_sha256':c.effective['original_layout_sha256'],'rows':c.diagnostic_rows},separators=(',',':')).encode();plan=c.TASK/'inputs/franka'/case/'qualified_actions.json.gz';plan.write_bytes(gzip.compress(raw,compresslevel=3));effective=c.TASK/'inputs/franka'/case/'qualified_effective_scene.json';effective.write_text(json.dumps(c.effective,indent=2));proof={'passed':True,'case':case,'source_episode':c.effective['source_episode'],'source_layout_sha256':c.effective['original_layout_sha256'],'action_sha256':hashlib.sha256(raw).hexdigest(),'compressed_sha256':hashlib.sha256(plan.read_bytes()).hexdigest(),'action_plan':str(plan),'qualified_effective_scene':str(effective),'frames':len(c.diagnostic_rows),'duration_s':len(c.diagnostic_rows)/30,'wall_s':time.perf_counter()-began,'attempts':attempt+1,'verdict':verdict,'adjustments':list(adjustments.values()),'scene_switch':receipt,'motion_policy':'Native implicit PD with physical robot/gripper commands; source-specific qualification and replay, independent final capture validation'};(folder/'passed.json').write_text(json.dumps(proof,indent=2));return proof
  # Every retry changes one diagnosed failing object's initialization, never edits a recording.
  if not any(term in error for term in ['Physical grasp','No complete continuous','No collision-checked continuous','Held object slipped','Semantic final failure','Initial settling displaced']):raise RuntimeError('Non-grasp failure needs diagnosis: '+error)
  label=c.active
  if error.startswith('Semantic final failure'):
   failed=[n for n,m in verdict.get('metrics',{}).items() if not m.get('center_inside',True) or not m.get('supported_height',True)]
   if failed:label=failed[0]
  if not label or label not in c.rigid:raise RuntimeError('Non-grasp failure needs diagnosis: '+error)
  c.qualification_priority_object=label
  variant=variants.get(label,0)
  if variant>=len(pose_branches):raise RuntimeError('Pose branches exhausted for '+case+' '+label+': '+error)
  angle,distance=pose_branches[variant]
  distance=max(distance,float(np.linalg.norm(adjustments.get(label,{}).get('position_delta_m',[0,0,0]))))
  layout=json.loads((c.TASK/'inputs/franka'/case/'effective_scene.json').read_text())['effective_layout']
  original=next(inst for group in layout['Rigid'].values() for inst in group if inst['label']==label)
  xy=np.asarray(original['default_pos'][:2]);base=np.array([-.35 if xy[0]<0 else .35,-.45]);direction=xy-base;direction=direction/max(np.linalg.norm(direction),1e-9);offset=np.r_[direction*distance,0.]
  policy='after diagnosed failures, move up to5cm horizontally away from nearest robot base, same object and task role'
  # hard022 and hard030: the radial branch approaches the blue bin and blocks
  # pen descent; a 4cm frontward offset qualified both on the first retry.
  if original['category']=='pen' and distance>0 and any(e.get('active')==label and 'No complete continuous grasp-transfer' in (e.get('error') or '') for e in history):
   blue=next(inst for group in layout['Geometry'].values() for inst in group if inst['label']=='basket1')
   bin_xy=np.asarray(blue['default_pos'][:2])
   if xy[1]<bin_xy[1] and np.linalg.norm(xy-bin_xy)<.23 and np.linalg.norm(xy+offset[:2]-bin_xy)<np.linalg.norm(xy-bin_xy):
    offset=np.array([0.,-max(distance,.04),0.])
    policy='after diagnosed pen contact-path failures near blue bin, use hard022/hard030 verified frontward clearance; up to5cm XY, same Z, asset and task role'
  adjustments[label]={'object':label,'yaw_delta_rad':float(np.deg2rad(angle)),'position_delta_m':offset.tolist(),'reason':error[:2000],'failed_qualification_attempt':attempt,'policy':policy};variants[label]=variant+1
 raise RuntimeError('Qualification attempt bound exhausted: '+case)
