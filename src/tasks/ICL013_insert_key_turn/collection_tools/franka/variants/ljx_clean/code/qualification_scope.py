"""Skip duplicate full preflights only after one matching closed-loop delivery.

Groups separate source orientation, key hand and clean/hard. Every formal task
still executes real physics and independent full acceptance/NAS verification.
"""
import json,hashlib
from pathlib import Path
from qualification_identity import motion_sha

def signature(task,recipe,hardware_sha,source=None,effective=None):
 physical={k:v for k,v in recipe.items() if k not in ['status','qualification_scope']}
 # Compare the policy actually applied to this source, not unrelated overrides.
 if source is not None:
  override=physical.pop('slot_grasp_by_source',{}).get(source,{})
  physical['slot_grip_offset_local_m']=override.get('offset_local_m',physical['slot_grip_offset_local_m'])
  if effective is None:effective=json.loads((task/'inputs/franka'/source/'effective_scene.json').read_text())
  upright=group(source,effective).split('/')[1]=='upright'
  side_slopes=physical.pop('side_grasp_slope_by_source_deg',{})
  if group(source,effective).split('/')[1]!='side':physical.pop('side_lock_grasp_policy',None)
  elif side_slopes:
   physical['side_lock_grasp_policy']=dict(physical['side_lock_grasp_policy'],slope_deg=float(side_slopes.get(source,30.)))
  default_tilt=physical.pop('upright_lock_wrist_back_tilt_deg',physical.get('lock_wrist_back_tilt_deg',0.))
  physical['lock_wrist_back_tilt_deg']=override.get('wrist_back_tilt_deg',default_tilt if upright else physical.get('lock_wrist_back_tilt_deg',0.))
  physical['key_grip_offset_local_m']=physical.pop('key_grip_offset_by_source',{}).get(source,physical['key_grip_offset_local_m'])
  if 'insertion_depth_by_source_m' in physical:
   physical['insertion_depth_m']=float(physical.pop('insertion_depth_by_source_m').get(source,.032))
  physical['operation_lock_yaw_deg']=physical.pop('operation_lock_yaw_by_source_deg',{}).get(source,0.)
  physical.pop('grasp_branch_by_source',None) # Source-specific native branch selections are planning input data.
  physical['key_return_yaw_deg']=physical.pop('key_return_yaw_by_source_deg',{}).get(source,0.)
  applied_seeds=physical.pop('grasp_joint_seed_by_source',{}).get(source,{})
  # Actual seed coordinates are per-layout planning data, like source poses.
  # Hints and selected solver branches require fresh bounded IK, complete
  # native grasp/turn checks and real physical acceptance at runtime.
  # Seed coordinates and branch hint keys are per-source planning data; every formal still checks native paths and real physics.
  is_side=group(source,effective).split('/')[1]=='side'
  wait_frames=physical.pop('side_source_wait_frames_by_source',{}).get(source,0)
  physical['side_source_wait_frames']=wait_frames if is_side else 0
  retreat=physical.pop('side_empty_retreat_lift_by_source_m',{}).get(source,0.)
  physical['side_empty_retreat_lift_m']=retreat if is_side else 0.
  full_turn=physical.pop('full_turn_presentation_by_source',{}).get(source,False)
  physical['full_turn_presentation']=True if is_side else bool(full_turn)
  physical['key_jaw_yaw_deg']=physical.pop('key_jaw_yaw_by_source_deg',{}).get(source,0.)
  physical['descent_refinement_iteration_policy']=physical.pop('descent_refinement_iterations_by_source',{}).get(source,{})
  presentation=physical.pop('side_operation_presentation_by_source',{}).get(source,{})
  # Upright/inverted full-turn presentation consumes the same preference.
  physical['side_operation_presentation_policy']={key:value for key,value in presentation.items() if key!='provenance'} if is_side or full_turn else {}
  # Remaining overrides also change physical execution. Compare this source's
  # applied value, never the entire mapping shared by all layouts. In particular
  # a slow far approach on038 must not qualify a nominal-speed039 approach.
  for override_key in list(physical):
   if 'by_source' in override_key:
    mapping=physical.pop(override_key)
    if not isinstance(mapping,dict):raise RuntimeError('Invalid source override map '+override_key)
    physical[override_key.replace('by_source','applied_source')]=mapping.get(source)
 dependencies={name:hashlib.sha256((task/'code'/name).read_bytes()).hexdigest() for name in ['planner_replay.py','planner_tolerance.py','task_bimanual.py','side_presentation.py','interarm_geometry.py','paired_pickup_parking.py','contact_acceptance.py','hard_source_scene.py']}
 return hashlib.sha256(json.dumps(dict(identity_version=7,recipe=physical,physical_controller=motion_sha(task/'code/key_control.py'),motion_dependencies=dependencies,hardware_sha256=hardware_sha),sort_keys=True).encode()).hexdigest()

def group(source,effective):
 layout=effective['effective_layout'];w,x,y,z=layout['Geometry']['key_slot'][0]['default_ori'];up=1-2*(x*x+y*y)
 orientation='upright' if up>.95 else 'inverted' if up<-.95 else 'side'
 hand='right' if layout['Rigid']['key'][0]['default_pos'][0]>=layout['Geometry']['key_slot'][0]['default_pos'][0] else 'left'
 return source.split('/')[0]+'/'+orientation+'/key_'+hand

def verified_sources(task,expected_signature,expected_group):
 found=[]
 for path in sorted((task/'reports/nas_uploads').glob('*.json')):
  receipt=json.loads(path.read_text())
  if not(receipt.get('status')=='verified' and receipt.get('published_reverified') and receipt.get('local_cleanup',{}).get('completed')):continue
  source=receipt['source_episode'];report=task/'reports'/(source.replace('/','_')+'_collection.json')
  if source.startswith('hard/') and not receipt.get('qualified_source_distractor_asset_closures'):continue
  if not report.exists():continue
  result=json.loads(report.read_text()).get('result',{})
  if result.get('physical_motion_signature')==expected_signature and result.get('motion_qualification_group')==expected_group:found.append(source)
 return sorted(set(found))

def apply(task,source,effective,hardware_sha):
 path=task/'configs/motion_recipe.json';recipe=json.loads(path.read_text())
 # Resolve a source-specific side jaw slope into the exact policy consumed by
 # the unchanged motion controller. The established nominal slope is30deg.
 if recipe.get('side_grasp_slope_by_source_deg'):
  recipe['side_lock_grasp_policy']=dict(recipe['side_lock_grasp_policy'],slope_deg=float(recipe['side_grasp_slope_by_source_deg'].get(source,30.)))
 if recipe.get('insertion_depth_by_source_m'):
  recipe['insertion_depth_m']=float(recipe['insertion_depth_by_source_m'].get(source,.032))
 sig=signature(task,recipe,hardware_sha,source,effective);key=group(source,effective);closed=verified_sources(task,sig,key)
 reach_path=task/'reports'/('initial_reachability_'+source.replace('/','_')+'.json')
 reach=json.loads(reach_path.read_text()) if reach_path.exists() else {}
 known_failure=bool(reach.get('ever_failed') or reach.get('passed') is False)
 for folder in ('formal_palm_failures','formal_key_approach_failures','formal_insertion_branch_failures','formal_turn_branch_failures','formal_group_insertion_branch_failures','formal_empty_home_contact_failures','formal_group_engagement_loss_failures','formal_qualified_engagement_loss_failures'):
  formal_path=task/'reports'/folder/(source.replace('/','_')+'.json')
  if formal_path.exists():
   formal=json.loads(formal_path.read_text())
   known_failure=known_failure or bool(formal['source']==source and formal['archive_verified'] and formal['source_preflight_required'])
 calibration_path=task/'reports/grasp_calibrations'/source.replace('/','_')/'result.json'
 if calibration_path.exists():
  calibration=json.loads(calibration_path.read_text());known_failure=known_failure or calibration.get('ever_failed',False) or any(not row.get('passed',False) for row in calibration.get('rows',[]))
 if not known_failure:
  known_failure=any(json.loads(p.read_text()).get('status')=='qualification_failed' for p in (task/'reports/qualifications'/source.replace('/','_')).glob('*/result.json'))
 scope=dict(group=key,minimum_closed_loop_sources=1,verified_sources=closed,physical_motion_signature=sig,scope='this source orientation, key hand and clean/hard split only')
 if known_failure:scope['known_source_failure_requires_preflight']=True
 recipe['status']='validated' if len(closed)>=1 and not known_failure else 'candidate';recipe['qualification_scope']=scope
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(recipe,indent=2));temp.replace(path)
 report=task/'reports'/('qualification_scope_'+source.replace('/','_')+'.json');report.write_text(json.dumps(scope,indent=2))
 return scope
