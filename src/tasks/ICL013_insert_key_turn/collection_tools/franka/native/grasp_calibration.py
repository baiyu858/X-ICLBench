"""Finite upright-lock physical grasp calibration in the same resident scene."""
import json,time,hashlib
from pathlib import Path

def atomic(path,value):
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def key(g,recipe=None):
 import qualification_scope
 control=g['control'];recipe=json.loads(json.dumps(control.recipe if recipe is None else recipe))
 # The probe picks up only the lock, with the key arm stationary at home.
 # Insertion, key grip, presentation and post-unlock release never run here.
 for name in ['key_grip_offset_by_source','insertion_depth_by_source_m','side_operation_presentation_by_source','full_turn_presentation_by_source','slot_vertical_release_by_source','key_jaw_yaw_by_source_deg','key_pickup_joint_margin_by_source_rad','pickup_lift_joint_seed_by_source','forearm_self_clearance_by_source','empty_forearm_escape_by_source']:
  recipe.pop(name,None)
 recipe['insertion_depth_m']=.032
 physical=qualification_scope.signature(control.TASK,recipe,control.common['_sha256'],control.source_case,control.effective)
 return hashlib.sha256(json.dumps(dict(identity_version=2,physical=physical,layout=control.effective['effective_layout'],probe_sha256=hashlib.sha256((control.TASK/'code/repairs/probe_lock_hold_clearance.py').read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()

def run(g):
 if g.get('_lock_calibration_active'):return
 control=g['control'];task=control.TASK;case=control.source_case
 import qualification_scope
 if qualification_scope.group(case,control.effective).split('/')[1]!='upright':return
 path=task/'reports/grasp_calibrations'/case.replace('/','_')/'result.json';path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():
  proof=json.loads(path.read_text())
  if proof.get('passed') and proof.get('identity')==key(g):return
 # Search complete native grasp chains before spending real physical probes.
 # Cached, matching measured grasps above remain reusable.
 import upright_grasp_preview
 import importlib
 importlib.reload(upright_grasp_preview)
 preview=upright_grasp_preview.prepare(control)
 if preview['status']!='passed':raise RuntimeError('No complete bounded upright-lock grasp chain at measured source pose: '+case)
 previous_proof=json.loads(path.read_text()) if path.exists() else {}
 began=time.monotonic();progress_path=task/'reports/batch_progress.json';saved=json.loads(progress_path.read_text());rows=[];passed=False
 policy=json.loads((task/'configs/motion_recipe.json').read_text());override=policy.get('slot_grasp_by_source',{}).get(case,{})
 preferred=override.get('wrist_back_tilt_deg',policy.get('upright_lock_wrist_back_tilt_deg',policy['lock_wrist_back_tilt_deg']))
 angles=list(dict.fromkeys([float(preferred)]+([-25.,-30.,-35.] if float(preferred)<0 else [25.,30.,35.])))
 switch=task/'code/repairs/switch_source.py';probe=task/'code/repairs/probe_lock_hold_clearance.py'
 g['_lock_calibration_active']=True
 try:
  for angle in angles:
   progress=dict(saved,stage='calibrating_lock_grasp',source=case,updated_at=time.time(),calibration_wrist_deg=angle);atomic(progress_path,progress)
   recipe=json.loads((task/'configs/motion_recipe.json').read_text());entry=recipe.setdefault('slot_grasp_by_source',{}).setdefault(case,{})
   entry.update(wrist_back_tilt_deg=angle,reason='Finite measured upright-lock grasp/transport clearance calibration; source desktop and initial poses retained')
   atomic(task/'configs/motion_recipe.json',recipe)
   exec(compile(switch.read_bytes(),str(switch),'exec'),g)
   exec(compile(probe.read_bytes(),str(probe),'exec'),g)
   result=json.loads((task/'runtime/last_lock_hold_clearance.json').read_text());result['wrist_deg']=angle;rows.append(result)
   error=str(result.get('error','')).lower()
   if any(token in error for token in ['cuda','device-side assert','illegal memory access','context is destroyed']):raise RuntimeError('Stop calibration after GPU/context failure: '+error)
   if result['passed']:
    measured=json.loads(Path(result['path']).read_text());approach=measured['report']['selected_grasp_approach_seeds']['slot'];branch=float(approach['branch']);recipe=json.loads((task/'configs/motion_recipe.json').read_text());recipe.setdefault('grasp_branch_by_source',{}).setdefault(case,{})['slot']=branch;recipe.setdefault('grasp_joint_seed_by_source',{}).setdefault(case,{}).setdefault('slot',{})[str(branch)]=approach['joint_seed'];atomic(task/'configs/motion_recipe.json',recipe);g['control'].recipe=recipe
    measured['actual_passed_approach']=approach;atomic(Path(result['path']),measured);result['actual_passed_approach']=approach;passed=True;break
  proof=dict(source=case,passed=passed,ever_failed=bool(previous_proof.get('ever_failed') or any(not r['passed'] for r in rows)),identity=key(g),wall_s=time.monotonic()-began,rows=rows,created_unix=time.time(),scope='Measured lock grasp only; no delivery. Native full-task qualification/independent acceptance remain authoritative.')
  atomic(path,proof)
  if not passed:raise RuntimeError('Finite automatic upright-lock grasp calibration exhausted: '+case)
  # Remove every real diagnostic motion before any qualification or media.
  exec(compile(switch.read_bytes(),str(switch),'exec'),g)
 finally:
  g['_lock_calibration_active']=False
  latest=json.loads(progress_path.read_text());latest.update(stage=saved['stage'],source=case,updated_at=time.time());atomic(progress_path,latest)
