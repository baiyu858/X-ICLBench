"""No-physics reachability gate before skipping a previously qualified class."""
import json,numpy as np
from scipy.spatial.transform import Rotation

def verify(control):
 from key_control import topdown
 report_path=control.TASK/'reports'/('initial_reachability_'+control.source_case.replace('/','_')+'.json')
 previous=json.loads(report_path.read_text()) if report_path.exists() else {}
 ever_failed=previous.get('ever_failed',False) or previous.get('passed') is False
 rows=[]
 slotq=control.effective['effective_layout']['Geometry']['key_slot'][0]['default_ori'];side_source=abs(1-2*(slotq[1]**2+slotq[2]**2))<.95
 for label in (['key','slot'] if control.recipe.get('status')=='validated' and not side_source else ['key']):
  side=control.assignment[label];p,rot=control.pose(label);viable=False
  required=control.recipe.get('grasp_branch_by_source',{}).get(control.source_case,{}).get(label)
  for branch in ([required] if required is not None else [1.,-1.]):
   if label=='key':
    offset=np.asarray(control.recipe.get('key_grip_offset_by_source',{}).get(control.source_case,control.recipe['key_grip_offset_local_m']));tool=topdown(rot[:,1]*branch)
    yaw=float(control.recipe.get('key_jaw_yaw_by_source_deg',{}).get(control.source_case,0.))
    if yaw:tool=Rotation.from_euler('z',yaw,degrees=True).as_matrix()@tool
   else:
    # Source-pose classes needing adaptation remain candidate until real proofs.
    override=control.recipe.get('slot_grasp_by_source',{}).get(control.source_case,{})
    offset=np.asarray(override.get('offset_local_m',control.recipe['slot_grip_offset_local_m']),dtype=float).copy();sign=1. if rot[2,2]>=0 else -1.
    if sign<0:offset[2]=.044-offset[2]
    tool=topdown(rot[:,1]*branch)
    tool=Rotation.from_rotvec(-sign*np.radians(override.get('wrist_back_tilt_deg',control.recipe.get('upright_lock_wrist_back_tilt_deg',control.recipe.get('lock_wrist_back_tilt_deg',0.)) if rot[2,2]>.95 else control.recipe.get('lock_wrist_back_tilt_deg',0.)))*tool[:,1]).as_matrix()@tool
   goal=p+rot@offset+[0,0,.09]-tool@np.array([0,0,control.r['tcp_offset_m']]);path=control.plan(side,goal,tool)
   rows.append(dict(label=label,branch=branch,status=path['status']));viable=viable or path['status']=='Success'
  if not viable:
   (control.TASK/'reports'/('initial_reachability_'+control.source_case.replace('/','_')+'.json')).write_text(json.dumps(dict(passed=False,ever_failed=True,rows=rows,physics_executed=False),indent=2))
   raise RuntimeError('Initial reachability gate failed '+label+'; no formal media started')
 if side_source:
  from side_grasp_preview import prepare
  preview=prepare(control);rows.append(dict(label='slot',side_grasp_preview=preview))
  if preview['status']=='no_complete_chain':
   report_path.write_text(json.dumps(dict(passed=False,ever_failed=True,rows=rows,physics_executed=False),indent=2))
   raise RuntimeError('Initial side-grasp full-chain preview failed; no formal media started')
 result=dict(passed=True,ever_failed=ever_failed,rows=rows,physics_executed=False)
 (control.TASK/'reports'/('initial_reachability_'+control.source_case.replace('/','_')+'.json')).write_text(json.dumps(result,indent=2));return result
