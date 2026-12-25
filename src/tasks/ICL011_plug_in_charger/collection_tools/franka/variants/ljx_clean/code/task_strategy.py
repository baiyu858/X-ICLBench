"""Measured grasp, physical reorientation, two-blade insertion, release and home."""
from pathlib import Path
import json,numpy as np
from scipy.spatial.transform import Rotation
from acceptance_policy import stability,POLICY_VERSION
from grasp_route import choose as choose_grasp_route
from tasks.ICL011_plug_in_charger.collection_tools.expert.success import insertion_metrics

def configure(c):
 c.geometry=json.loads((c.TASK/'configs/charger_socket_geometry.json').read_text());c.native_boxes={}
 for n in ['charger','socket']:
  p=Path(c.effective['asset_bindings'][n]['runtime_path']).with_name('metadata.json');c.native_boxes[n]=json.loads(p.read_text())['geometry']['aligned_bbox']['vertices']
 c.pair=c.geometry['socket_pairs'][1]
 source_grasp=list(c.geometry['grasp_local_m']);overrides=c.TASK/'configs/grasp_contact_overrides.json'
 if overrides.exists() and c.source_case in json.loads(overrides.read_text()):
  grasp=np.asarray(json.loads(overrides.read_text())[c.source_case],dtype=float)
  bounds=np.asarray(c.geometry['body_bounds_m']);assert np.all(grasp>=bounds[0]) and np.all(grasp<=bounds[1])
  c.geometry['grasp_local_m']=grasp.tolist()
 c.report['source_grasp_local_m']=source_grasp;c.report['grasp_local_m_used']=list(c.geometry['grasp_local_m']);c.save()
def object_goal(c,s,p,rot,phase,linear=False):
 if linear and phase in ('align_above_holes','approach_holes','insert_blades','fine_insert_feedback'):
  hp,hr=c.hand(s);op,orr=c.pose('charger');new_translation=hr.T@(op-hp)
  drift=float(np.linalg.norm(new_translation-c.grasp_translation))
  c.report.setdefault('contact_grasp_feedback',[]).append({'phase':phase,'relative_translation_change_m':drift})
  if drift>.03:raise RuntimeError('Charger slipped beyond bounded contact feedback range')
  c.grasp_translation=new_translation;c.grasp_rotation=hr.T@orr
 handrot=rot@c.grasp_rotation.T;handpos=np.asarray(p)-handrot@c.grasp_translation
 if phase=='align_above_holes' and (c.report.get('socket_transfer') or hasattr(c,'hard_guard')):
  # This endpoint is still above contact. Let collision-aware planning select
  # a feasible redundant arm branch before the short local insertion stroke.
  try:c.move_hand(s,handpos,handrot,phase,speed=.9)
  except RuntimeError as exc:
   if not (str(exc).startswith('Planning failed '+phase+':') or str(exc).startswith('Actual free-space path intersects')):raise
   c.report.setdefault('alignment_planner_recovery',[]).append({'reason':str(exc),'strategy':'original local approach after free-space planning rejection; same endpoint and actual mesh checks'});c.save()
   c.line_hand(s,handpos,handrot,phase,spacing=.004,speed=.65)
 elif linear:c.line_hand(s,handpos,handrot,phase,spacing=.004,speed=.65)
 else:c.move(s,handpos,handrot,phase)

def run_task(c):
 configure(c)
 c.report['socket_insertion_feedback_displacement_limit_m']=.05
 relocation_cases=c.TASK/'configs/socket_relocation_cases.json'
 if relocation_cases.exists() and c.source_case in json.loads(relocation_cases.read_text()):
  if hasattr(c,'hard_guard'):
   c.report['hard_socket_first_recovery']={'cause':'documented prior original-socket contact-path rejection','strategy':'source-X5 physical socket relocation before charger planning; unchanged source clutter and actual mesh guards'};c.save()
  from socket_transfer import relocate
  relocate(c)
 s='left' if c.pose('charger')[0][0]<0 else 'right';p0,r0=c.pose('charger');initial=p0.copy();sp,sr=c.pose('socket');socket_initial=sp.copy()
 # Panda's jaw Y closes across the body's local X; TCP Z points downward.
 local_tool=np.column_stack([[0,1,0],[1,0,0],[0,0,-1]])
 try:s,tool,rotation_center,selected_seated_rotation=choose_grasp_route(c,p0,r0,sp,sr)
 except RuntimeError as exc:
  if not hasattr(c,'hard_guard') or c.report.get('socket_transfer') or not str(exc).startswith('No collision-aware nominal grasp/transfer route'):raise
  c.report['hard_socket_first_recovery']={'cause':str(exc),'strategy':'one source-X5 physical socket relocation, target mesh checked against unchanged source clutter before motion'};c.save()
  from socket_transfer import relocate
  relocate(c)
  p0,r0=c.pose('charger');initial=p0.copy();sp,sr=c.pose('socket');socket_initial=sp.copy()
  s,tool,rotation_center,selected_seated_rotation=choose_grasp_route(c,p0,r0,sp,sr)
 grasp=p0+r0@np.asarray(c.geometry['grasp_local_m'])
 if hasattr(c,'hard_guard'):
  c.return_trace_side=s;c.return_joint_trace=[np.asarray(c.rm.get_joint(c.robots[s])[0]).copy()]
 c.grips[s]=.04;c.move(s,grasp+[0,0,.10]-tool@[0,0,c.r['tcp_offset_m']],tool,'approach_charger')
 c.line_hand(s,grasp-tool@[0,0,c.r['tcp_offset_m']],tool,'descend_to_body',speed=.6)
 c.grips[s]=0.;c.tick('physical_pinch',18)
 hp,hr=c.hand(s);op,orr=c.pose('charger');c.grasp_translation=hr.T@(op-hp);c.grasp_rotation=hr.T@orr
 object_goal(c,s,initial+[0,0,.13],r0,'lift_charger',linear=True)
 p,r=c.pose('charger');lift=float(p[2]-initial[2]);c.report['measured_lift_m']=lift;c.save()
 if lift<.04:raise RuntimeError('Physical charger grasp/lift failed')
 hp,hr=c.hand(s);op,orr=c.pose('charger');c.grasp_translation=hr.T@(op-hp);c.grasp_rotation=hr.T@orr
 desired_rot=selected_seated_rotation;relative_seated_rot=sr.T@desired_rot;local=np.r_[c.pair['center_xy_m'],c.geometry['socket_surface_z_m']];seated=sp+sr@local
 high=max(float(initial[2]+.17),float(seated[2]+.14));raised=np.array([p[0],p[1],high])
 object_goal(c,s,raised,r0,'raise_clear')
 if np.linalg.norm(rotation_center-raised)>.05:
  object_goal(c,s,rotation_center,r0,'move_to_clear_rotation_workspace')
  raised=rotation_center
 try:object_goal(c,s,raised,desired_rot,'orient_blades_down')
 except RuntimeError as exc:
  if not (str(exc).startswith('Planning failed orient_blades_down:') or str(exc).startswith('Actual free-space path intersects')):raise
  c.report['orientation_recovery']='collision-checked posture-preserving raise then orientation after pre-execution direct planning rejection'
  c.report['orientation_recovery_reason']=str(exc);c.save()
  recovery_center=np.asarray(c.pose('charger')[0]).copy();recovery_center[2]=max(float(recovery_center[2]),high+.10)
  c.report['orientation_recovery_raised_workspace_m']=recovery_center.tolist();c.save()
  object_goal(c,s,recovery_center,r0,'raise_for_orientation_recovery')
  object_goal(c,s,recovery_center,desired_rot,'orient_blades_down_in_clear_workspace')
  rotation_center=recovery_center
 hp,hr=c.hand(s);op,orr=c.pose('charger');c.grasp_translation=hr.T@(op-hp);c.grasp_rotation=hr.T@orr
 if rotation_center[2]>high+.05:
  c.report['raised_rotation_transfer']={'rotation_center_m':rotation_center.tolist(),'high_socket_waypoint_m':(seated+[0,0,.24]).tolist(),'physical_execution':True};c.save()
  object_goal(c,s,seated+[0,0,.24],desired_rot,'transfer_high_above_socket')
 object_goal(c,s,seated+[0,0,.14],desired_rot,'transfer_above_socket')
 hp,hr=c.hand(s);op,orr=c.pose('charger')
 if op[2]-initial[2]<.04:raise RuntimeError('Charger lost during transfer')
 c.grasp_translation=hr.T@(op-hp);c.grasp_rotation=hr.T@orr
 object_goal(c,s,seated+[0,0,.026],desired_rot,'align_above_holes',linear=True)
 object_goal(c,s,seated+[0,0,.0155],desired_rot,'approach_holes',linear=True)
 for above in np.linspace(.015,0,21):
  state=c.states();sp_now=np.asarray(state['socket']['position_m'])
  if np.linalg.norm(sp_now-socket_initial)>.05:raise RuntimeError('Socket moved beyond bounded insertion feedback range')
  sp_now,sr_now=c.pose('socket');seated=sp_now+sr_now@local;desired_rot=sr_now@relative_seated_rot
  target=seated+[0,0,float(above)];object_goal(c,s,target,desired_rot,'insert_blades',linear=True)
  if above<.004:
   metric=insertion_metrics(c.states(),c.geometry,c.pair,c.native_boxes)
   if metric['passed']:break
 for feedback_tick in range(8):
  if insertion_metrics(c.states(),c.geometry,c.pair,c.native_boxes)['passed']:break
  sp_now,sr_now=c.pose('socket');seated=sp_now+sr_now@local;desired_rot=sr_now@relative_seated_rot
  object_goal(c,s,seated,desired_rot,'fine_insert_feedback',linear=True);c.tick('fine_insert_settle',3)
 c.tick('insertion_settle',12)
 metric=insertion_metrics(c.states(),c.geometry,c.pair,c.native_boxes);c.report['before_release_insertion']=metric;c.save()
 if not metric['passed']:raise RuntimeError('Both-blade physical insertion gate failed before release')
 c.grips[s]=.04;c.tick('release_charger',12)
 if hasattr(c,'hard_guard'):
  c.return_trace_side=None;reverse=np.asarray(c.return_joint_trace[::-1])
  c.report['physical_return_policy']={'strategy':'physically retrace measured forward arm joints with open fingers','recorded_waypoints':len(reverse),'speed_rad_s':1.8,'new_physics_execution':True};c.save()
  return_path={'status':'Success','position':reverse};return_phase='withdraw_and_return_measured_path'
  reverse_clear=c.hard_guard.path_clear(s,reverse)
  extended_recovery=bool(c.report.get('hard_socket_first_recovery') and (c.report.get('raised_rotation_transfer') or c.report.get('auxiliary_arm_motion')))
  if not reverse_clear or extended_recovery:
   planner=c.rm.planner[c.robots[s].robot_name]
   candidate=planner.plan_joint(np.asarray(c.rm.get_joint(c.robots[s])[0]),c.home[s])
   candidate_clear=candidate['status']=='Success' and c.hard_guard.path_clear(s,candidate['position'])
   if not reverse_clear and not candidate_clear:raise RuntimeError('Open-finger measured return path and alternate home plan intersect or are infeasible')
   if candidate_clear:
    reverse_arc=float(np.max(np.abs(np.diff(reverse,axis=0)),axis=1).sum())
    candidate_points=np.vstack([np.asarray(c.rm.get_joint(c.robots[s])[0]),np.asarray(candidate['position'])])
    candidate_arc=float(np.max(np.abs(np.diff(candidate_points,axis=0)),axis=1).sum())
    c.report['physical_return_policy']['compared_joint_arc_rad']={'measured_reverse':reverse_arc,'planned_home':candidate_arc}
    if not reverse_clear or candidate_arc+2.1<reverse_arc:
     return_path=candidate;return_phase='withdraw_and_return_planned_path'
     c.report['physical_return_policy'].update(alternate_strategy='collision-aware home joint plan after reverse rejection or at least 1s estimated physical travel saving in extended recovery',alternate_prechecked=True);c.save()
  c.run_path(s,return_path,return_phase,speed=1.8)
 else:
  hp,hr=c.hand(s);c.line_hand(s,hp+[0,0,.08],hr,'withdraw_open_fingers',speed=.8)
 if hasattr(c,'aux_return_path'):
  other=c.aux_return_side
  if not c.hard_guard.path_clear(other,c.aux_return_path):raise RuntimeError('Auxiliary arm physical return path intersects guarded geometry')
  c.run_path(other,{'status':'Success','position':c.aux_return_path},'restore_'+other+'_arm_after_clearance',speed=1.6)
  c.report['auxiliary_arm_motion']['physically_restored']=True;c.save()
 for side in ['left','right']:
  if np.max(abs(np.asarray(c.rm.get_joint(c.robots[side])[0])-c.home[side]))<.025:
   c.targets[side]=c.home[side].copy();c.grips[side]=.04;c.tick('return_'+side+'_home_hold',3)
  else:
   planner=c.rm.planner[c.robots[side].robot_name];path=planner.plan_joint(np.asarray(c.rm.get_joint(c.robots[side])[0]),c.home[side]);c.run_path(side,path,'return_'+side+'_home',speed=1.6);c.grips[side]=.04
 c.tick('final_stable',61)
 last=c.final_window;metrics=[insertion_metrics(row['states'],c.geometry,c.pair,c.native_boxes) for row in last]
 checks={'both_blades_inserted_every_final_sample':all(m['passed'] for m in metrics),'final_stable_window_at_least_2_s':len(last)>=61 and last[-1]['timestamp']-last[0]['timestamp']>=1.99,'source_objects_not_commanded':c.report['object_pose_commands_after_recording_start']==0,'no_attachment_constraints':c.report['grasp_attachment_constraints']==0,'measured_lift':lift>.04,'duration_strictly_under_40_s':c.frames/30<40,'both_arms_home':all(max(abs(np.asarray(last[-1]['joints'][side])-c.home[side]))<.05 for side in c.robots),'both_grippers_open':all(min(last[-1]['fingers'][side])>.03 for side in c.robots)}
 for n in ['charger','socket']:
  states=[row['states'][n] for row in last];checks[n+'_stable']=stability(states)['passed']
 return {'policy_version':POLICY_VERSION,'stability_diagnostics':{n:stability([row['states'][n] for row in last]) for n in ['charger','socket']},'passed':all(checks.values()),'checks':checks,'last_insertion':metrics[-1],'socket_pair':c.pair}
