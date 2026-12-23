"""Measured grasp, physical reorientation, two-blade insertion, release and home."""
import json,numpy as np
from scipy.spatial.transform import Rotation
from acceptance_policy import stability,POLICY_VERSION
from grasp_route import choose as choose_grasp_route
from task_packages.T11_plug_in_charger.tools.expert.success import insertion_metrics

def configure(c):
 c.geometry=json.loads((c.TASK/'configs/charger_socket_geometry.json').read_text());c.native_boxes={}
 for n in ['charger','socket']:
  p=c.TASK/f'assets/shared/Assets/Object/RoboDojo/Rigid/{n}/00000/metadata.json';c.native_boxes[n]=json.loads(p.read_text())['geometry']['aligned_bbox']['vertices']
 c.pair=c.geometry['socket_pairs'][1]
def object_goal(c,s,p,rot,phase,linear=False):
 if linear and phase in ('align_above_holes','approach_holes','insert_blades','fine_insert_feedback'):
  hp,hr=c.hand(s);op,orr=c.pose('charger');new_translation=hr.T@(op-hp)
  drift=float(np.linalg.norm(new_translation-c.grasp_translation))
  c.report.setdefault('contact_grasp_feedback',[]).append({'phase':phase,'relative_translation_change_m':drift})
  if drift>.03:raise RuntimeError('Charger slipped beyond bounded contact feedback range')
  c.grasp_translation=new_translation;c.grasp_rotation=hr.T@orr
 handrot=rot@c.grasp_rotation.T;handpos=np.asarray(p)-handrot@c.grasp_translation
 if linear:c.line_hand(s,handpos,handrot,phase,spacing=.004,speed=.65)
 else:c.move(s,handpos,handrot,phase)

def run_task(c):
 configure(c);s='left' if c.pose('charger')[0][0]<0 else 'right';p0,r0=c.pose('charger');initial=p0.copy();sp,sr=c.pose('socket');socket_initial=sp.copy()
 # Panda's jaw Y closes across the body's local X; TCP Z points downward.
 local_tool=np.column_stack([[0,1,0],[1,0,0],[0,0,-1]])
 s,tool,rotation_center,selected_seated_rotation=choose_grasp_route(c,p0,r0,sp,sr);grasp=p0+r0@np.asarray(c.geometry['grasp_local_m'])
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
 if np.linalg.norm(rotation_center[:2]-raised[:2])>.05:
  object_goal(c,s,rotation_center,r0,'move_to_clear_rotation_workspace')
  raised=rotation_center
 try:object_goal(c,s,raised,desired_rot,'orient_blades_down')
 except RuntimeError as exc:
  if not str(exc).startswith('Planning failed'):raise
  c.report['orientation_recovery']='collision-checked central-airspace orientation after direct planning rejection';c.save()
  object_goal(c,s,np.array([-.1 if s=='left' else .1,.05,high]),desired_rot,'orient_blades_down_in_clear_workspace')
 hp,hr=c.hand(s);op,orr=c.pose('charger');c.grasp_translation=hr.T@(op-hp);c.grasp_rotation=hr.T@orr
 object_goal(c,s,seated+[0,0,.14],desired_rot,'transfer_above_socket')
 hp,hr=c.hand(s);op,orr=c.pose('charger')
 if op[2]-initial[2]<.04:raise RuntimeError('Charger lost during transfer')
 c.grasp_translation=hr.T@(op-hp);c.grasp_rotation=hr.T@orr
 object_goal(c,s,seated+[0,0,.026],desired_rot,'align_above_holes',linear=True)
 object_goal(c,s,seated+[0,0,.0155],desired_rot,'approach_holes',linear=True)
 for above in np.linspace(.015,0,21):
  state=c.states();sp_now=np.asarray(state['socket']['position_m'])
  if np.linalg.norm(sp_now-socket_initial)>.03:raise RuntimeError('Socket moved beyond bounded insertion feedback range')
  sp_now,sr_now=c.pose('socket');seated=sp_now+sr_now@local;desired_rot=sr_now@relative_seated_rot
  target=seated+[0,0,float(above)];object_goal(c,s,target,desired_rot,'insert_blades',linear=True)
  if above<.004:
   metric=insertion_metrics(c.states(),c.geometry,c.pair,c.native_boxes)
   if metric['passed']:break
 for feedback_tick in range(8):
  if insertion_metrics(c.states(),c.geometry,c.pair,c.native_boxes)['passed']:break
  sp_now,sr_now=c.pose('socket');seated=sp_now+sr_now@local;desired_rot=sr_now@relative_seated_rot
  object_goal(c,s,seated,desired_rot,'fine_insert_feedback',linear=True);c.tick('fine_insert_settle',3)
 for refinement in range(8):
  if insertion_metrics(c.states(),c.geometry,c.pair,c.native_boxes)['passed']:break
  sp_now,sr_now=c.pose('socket');object_goal(c,s,sp_now+sr_now@local,sr_now@socket_relative_rotation,'fine_insert_feedback',linear=True);c.tick('fine_insert_settle',3)
 c.tick('insertion_settle',12)
 metric=insertion_metrics(c.states(),c.geometry,c.pair,c.native_boxes);c.report['before_release_insertion']=metric;c.save()
 if not metric['passed']:raise RuntimeError('Both-blade physical insertion gate failed before release')
 c.grips[s]=.04;c.tick('release_charger',12)
 hp,hr=c.hand(s);c.line_hand(s,hp+[0,0,.08],hr,'withdraw_open_fingers',speed=.8)
 for side in ['left','right']:
  planner=c.rm.planner[c.robots[side].robot_name];path=planner.plan_joint(np.asarray(c.rm.get_joint(c.robots[side])[0]),c.home[side]);c.run_path(side,path,'return_'+side+'_home',speed=1.6);c.grips[side]=.04
 c.tick('final_stable',61)
 last=c.final_window;metrics=[insertion_metrics(row['states'],c.geometry,c.pair,c.native_boxes) for row in last]
 checks={'both_blades_inserted_every_final_sample':all(m['passed'] for m in metrics),'final_stable_window_at_least_2_s':len(last)>=61 and last[-1]['timestamp']-last[0]['timestamp']>=1.99,'source_objects_not_commanded':c.report['object_pose_commands_after_recording_start']==0,'no_attachment_constraints':c.report['grasp_attachment_constraints']==0,'measured_lift':lift>.04,'duration_strictly_under_40_s':c.frames/30<40,'both_arms_home':all(max(abs(np.asarray(last[-1]['joints'][side])-c.home[side]))<.05 for side in c.robots),'both_grippers_open':all(min(last[-1]['fingers'][side])>.03 for side in c.robots)}
 for n in ['charger','socket']:
  states=[row['states'][n] for row in last];checks[n+'_stable']=stability(states)['passed']
 return {'policy_version':POLICY_VERSION,'stability_diagnostics':{n:stability([row['states'][n] for row in last]) for n in ['charger','socket']},'passed':all(checks.values()),'checks':checks,'last_insertion':metrics[-1],'socket_pair':c.pair}
