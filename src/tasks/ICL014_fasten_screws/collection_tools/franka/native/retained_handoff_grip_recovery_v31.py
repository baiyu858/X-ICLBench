"""hard074: retain source handoff with firmer donor grip and slower transfer."""
import numpy as np
import hashlib
from pathlib import Path
import hotload
from scipy.spatial.transform import Rotation

def finish_pair(c,i,tool):
 nut='nut'+str(i);bolt='bolt'+str(i);side='left' if c.pose(bolt)[0][0]<0 else 'right'
 c.joint_velocity_limits=np.array([2.1,2.1,2.1,2.1,2.5,2.5,2.5])
 if c.metric(i)['depth_m']<.00925:c.grips[side]=0.;c.tick(f'{nut}_tighten_grasp',6)
 # Retain the entry grasp. Wrist range is prepared before pickup.
 # Native threaded mesh contact needs real rotation, even though the recorded
 # source success contract does not mandate a minimum turn count.
 for stroke in range(9):
  metric=c.metric(i)
  if metric['xy_m']>.004 or metric['axis_deg']>15:raise RuntimeError('Thread contact lost alignment before rotation '+nut)
  if metric['depth_m']>=.00925 and metric['xy_m']<.003 and metric['axis_deg']<15:break
  hp,hr=c.hand(side);np_,nr=c.pose(nut);rel=hr.T@(np_-hp);start=np_.copy();base=hr.copy();yaw_sign=-1.
  seed=np.asarray(c.rm.get_joint(c.robots[side])[0]);paths=[];planner=c.rm.planner[c.robots[side].robot_name]
  stroke_angle=min(np.radians(180),max(np.radians(15),(.0095-metric['depth_m'])/.003*2*np.pi))
  achieved_angle=0.
  for angle in np.linspace(stroke_angle/max(1,int(np.ceil(stroke_angle/np.radians(5)))),stroke_angle,max(1,int(np.ceil(stroke_angle/np.radians(5))))):
   rotation=Rotation.from_rotvec([0,0,yaw_sign*angle]).as_matrix()@base;descent=min(.003*angle/(2*np.pi),max(0,.0095-metric['depth_m']));goal_nut=start-[0,0,descent]
   try:path,q=c.contact_plan(side,seed,goal_nut-rotation@rel,rotation)
   except RuntimeError as exc:
    c.report.setdefault('rotation_preflight_limits',[]).append({'nut':nut,'stroke':stroke,'rejected_degrees':float(np.degrees(angle)),'reason':str(exc)});break
   paths.extend(path['position']);seed=q;achieved_angle=angle
  if achieved_angle<np.radians(30):raise RuntimeError('Insufficient verified rotation range '+nut)
  c.report.setdefault('planned_strokes',[]).append({'nut':nut,'stroke':stroke,'degrees':float(np.degrees(achieved_angle))});c.save()
  c.run_path(side,{'status':'Success','position':paths},f'{nut}_tighten_{stroke}',duration=max(.3,achieved_angle/3.0))
  c.tick(f'{nut}_thread_settle',6);now=c.metric(i);c.report.setdefault('tightening_metrics',[]).append(dict(stroke=stroke,**now));c.save()
  if now['xy_m']>.004 or now['axis_deg']>15:raise RuntimeError('Thread contact lost alignment '+nut)
  if now['depth_m']>=.00925 and now['xy_m']<.003 and now['axis_deg']<15:break
  c.grips[side]=.035;c.tick(f'{nut}_ratchet_open',6)
  c.run_path(side,{'status':'Success','position':paths[::-1]},f'{nut}_ratchet_reset',duration=max(.3,achieved_angle/3.0))
  hp,hr=c.hand(side);np_,nr=c.pose(nut);c.local(side,hp+(np_-start),hr,f'{nut}_ratchet_recenter',duration=.12);c.tick(f'{nut}_ratchet_recenter_settle',6);c.grips[side]=0.;c.tick(f'{nut}_ratchet_regrasp',8)
 c.grips[side]=.04;c.tick(f'{nut}_release',12);hp,hr=c.hand(side);c.move(side,hp+[0,0,.06],hr,f'{nut}_retreat',tcp=False);planner=c.rm.planner[c.robots[side].robot_name];hotload.load('routing',c.TASK/'code/routing.py').home(c,side,f'{nut}_home')
 final=c.metric(i);c.report.setdefault('released_pairs',[]).append(final);c.save()
 if final['xy_m']>=.003 or final['axis_deg']>=15 or final['depth_m']<.008:raise RuntimeError('Released pair failed source physical contract '+nut+': '+str(final))


# Targeted source-route recovery. This helper commands robot joints/grippers only.
_HANDOFF_LAYOUT_SHA=None
_RECOVERY_LAYOUTS={'b0678526f301224b751b07b3d554d3e8429e6f2f63f2ea4479187ac8ef12c771': {'source_delivery': 'clean/episode074', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000532/result.json', 'source_result_sha256': '7470ea6afb4da9d601aa8dd9d338a0558b18df927cd132be3a00f8908309d599', 'handoffs': {'0': {'object': 'nut0', 'donor_arm': 1, 'receiver_arm': 0, 'target_position_m': [0.0, -0.34, 0.7736418843269348], 'measured_position_m': [0.00024518428836017847, -0.3402230441570282, 0.7736419439315796], 'placement_error_xy_m': 0.0003314574350396983}}, 'reason': "Planning failed nut0_approach: {'result_is_none': True}", 'maximum_causal_attempts': 1, 'qualified': False}}

def source_handoff(c,i):
 if str(i) not in _RECOVERY_LAYOUTS[c.report.get('source_layout_sha256')]['handoffs']:return
 assert c.report.get('source_layout_sha256')==_HANDOFF_LAYOUT_SHA,'Source handoff trial is scoped to the preserved layout'
 nut='nut'+str(i);position,rotation=c.pose(nut);bolt_position,_=c.pose('bolt'+str(i));donor='left' if position[0]<0 else 'right';receiver='left' if bolt_position[0]<0 else 'right'
 assert donor!=receiver,'Expected opposite-side source pickup and placement arms'
 tool=Rotation.from_rotvec([0,0,np.radians(-60)]).as_matrix()@np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
 request=_RECOVERY_LAYOUTS[c.report['source_layout_sha256']]['handoffs'][str(i)];assert donor==('left' if request['donor_arm']==0 else 'right') and receiver==('left' if request['receiver_arm']==0 else 'right');park=np.array(request['target_position_m']);start_frame=c.frames
 c.report.setdefault('source_handoffs',[]).append({'nut':nut,'donor':donor,'receiver':receiver,'source_position_m':position.tolist(),'target_position_m':park.tolist(),'source_route':_RECOVERY_LAYOUTS[c.report['source_layout_sha256']]['source_result'],'start_frame':start_frame,'accepted':False});entry=c.report['source_handoffs'][-1];c.save()
 c.grips[donor]=.04;c.move(donor,position+[0,0,.09],tool,f'{nut}_handoff_donor_approach')
 goal=position+[0,0,.002]-tool@np.array([0,0,c.r['tcp_offset_m']]);c.line_hand(donor,goal,tool,f'{nut}_handoff_descend')
 c.grips[donor]=.010;c.tick(f'{nut}_handoff_grasp',18)
 before=c.pose(nut)[0];hp,hr=c.hand(donor);c.line_hand(donor,hp+[0,0,.08],tool,f'{nut}_handoff_lift');lifted=c.pose(nut)[0]
 if lifted[2]-before[2]<.045:raise RuntimeError('Physical grasp did not lift source handoff '+nut)
 hp,hr=c.hand(donor);measured,_=c.pose(nut);relative=hr.T@(measured-hp)
 prior_limits=c.joint_velocity_limits.copy();c.joint_velocity_limits=np.minimum(prior_limits,1.2)
 c.report.setdefault('donor_grip_recovery_v31',[]).append({'nut':nut,'donor_gripper_target_m':.010,'donor_transfer_joint_velocity_rad_s':1.2,'reason':'Prior live capture slipped during physical donor transfer','source_layout_unchanged':True});c.save()
 try:c.move(donor,park+[0,0,.08]-tool@relative,tool,f'{nut}_handoff_transfer',tcp=False)
 finally:c.joint_velocity_limits=prior_limits
 c.tick(f'{nut}_handoff_transfer_settle',12)
 hp,hr=c.hand(donor);measured,_=c.pose(nut);new_relative=hr.T@(measured-hp)
 if np.linalg.norm(new_relative-relative)>.012:raise RuntimeError('Nut slipped before source handoff placement '+nut)
 c.line_hand(donor,park+[0,0,.002]-tool@new_relative,tool,f'{nut}_handoff_place',speed=.07)
 c.grips[donor]=.04;c.tick(f'{nut}_handoff_release',18)
 hp,hr=c.hand(donor);c.line_hand(donor,hp+[0,0,.08],hr,f'{nut}_handoff_retreat')
 hotload.load('routing',c.TASK/'code/routing.py').home(c,donor,f'{nut}_handoff_donor_home')
 c.tick(f'{nut}_handoff_stable',12);measured,rotation=c.pose(nut);xy=float(np.linalg.norm(measured[:2]-park[:2]));z=float(abs(measured[2]-park[2]));axis=float(np.degrees(np.arccos(np.clip(rotation[2,2],-1,1))))
 entry.update(measured_position_m=measured.tolist(),placement_error_xy_m=xy,placement_error_z_m=z,axis_deg=axis,end_frame=c.frames);c.save()
 if xy>.015 or z>.005:raise RuntimeError('Nut slipped outside source handoff parking region '+nut)
 if axis>15:raise RuntimeError('Nut tilted during source handoff placement '+nut)
 entry['accepted']=True;c.save()

def _run_source_route(c,start_index=0):
 c.tick('initial_source_state' if start_index==0 else 'diagnostic_resume',6)
 for i in range(start_index,3):
  c.record_motion_history=True;c.motion_history={s:[np.asarray(c.rm.get_joint(c.robots[s])[0]).copy()] for s in c.robots}
  c.joint_velocity_limits=np.full(7,1.8)
  nut='nut'+str(i);bolt='bolt'+str(i);source_handoff(c,i);p,nr=c.pose(nut);bp,br=c.pose(bolt);side='left' if bp[0]<0 else 'right'
  # A fixed top-down hand orientation, and a measured grasp offset throughout.
  tool=Rotation.from_rotvec([0,0,np.radians(-60)]).as_matrix()@np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
  c.grips[side]=.04;c.move(side,p+[0,0,.09],tool,f'{nut}_approach');hand_goal=p+[0,0,.002]-tool@np.array([0,0,c.r['tcp_offset_m']]);c.line_hand(side,hand_goal,tool,f'{nut}_descend')
  c.grips[side]=.016;c.tick(f'{nut}_grasp',18)
  before=c.pose(nut)[0];hp,hr=c.hand(side);c.line_hand(side,hp+[0,0,.08],tool,f'{nut}_lift');lifted=c.pose(nut)[0]
  if lifted[2]-before[2]<.045:raise RuntimeError('Physical grasp did not lift '+nut)
  hp,hr=c.hand(side);np_,nr=c.pose(nut);rel=hr.T@(np_-hp);bolt_top=c.box(bolt)[1][2];nut_low_local=c.bounds[nut][0][2];entry_root_z=bolt_top-nut_low_local-.0035
  c.report.setdefault('grasp_offsets',[]).append({'nut':nut,'hand_relative_nut':rel.tolist(),'phase':'after_lift'});c.save()
  above=np.array([bp[0],bp[1],entry_root_z+.025]);c.move(side,above-tool@rel,tool,f'{nut}_transfer',tcp=False)
  # Settle and centre the carried nut before any bolt contact. Correct in air,
  # where lateral corrections cannot push against a thread rim.
  c.tick(f'{nut}_air_settle',18)
  for air_correction in range(3):
   hp,hr=c.hand(side);np_,nr=c.pose(nut);delta=above-np_
   if np.linalg.norm(delta)<.0005:break
   delta*=min(1.,.006/max(np.linalg.norm(delta),1e-12))
   c.local(side,hp+delta,tool,f'{nut}_air_center',duration=.25);c.tick(f'{nut}_air_center_settle',12)
  c.report.setdefault('air_entry_metrics',[]).append(c.metric(i));c.save()
  # Re-read the contact grasp offset after acceleration; do not teleport the nut.
  hp,hr=c.hand(side);np_,nr=c.pose(nut);newrel=hr.T@(np_-hp)
  if np.linalg.norm(newrel-rel)>.012:raise RuntimeError('Nut slipped before insertion '+nut)
  rel=newrel;entry=np.array([bp[0],bp[1],entry_root_z]);c.line_hand(side,entry-tool@rel,tool,f'{nut}_thread_entry',speed=.07)
  # Wait for the final local stroke, then correct using measured nut pose.
  c.tick(f'{nut}_entry_converge',18)
  for correction in range(4):
   if c.metric(i)['axis_deg']>15:raise RuntimeError('Nut tilted beyond entry safety bound '+nut)
   measured=c.pose(nut)[0];delta=entry-measured
   if np.linalg.norm(delta[:2])<.001 and abs(delta[2])<.001:break
   if np.linalg.norm(delta)>.012:delta*=.012/np.linalg.norm(delta)
   hp,hr=c.hand(side);c.local(side,hp+delta,hr,f'{nut}_entry_correction',duration=.25);c.tick(f'{nut}_entry_correction_settle',12)
  entry_metric=c.metric(i);c.report.setdefault('entry_metrics',[]).append(entry_metric);c.save()
  if entry_metric['xy_m']>.003:raise RuntimeError('Nut/bolt thread-entry alignment exceeded 3 mm '+nut)
  if entry_metric['depth_m']<.0025:raise RuntimeError('Thread contact lost: insufficient load-bearing entry before reorientation '+nut)
  finish_pair(c,i,tool)
 for s in c.robots:
  c.grips[s]=.04;hotload.load('routing',c.TASK/'code/routing.py').home(c,s,'both_arms_home_'+s)
 c.tick('final_stable',60)

def _run_bounded_source_route(c,start_index=0):
 import types
 sentinel=object();prior=c.__dict__.get('tick',sentinel);original_tick=c.tick
 def bounded_tick(self,phase,n=1):
  for _ in range(n):
   if not self.capture and self.frames>=2400:raise RuntimeError('Complete-episode physical clock limit reached in source handoff qualification')
   original_tick(phase,1)
 c.tick=types.MethodType(bounded_tick,c)
 try:return _run_source_route(c,start_index=start_index)
 finally:
  if prior is sentinel:c.__dict__.pop('tick',None)
  else:c.tick=prior


def assess_open_pregrasp(seed,goal,points,positions,origin,endpoint_rotation_error,max_rotation_error):
 seed=np.asarray(seed);goal=np.asarray(goal);points=np.asarray(points);positions=np.asarray(positions);origin=np.asarray(origin);axis=goal-origin
 fraction=np.clip(((positions-origin)@axis)/max(float(np.dot(axis,axis)),1e-12),0,1)
 stats={'joint_excursion_rad':float(np.max(np.abs(points-seed))),'endpoint_error_m':float(np.linalg.norm(positions[-1]-goal)),'max_hand_line_deviation_m':float(np.max(np.linalg.norm(positions-(origin+fraction[:,None]*axis),axis=1))),'min_hand_z_m':float(positions[:,2].min()),'max_hand_z_m':float(positions[:,2].max()),'endpoint_rotation_error_rad':float(endpoint_rotation_error),'max_rotation_error_rad':float(max_rotation_error)}
 passed=stats['joint_excursion_rad']<=1.2 and stats['endpoint_error_m']<=.001 and stats['max_hand_line_deviation_m']<=.025 and stats['min_hand_z_m']>=min(origin[2],goal[2])-.0005 and stats['max_hand_z_m']<=max(origin[2],goal[2])+.03 and stats['endpoint_rotation_error_rad']<=.025 and stats['max_rotation_error_rad']<=.06
 return bool(passed),stats

def run(c,start_index=0):
 global _HANDOFF_LAYOUT_SHA
 _HANDOFF_LAYOUT_SHA=c.report.get('source_layout_sha256');assert _HANDOFF_LAYOUT_SHA in _RECOVERY_LAYOUTS
 record=_RECOVERY_LAYOUTS[_HANDOFF_LAYOUT_SHA];source=Path(record['source_result']);assert hashlib.sha256(source.read_bytes()).hexdigest()==record['source_result_sha256']
 c.report['source_route_recovery_v27']={'source_result_sha256':record['source_result_sha256'],'targeted_handoff_nuts':list(record['handoffs']),'source_layout_and_final_contract_unchanged':True,'maximum_causal_attempts':1}
 import types
 sentinel=object();previous=c.__dict__.get('contact_plan',sentinel);original=c.contact_plan
 def scoped_contact(self,side,seed,goal,rotation):
  try:return original(side,seed,goal,rotation)
  except RuntimeError:
   phase=getattr(self,'_local_phase_context','')
   if phase not in {f'nut{j}_handoff_descend' for j in range(3)} or self.grips[side]<.035 or self.report.get('source_layout_sha256')!=_HANDOFF_LAYOUT_SHA:raise
   planner=self.rm.planner[self.robots[side].robot_name];quat=Rotation.from_matrix(rotation).as_quat();path=planner.plan_path(seed,np.r_[goal,quat[3],quat[:3]].tolist(),self.robots[side].entity_origin_pose)
   if path['status']!='Success':raise
   points=np.asarray(path['position']);base=np.asarray(self.robots[side].entity_origin_pose);poses=[self.fk.fk(q,base) for q in points];positions=np.asarray([p for p,r in poses]);origin=self.fk.fk(seed,base)[0];rotation_errors=[float(Rotation.from_matrix(r@rotation.T).magnitude()) for p,r in poses]
   passed,stats=assess_open_pregrasp(seed,goal,points,positions,origin,rotation_errors[-1],max(rotation_errors));self.report.setdefault('source_handoff_pregrasp_envelope_checks',[]).append(dict(frame=self.frames,phase=phase,side=side,passed=passed,**stats));self.save()
   if not passed:raise
   self.report.setdefault('source_handoff_pregrasp_branch_recovery',[]).append({'frame':self.frames,'phase':phase,'position':points.tolist(),'hand_positions_m':positions.tolist(),'collision_checked':True,'gripper_open':True,'envelope':stats});self.save()
   return path,points[-1]
 c.contact_plan=types.MethodType(scoped_contact,c)
 try:return _run_bounded_source_route(c,start_index=start_index)
 finally:
  if previous is sentinel:c.__dict__.pop('contact_plan',None)
  else:c.contact_plan=previous
