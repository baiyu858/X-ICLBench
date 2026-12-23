"""Trial: measured helix with adaptive physical in-place hex-face ratchet reset."""
from pathlib import Path
import math,numpy as np
from scipy.spatial.transform import Rotation
import hotload
base=hotload.load('pregrasp_helix_base_v17',Path(__file__).resolve().parent/'integrated_helix_pregrasp_IK_strategy_v15.py')
helix=base.base
helix_goal=helix.helix_goal

def _hex_face_reset(c,i,side,stroke):
 nut='nut'+str(i);before=c.metric(i);start_frame=c.frames
 c.grips[side]=.035;c.tick(f'{nut}_ratchet_open',6)
 hp,hr=c.hand(side);position,rotation=c.pose(nut);relative=hr.T@(position-hp);seed=np.asarray(c.rm.get_joint(c.robots[side])[0]);paths=[]
 # A hex nut admits60-degree equivalent grasp faces. Reset toward wrist
 # headroom around the measured nut centre at its current height.
 selected=None;trials=[];measured_seed=seed.copy()
 for reset_degrees in (180,120,60):
  trial_seed=measured_seed.copy();trial_paths=[]
  try:
   for angle in np.radians(np.arange(5,reset_degrees+1,5)):
    target_rotation=Rotation.from_rotvec([0,0,angle]).as_matrix()@hr
    path,trial_seed=c.contact_plan(side,trial_seed,position-target_rotation@relative,target_rotation);trial_paths.extend(path['position'])
  except RuntimeError as exc:
   trials.append({'reset_degrees':reset_degrees,'passed':False,'reason':str(exc)});continue
  selected=(reset_degrees,trial_paths);trials.append({'reset_degrees':reset_degrees,'passed':True});break
 c.report.setdefault('hex_face_reset_preflight',[]).append({'nut':nut,'stroke':stroke,'frame':c.frames,'physical_steps_during_preflight':0,'trials':trials});c.save()
 if selected is None:raise RuntimeError('No collision-checked physical hex-face reset continuation '+nut)
 reset_degrees,paths=selected
 c.run_path(side,{'status':'Success','position':paths},f'{nut}_ratchet_reset_hex'+str(reset_degrees),duration=max(.3,np.radians(reset_degrees)/3.))
 hp,hr=c.hand(side);position,_=c.pose(nut);delta=position-(hp+hr@relative);correction=float(np.linalg.norm(delta))
 if correction>.001:
  c.local(side,hp+delta,hr,f'{nut}_ratchet_recenter_measured',duration=.12);c.tick(f'{nut}_ratchet_recenter_settle',3)
 after=c.metric(i);c.report.setdefault('source_hex_face_ratchets',[]).append({'nut':nut,'stroke':stroke,'start_frame':start_frame,'end_frame':c.frames,'reset_degrees':reset_degrees,'nut_centre_fixed_in_planning_only':True,'before_depth_m':before['depth_m'],'after_depth_m':after['depth_m'],'after_xy_m':after['xy_m'],'after_axis_deg':after['axis_deg'],'measured_recenter_error_m':correction});c.save()
 if after['xy_m']>.004 or after['axis_deg']>15:raise RuntimeError('Thread contact lost alignment during physical hex-face reset '+nut)
 c.grips[side]=0.;c.tick(f'{nut}_ratchet_regrasp',8)

def _hex_face_finish(c,i,tool):
 nut='nut'+str(i);bolt='bolt'+str(i);side='left' if c.pose(bolt)[0][0]<0 else 'right'
 c.joint_velocity_limits=np.array([2.1,2.1,2.1,2.1,2.5,2.5,2.5])
 if c.metric(i)['depth_m']<.0083:c.grips[side]=0.;c.tick(f'{nut}_tighten_grasp',6)
 # Retain the entry grasp. Wrist range is prepared before pickup.
 # Native threaded mesh contact needs real rotation, even though the recorded
 # source success contract does not mandate a minimum turn count.
 for stroke in range(18):
  metric=c.metric(i)
  if metric['xy_m']>.004 or metric['axis_deg']>15:raise RuntimeError('Thread contact lost alignment before rotation '+nut)
  if metric['depth_m']>=.0083 and metric['xy_m']<.003 and metric['axis_deg']<15:break
  hp,hr=c.hand(side);np_,nr=c.pose(nut);rel=hr.T@(np_-hp);start=np_.copy();base=hr.copy();yaw_sign=-1.
  seed=np.asarray(c.rm.get_joint(c.robots[side])[0]);paths=[];planner=c.rm.planner[c.robots[side].robot_name]
  stroke_angle=min(np.radians(180),max(np.radians(30),(.0085-metric['depth_m'])/.003*2*np.pi))
  achieved_angle=0.
  for angle in np.linspace(stroke_angle/max(1,int(np.ceil(stroke_angle/np.radians(5)))),stroke_angle,max(1,int(np.ceil(stroke_angle/np.radians(5))))):
   rotation=Rotation.from_rotvec([0,0,yaw_sign*angle]).as_matrix()@base;descent=min(.003*angle/(2*np.pi),max(0,.0085-metric['depth_m']));goal_nut=helix_goal(c._helix_state,start,angle)
   try:path,q=c.contact_plan(side,seed,goal_nut-rotation@rel,rotation)
   except RuntimeError as exc:
    c.report.setdefault('rotation_preflight_limits',[]).append({'nut':nut,'stroke':stroke,'rejected_degrees':float(np.degrees(angle)),'reason':str(exc)});break
   paths.extend(path['position']);seed=q;achieved_angle=angle
  if achieved_angle<np.radians(30):raise RuntimeError('Insufficient verified rotation range '+nut)
  c.report.setdefault('integrated_helix_targets',[]).append({'nut':nut,'stroke':stroke,'measured_turns_before':c._helix_state['angle']/(2*np.pi),'commanded_nut_z_m':float(helix_goal(c._helix_state,start,achieved_angle)[2]),'measured_nut_z_m':float(start[2]),'verified_degrees':float(np.degrees(achieved_angle))})
  c.report.setdefault('planned_strokes',[]).append({'nut':nut,'stroke':stroke,'degrees':float(np.degrees(achieved_angle))});c.save()
  c.run_path(side,{'status':'Success','position':paths},f'{nut}_tighten_{stroke}',duration=max(.3,achieved_angle/3.0))
  c.tick(f'{nut}_thread_settle',6);now=c.metric(i);c.report.setdefault('tightening_metrics',[]).append(dict(stroke=stroke,**now));c.save()
  if now['xy_m']>.004 or now['axis_deg']>15:raise RuntimeError('Thread contact lost alignment '+nut)
  if now['depth_m']>=.0083 and now['xy_m']<.003 and now['axis_deg']<15:break
  _hex_face_reset(c,i,side,stroke)
 c.grips[side]=.04;c.tick(f'{nut}_release',12);hp,hr=c.hand(side);c.move(side,hp+[0,0,.06],hr,f'{nut}_retreat',tcp=False);planner=c.rm.planner[c.robots[side].robot_name];hotload.load('routing',c.TASK/'code/routing.py').home(c,side,f'{nut}_home')
 final=c.metric(i);c.report.setdefault('released_pairs',[]).append(final);c.save()
 if final['xy_m']>=.003 or final['axis_deg']>=15 or final['depth_m']<.008:raise RuntimeError('Released pair failed source physical contract '+nut+': '+str(final))

def run(c,start_index=0):
 original=helix._integrated_finish;helix._integrated_finish=_hex_face_finish
 c.report['in_place_hex_face_policy']={'version':17,'source_reference':'in_place_open_hex_face_v1 / measured_hex_face_v1 in original result.json','physical_reset_candidates_degrees':[180,120,60],'finish_depth_before_release_m':.0083,'final_source_depth_min_m':.008,'maximum_strokes':18,'whole_episode_frame_cap':2400,'object_pose_writes':False,'mesh_friction_drives_unchanged':True}
 try:return base.run(c,start_index=start_index)
 finally:helix._integrated_finish=original
