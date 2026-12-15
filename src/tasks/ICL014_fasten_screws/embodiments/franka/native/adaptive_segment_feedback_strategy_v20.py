"""Trial: phase-adaptive measured contact feedback, retained entry recovery, physical hex resets."""
from pathlib import Path
import math,numpy as np
from scipy.spatial.transform import Rotation
import hotload
seating=hotload.load('measured_seating_base_v20',Path(__file__).resolve().parent/'deeper_seating_adaptive_hex_strategy_v18.py')
adaptive=seating.adaptive
helix=adaptive.helix

def _finished(metric):return metric['depth_m']>=.0083 and metric['xy_m']<.003 and metric['axis_deg']<15

def _forward_limit_degrees(metric,achieved_stroke):
 remaining=max(0.,180.-float(np.degrees(achieved_stroke)))
 engaged=metric['depth_m']>=.0045 and metric['xy_m']<.001 and metric['axis_deg']<5
 return min(remaining,180. if engaged else 30.),bool(engaged)


def _retained_entry(c,i,side):
 nut='nut'+str(i);bolt='bolt'+str(i)
 for attempt in range(3):
  metric=c.metric(i)
  if metric['depth_m']>=.0025 and metric['xy_m']<.003 and metric['axis_deg']<15:return
  if metric['axis_deg']>20 or metric['xy_m']>.008:raise RuntimeError('Thread contact lost outside retained-entry recovery region '+nut)
  hp,hr=c.hand(side);position,_=c.pose(nut);bp,_=c.pose(bolt);entry=getattr(c,'entry_depth_override_m',{}).get(i,.0035);goal=np.r_[bp[:2],c.box(bolt)[1][2]-c.bounds[nut][0][2]-entry];delta=goal-position;delta*=min(1.,.004/max(float(np.linalg.norm(delta)),1e-12))
  c.local(side,hp+delta,hr,f'{nut}_retained_entry_recover',duration=.16);c.tick(f'{nut}_retained_entry_settle',3)
  c.report.setdefault('retained_entry_feedback',[]).append({'nut':nut,'attempt':attempt,'before':metric,'after':c.metric(i),'physical_robot_actuation_only':True});c.save()
 metric=c.metric(i)
 if metric['depth_m']<.0025 or metric['xy_m']>=.003 or metric['axis_deg']>=15:raise RuntimeError('Thread contact lost: retained entry could not be restored before opening '+nut)

def _segment_finish(c,i,tool):
 nut='nut'+str(i);bolt='bolt'+str(i);side='left' if c.pose(bolt)[0][0]<0 else 'right'
 c.joint_velocity_limits=np.array([2.1,2.1,2.1,2.1,2.5,2.5,2.5]);c.grips[side]=0.;c.tick(f'{nut}_tighten_grasp',6)
 for stroke in range(18):
  metric=c.metric(i)
  if _finished(metric):break
  if metric['xy_m']>.008 or metric['axis_deg']>20:raise RuntimeError('Thread contact lost outside segmented feedback region '+nut)
  achieved_stroke=0.
  for segment in range(6):
   if achieved_stroke>=np.radians(180)-1e-9:break
   metric=c.metric(i)
   if _finished(metric):break
   if metric['xy_m']>.008 or metric['axis_deg']>20:raise RuntimeError('Thread contact lost outside segmented feedback region '+nut)
   hp,hr=c.hand(side);position,nr=c.pose(nut);bp,_=c.pose(bolt);relative=hr.T@(position-hp);centre=position.copy();delta=bp[:2]-position[:2];cap=.00075 if metric['depth_m']>=.0025 else .002;delta*=min(1.,cap/max(float(np.linalg.norm(delta)),1e-12));centre[:2]+=delta
   seed=np.asarray(c.rm.get_joint(c.robots[side])[0]);paths=[];achieved=0.;limited=False;phase_before=float(c._helix_state['angle'])
   maximum_degrees,engaged=_forward_limit_degrees(metric,achieved_stroke)
   c.report.setdefault('forward_segment_mode_decisions',[]).append({'nut':nut,'stroke':stroke,'segment':segment,'frame':c.frames,'engaged_for_continuous_rotation':engaged,'maximum_requested_degrees':maximum_degrees,'before_depth_m':metric['depth_m'],'before_xy_m':metric['xy_m'],'before_axis_deg':metric['axis_deg']})
   for angle in np.radians(np.arange(5,maximum_degrees+1e-8,5)):
    rotation=Rotation.from_rotvec([0,0,-angle]).as_matrix()@hr;goal_nut=helix.helix_goal(c._helix_state,centre,angle)
    try:path,seed=c.contact_plan(side,seed,goal_nut-rotation@relative,rotation)
    except RuntimeError as exc:
     if (c.RUNTIME/'POISONED').exists() or 'CUDA error' in str(exc) or 'CUDA Error' in str(exc):raise
     c.report.setdefault('rotation_preflight_limits',[]).append({'nut':nut,'stroke':stroke,'segment':segment,'rejected_degrees':float(np.degrees(angle)),'reason':str(exc)});limited=True;break
    paths.extend(path['position']);achieved=float(angle)
   if achieved<np.radians(5)-1e-9:break
   c.report.setdefault('integrated_helix_targets',[]).append({'nut':nut,'stroke':stroke,'segment':segment,'measured_turns_before':phase_before/(2*np.pi),'verified_degrees':float(np.degrees(achieved)),'commanded_nut_z_m':float(helix.helix_goal(c._helix_state,centre,achieved)[2]),'axis_correction_xy_m':delta.tolist()})
   c.run_path(side,{'status':'Success','position':paths},f'{nut}_tighten_{stroke}_segment_{segment}',duration=max(.10,achieved/3.),settle=False);c.tick(f'{nut}_segment_contact_feedback',2)
   now=c.metric(i);achieved_stroke+=achieved;c.report.setdefault('tightening_metrics',[]).append(dict(stroke=stroke,segment=segment,**now));c.save()
   if limited:break
  c.report.setdefault('planned_strokes',[]).append({'nut':nut,'stroke':stroke,'degrees':float(np.degrees(achieved_stroke)),'phase_dependent_feedback':True});c.save()
  metric=c.metric(i)
  if _finished(metric):break
  _retained_entry(c,i,side)
  adaptive._hex_face_reset(c,i,side,stroke)
 c.grips[side]=.04;c.tick(f'{nut}_release',12);hp,hr=c.hand(side);c.move(side,hp+[0,0,.06],hr,f'{nut}_retreat',tcp=False);hotload.load('routing',c.TASK/'code/routing.py').home(c,side,f'{nut}_home')
 final=c.metric(i);c.report.setdefault('released_pairs',[]).append(final);c.save()
 if final['xy_m']>=.003 or final['axis_deg']>=15 or final['depth_m']<.008:raise RuntimeError('Released pair failed source physical contract '+nut+': '+str(final))

def run(c,start_index=0):
 original=adaptive._hex_face_finish;adaptive._hex_face_finish=_segment_finish
 c.report['segment_contact_feedback_policy']={'version':20,'source_reference':'measured_integrated_helix_v1,30-degree source segments','maximum_unloaded_segment_degrees':30,'maximum_stable_engaged_segment_degrees':180,'continuous_mode_depth_min_m':.0045,'continuous_mode_xy_max_m':.001,'continuous_mode_axis_max_deg':5,'feedback_wait_frames_per_segment':2,'axis_correction_step_cap_seated_m':.00075,'axis_correction_step_cap_unloaded_m':.002,'retain_grasp_until_load_bearing_entry_m':.0025,'intermediate_recovery_region_xy_m':.008,'final_depth_min_m':.008,'final_xy_max_m':.003,'final_axis_max_deg':15,'whole_episode_frame_cap':2400,'object_pose_writes':False}
 try:return seating.run(c,start_index=start_index)
 finally:adaptive._hex_face_finish=original
