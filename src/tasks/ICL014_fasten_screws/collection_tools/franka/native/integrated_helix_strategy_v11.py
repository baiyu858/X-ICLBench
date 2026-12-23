"""Trial: measured cumulative helix feed with the verified continuation planner."""
from pathlib import Path
import math,types
import numpy as np
from scipy.spatial.transform import Rotation
import hotload
continuation=hotload.load('integrated_helix_continuation_v11',Path(__file__).resolve().parent/'continuation_transfer_strategy_v7.py')

def update_helix(state,rotation):
 yaw=math.atan2(float(rotation[1,0]),float(rotation[0,0]))
 delta=math.atan2(math.sin(yaw-state['last_yaw']),math.cos(yaw-state['last_yaw']))
 if float(rotation[2,2])>=math.cos(math.radians(15)):state['angle']-=delta
 state['last_yaw']=yaw

def helix_goal(state,start,next_clockwise_angle):
 goal=np.asarray(start,dtype=float).copy()
 phase=max(0.,state['angle']+float(next_clockwise_angle))
 goal[2]=max(state['floor_z'],state['anchor_z']-.003*phase/(2*math.pi))
 return goal

def _integrated_finish(c,i,tool):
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
   rotation=Rotation.from_rotvec([0,0,yaw_sign*angle]).as_matrix()@base;descent=min(.003*angle/(2*np.pi),max(0,.0095-metric['depth_m']));goal_nut=helix_goal(c._helix_state,start,angle)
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
  if now['depth_m']>=.00925 and now['xy_m']<.003 and now['axis_deg']<15:break
  c.grips[side]=.035;c.tick(f'{nut}_ratchet_open',6)
  c.run_path(side,{'status':'Success','position':paths[::-1]},f'{nut}_ratchet_reset',duration=max(.3,achieved_angle/3.0))
  hp,hr=c.hand(side);np_,nr=c.pose(nut);c.local(side,hp+(np_-start),hr,f'{nut}_ratchet_recenter',duration=.12);c.tick(f'{nut}_ratchet_recenter_settle',6);c.grips[side]=0.;c.tick(f'{nut}_ratchet_regrasp',8)
 c.grips[side]=.04;c.tick(f'{nut}_release',12);hp,hr=c.hand(side);c.move(side,hp+[0,0,.06],hr,f'{nut}_retreat',tcp=False);planner=c.rm.planner[c.robots[side].robot_name];hotload.load('routing',c.TASK/'code/routing.py').home(c,side,f'{nut}_home')
 final=c.metric(i);c.report.setdefault('released_pairs',[]).append(final);c.save()
 if final['xy_m']>=.003 or final['axis_deg']>=15 or final['depth_m']<.008:raise RuntimeError('Released pair failed source physical contract '+nut+': '+str(final))

def finish_pair(c,i,tool):
 nut='nut'+str(i);bolt='bolt'+str(i);position,rotation=c.pose(nut)
 state={'nut':nut,'anchor_z':float(position[2]),'floor_z':float(c.box(bolt)[1][2]-c.bounds[nut][0][2]-.012),'last_yaw':math.atan2(float(rotation[1,0]),float(rotation[0,0])),'angle':0.}
 sentinel=object();previous_state=c.__dict__.get('_helix_state',sentinel);previous_tick=c.__dict__.get('tick',sentinel);original_tick=c.tick;c._helix_state=state
 def measured_tick(self,phase,n=1):
  for _ in range(n):
   original_tick(phase,1)
   _,measured_rotation=self.pose(nut);update_helix(state,measured_rotation)
 c.tick=types.MethodType(measured_tick,c)
 c.report.setdefault('integrated_helix_anchors',[]).append({k:v for k,v in state.items()})
 try:return _integrated_finish(c,i,tool)
 finally:
  c.report.setdefault('integrated_helix_summaries',[]).append(dict(nut=nut,measured_turns=state['angle']/(2*math.pi),anchor_z_m=state['anchor_z'],command_floor_z_m=state['floor_z']))
  if previous_state is sentinel:c.__dict__.pop('_helix_state',None)
  else:c._helix_state=previous_state
  if previous_tick is sentinel:c.__dict__.pop('tick',None)
  else:c.tick=previous_tick

def run(c,start_index=0):
 original_finish=continuation.base.finish_pair;continuation.base.finish_pair=finish_pair
 sentinel=object();previous_tick=c.__dict__.get('tick',sentinel);original_tick=c.tick
 def bounded_tick(self,phase,n=1):
  for _ in range(n):
   if not self.capture and self.frames>=getattr(self,'qualification_frame_cap',2400):raise RuntimeError('Complete-episode physical clock limit reached in live-policy qualification')
   original_tick(phase,1)
 c.tick=types.MethodType(bounded_tick,c)
 c.report['integrated_helix_policy']={'trial_version':11,'source_reference':'measured_integrated_helix_v1 from preserved source result','nominal_lead_m_per_turn':.003,'commanded_depth_cap_m':.012,'final_acceptance_unchanged':True,'cumulative_measured_rotation':True,'reset_feed_at_each_stroke':False,'continuation_planner':'v7','source_mesh_friction_drives_unchanged':True}
 try:return continuation.run(c,start_index=start_index)
 finally:
  continuation.base.finish_pair=original_finish
  if previous_tick is sentinel:c.__dict__.pop('tick',None)
  else:c.tick=previous_tick
