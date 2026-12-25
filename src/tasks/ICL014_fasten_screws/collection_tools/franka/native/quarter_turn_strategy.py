"""Isolated scene; retain grasp; measured 30-degree integrated-helix segments."""
import numpy as np,hotload
from scipy.spatial.transform import Rotation
base=hotload.load('quarter_base',__import__('pathlib').Path(__file__).resolve().parent/'gentle_base_strategy.py')

base_finalize=base.finish_pair

def finish_pair(c,i,tool):
 nut,bolt='nut'+str(i),'bolt'+str(i);side='left' if c.pose(bolt)[0][0]<0 else 'right';bp,br=c.pose(bolt);z_start=c.pose(nut)[0][2];turn=0.;last_nr=c.pose(nut)[1];last_yaw=np.arctan2(last_nr[1,0],last_nr[0,0]);target_z=c.box(bolt)[1][2]-c.bounds[nut][0][2]-.0097
 c.joint_velocity_limits=np.array([2.1,2.1,2.1,2.1,2.5,2.5,2.5]);c.grips[side]=0.;c.tick(f'{nut}_feedback_grasp',6)
 for stroke in range(8):
  reverse=[];start_np=c.pose(nut)[0].copy();achieved=0
  for segment in range(2):
   m=c.metric(i)
   if m['depth_m']>=.00925 and m['xy_m']<.002 and m['axis_deg']<10:break
   if m['xy_m']>.003 or m['axis_deg']>12:raise RuntimeError('Thread contact lost alignment during measured helix '+nut)
   hp,hr=c.hand(side);np_,nr=c.pose(nut);rel=hr.T@(np_-hp);relrot=hr.T@nr;yaw=np.arctan2(nr[1,0],nr[0,0]);angle=np.radians(min(90,max(10,(.0097-m['depth_m'])/.003*360)));seed=np.asarray(c.rm.get_joint(c.robots[side])[0]);paths=[]
   desired_z=max(target_z,z_start-.003*(turn+angle)/(2*np.pi),np_[2]-.0025)
   try:
    for fraction in np.linspace(1/max(1,int(np.ceil(angle/np.radians(5)))),1,max(1,int(np.ceil(angle/np.radians(5))))):
     rr=Rotation.from_rotvec([0,0,yaw-angle*fraction]).as_matrix()@relrot.T;goal_nut=np.r_[bp[:2],np_[2]+(desired_z-np_[2])*fraction];path,q=c.contact_plan(side,seed,goal_nut-rr@rel,rr);paths.extend(path['position']);seed=q
   except RuntimeError as exc:
    c.report.setdefault('feedback_rotation_limits',[]).append({'nut':nut,'stroke':stroke,'segment':segment,'reason':str(exc)});break
   reverse.extend(paths);c.run_path(side,{'status':'Success','position':paths},f'{nut}_tighten_feedback_{stroke}',duration=max(.18,angle/3),settle=False);c.tick(f'{nut}_tighten_feedback_settle',4)
   nr=c.pose(nut)[1];new_yaw=np.arctan2(nr[1,0],nr[0,0]);increment=-float(np.arctan2(np.sin(new_yaw-last_yaw),np.cos(new_yaw-last_yaw)));turn+=increment;last_yaw=new_yaw;achieved+=1
   c.report.setdefault('feedback_metrics',[]).append(dict(stroke=stroke,segment=segment,measured_turns=turn/(2*np.pi),desired_z=desired_z,**c.metric(i)));c.save()
  m=c.metric(i)
  if m['depth_m']>=.00925 and m['xy_m']<.002 and m['axis_deg']<10:break
  if not achieved or m['depth_m']<.003:raise RuntimeError('Insufficient verified rotation/engagement for safe feedback ratchet '+nut)
  c.grips[side]=.04;c.tick(f'{nut}_ratchet_open',6);c.run_path(side,{'status':'Success','position':reverse[::-1]},f'{nut}_ratchet_reset');hp,hr=c.hand(side);np_,nr=c.pose(nut);c.local(side,hp+(np_-start_np),hr,f'{nut}_ratchet_recenter',duration=.15);c.tick(f'{nut}_ratchet_recenter_settle',6);c.grips[side]=0.;c.tick(f'{nut}_ratchet_regrasp',8)
 m=c.metric(i)
 if m['depth_m']<.00925 or m['xy_m']>.003 or m['axis_deg']>15:raise RuntimeError('Thread contact lost before feedback release '+nut)
 # The base finalizer sees the achieved depth and performs release/retreat/home.
 base_finalize(c,i,tool)

def run(c,start_index=0):
 original=base.finish_pair;base.finish_pair=finish_pair
 try:base.run(c,start_index=start_index)
 finally:base.finish_pair=original
