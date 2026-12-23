"""Pilot: preoriented physical pinch, measured centre feedback during small twists."""
import numpy as np
from scipy.spatial.transform import Rotation

def finish_pair(c,i,tool):
 nut,bolt='nut'+str(i),'bolt'+str(i);side='left' if c.pose(bolt)[0][0]<0 else 'right';c.joint_velocity_limits=np.full(7,1.8)
 bp,br=c.pose(bolt);target_z=c.box(bolt)[1][2]-c.bounds[nut][0][2]-.0087
 for stroke in range(6):
  reverse=[];start_nut=c.pose(nut)[0].copy();achieved=0
  for step in range(36):
   metric=c.metric(i)
   if metric['depth_m']>=.0083 and metric['xy_m']<.002 and metric['axis_deg']<10:break
   if metric['xy_m']>.012 or metric['axis_deg']>15:raise RuntimeError('Thread contact lost alignment during feedback '+nut)
   hp,hr=c.hand(side);np_,nr=c.pose(nut);rel=hr.T@(np_-hp);relative_rotation=hr.T@nr;yaw=np.arctan2(nr[1,0],nr[0,0]);desired_nut_rotation=Rotation.from_rotvec([0,0,yaw-np.radians(10)]).as_matrix();rotation=desired_nut_rotation@relative_rotation.T
   desired_nut=np.array([bp[0],bp[1],max(target_z,np_[2]-.0015)]);goal=desired_nut-rotation@rel;seed=np.asarray(c.rm.get_joint(c.robots[side])[0])
   try:path,q=c.contact_plan(side,seed,goal,rotation)
   except RuntimeError as exc:
    c.report.setdefault('feedback_rotation_limits',[]).append({'nut':nut,'stroke':stroke,'steps':step,'reason':str(exc)});break
   reverse.extend(path['position']);c.run_path(side,path,f'{nut}_tighten_feedback_{stroke}',duration=.12,settle=False);c.tick(f'{nut}_tighten_feedback_settle',2);achieved+=1
   c.report.setdefault('feedback_metrics',[]).append(dict(stroke=stroke,step=step,**c.metric(i)));c.save()
  metric=c.metric(i)
  if metric['depth_m']>=.0083 and metric['xy_m']<.002 and metric['axis_deg']<10:break
  if not achieved or metric['depth_m']<.003:raise RuntimeError('Insufficient verified rotation/engagement for safe ratchet '+nut)
  c.grips[side]=.04;c.tick(f'{nut}_ratchet_open',6);c.run_path(side,{'status':'Success','position':reverse[::-1]},f'{nut}_ratchet_reset');hp,hr=c.hand(side);np_,nr=c.pose(nut);c.local(side,hp+(np_-start_nut),hr,f'{nut}_ratchet_recenter',duration=.2);c.tick(f'{nut}_ratchet_recenter_settle',6);c.grips[side]=0.;c.tick(f'{nut}_ratchet_regrasp',10)
 metric=c.metric(i)
 if metric['depth_m']<.008 or metric['xy_m']>.003 or metric['axis_deg']>15:raise RuntimeError('Thread contact lost alignment or depth before release '+nut)
 c.grips[side]=.04;c.tick(f'{nut}_release',12);hp,hr=c.hand(side);c.move(side,hp+[0,0,.06],hr,f'{nut}_retreat',tcp=False);planner=c.rm.planner[c.robots[side].robot_name];c.run_path(side,planner.plan_joint(c.rm.get_joint(c.robots[side])[0],c.home[side]),f'{nut}_home');final=c.metric(i);c.report.setdefault('released_pairs',[]).append(final);c.save()
 if final['depth_m']<.008 or final['xy_m']>.003 or final['axis_deg']>15:raise RuntimeError('Released pair failed source physical contract '+nut)

def run(c,start_index=0):
 c.tick('initial_source_state' if start_index==0 else 'diagnostic_resume',6)
 for i in range(start_index,3):
  c.joint_velocity_limits=np.full(7,1.8)
  nut='nut'+str(i);bolt='bolt'+str(i);p,nr=c.pose(nut);bp,br=c.pose(bolt);side='left' if bp[0]<0 else 'right'
  # A fixed top-down hand orientation, and a measured grasp offset throughout.
  tool=Rotation.from_rotvec([0,0,np.radians(120)]).as_matrix()@np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
  c.grips[side]=.04;c.move(side,p+[0,0,.09],tool,f'{nut}_approach');hand_goal=p+[0,0,.002]-tool@np.array([0,0,c.r['tcp_offset_m']]);c.line_hand(side,hand_goal,tool,f'{nut}_descend')
  c.grips[side]=0.;c.tick(f'{nut}_grasp',18)
  before=c.pose(nut)[0];hp,hr=c.hand(side);c.line_hand(side,hp+[0,0,.08],tool,f'{nut}_lift');lifted=c.pose(nut)[0]
  if lifted[2]-before[2]<.045:raise RuntimeError('Physical grasp did not lift '+nut)
  hp,hr=c.hand(side);np_,nr=c.pose(nut);rel=hr.T@(np_-hp);bolt_top=c.box(bolt)[1][2];nut_low_local=c.bounds[nut][0][2];entry_root_z=bolt_top-nut_low_local-.0020
  c.report.setdefault('grasp_offsets',[]).append({'nut':nut,'hand_relative_nut':rel.tolist(),'phase':'after_lift'});c.save()
  above=np.array([bp[0],bp[1],entry_root_z+.06]);c.move(side,above-tool@rel,tool,f'{nut}_transfer',tcp=False)
  # Re-read the contact grasp offset after acceleration; do not teleport the nut.
  hp,hr=c.hand(side);np_,nr=c.pose(nut);newrel=hr.T@(np_-hp)
  if np.linalg.norm(newrel-rel)>.012:raise RuntimeError('Nut slipped before insertion '+nut)
  rel=newrel;entry=np.array([bp[0],bp[1],entry_root_z]);c.line_hand(side,entry-tool@rel,tool,f'{nut}_thread_entry',speed=.07)
  # Wait for the final local stroke, then correct using measured nut pose.
  c.tick(f'{nut}_entry_converge',18)
  for correction in range(8):
   if c.metric(i)['axis_deg']>15:raise RuntimeError('Nut tilted beyond entry safety bound '+nut)
   measured=c.pose(nut)[0];delta=entry-measured
   if np.linalg.norm(delta[:2])<.001 and abs(delta[2])<.001:break
   if np.linalg.norm(delta)>.012:delta*=.012/np.linalg.norm(delta)
   hp,hr=c.hand(side);c.local(side,hp+delta,hr,f'{nut}_entry_correction',duration=.25);c.tick(f'{nut}_entry_correction_settle',12)
  entry_metric=c.metric(i);c.report.setdefault('entry_metrics',[]).append(entry_metric);c.save()
  if entry_metric['xy_m']>.003:raise RuntimeError('Nut/bolt thread-entry alignment exceeded 1.5 mm '+nut)
  finish_pair(c,i,tool)
 for s in c.robots:
  c.grips[s]=.04;c.run_path(s,c.rm.planner[c.robots[s].robot_name].plan_joint(c.rm.get_joint(c.robots[s])[0],c.home[s]),'both_arms_home_'+s)
 c.tick('final_stable',60)
