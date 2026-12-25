"""Trial: retain grasp and add at most0.75mm real axial hand feed per stroke."""
import numpy as np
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
  # A small real axial hand stroke while retaining the grasp addresses
  # measured shallow progress. Geometry, friction and drive gains stay fixed.
  if now['depth_m']<.00925 and now['xy_m']<.001 and now['axis_deg']<5:
   feed=min(.00075,max(0.,.0095-now['depth_m']))
   hp,hr=c.hand(side);before_feed=now
   c.local(side,hp-[0,0,feed],hr,f'{nut}_measured_axial_feed_{stroke}',duration=.20)
   c.tick(f'{nut}_measured_axial_feed_settle',6);now=c.metric(i)
   c.report.setdefault('axial_feed_metrics',[]).append({'nut':nut,'stroke':stroke,'commanded_hand_descent_m':feed,'before':before_feed,'after':now});c.save()
  if now['xy_m']>.004 or now['axis_deg']>15:raise RuntimeError('Thread contact lost alignment '+nut)
  if now['depth_m']>=.00925 and now['xy_m']<.003 and now['axis_deg']<15:break
  c.grips[side]=.035;c.tick(f'{nut}_ratchet_open',6)
  c.run_path(side,{'status':'Success','position':paths[::-1]},f'{nut}_ratchet_reset',duration=max(.3,achieved_angle/3.0))
  hp,hr=c.hand(side);np_,nr=c.pose(nut);c.local(side,hp+(np_-start),hr,f'{nut}_ratchet_recenter',duration=.12);c.tick(f'{nut}_ratchet_recenter_settle',6);c.grips[side]=0.;c.tick(f'{nut}_ratchet_regrasp',8)
 c.grips[side]=.04;c.tick(f'{nut}_release',12);hp,hr=c.hand(side);c.move(side,hp+[0,0,.06],hr,f'{nut}_retreat',tcp=False);planner=c.rm.planner[c.robots[side].robot_name];hotload.load('routing',c.TASK/'code/routing.py').home(c,side,f'{nut}_home')
 final=c.metric(i);c.report.setdefault('released_pairs',[]).append(final);c.save()
 if final['xy_m']>=.003 or final['axis_deg']>=15 or final['depth_m']<.008:raise RuntimeError('Released pair failed source physical contract '+nut+': '+str(final))

def run(c,start_index=0):
 c.tick('initial_source_state' if start_index==0 else 'diagnostic_resume',6)
 for i in range(start_index,3):
  c.record_motion_history=True;c.motion_history={s:[np.asarray(c.rm.get_joint(c.robots[s])[0]).copy()] for s in c.robots}
  c.joint_velocity_limits=np.full(7,1.8)
  nut='nut'+str(i);bolt='bolt'+str(i);p,nr=c.pose(nut);bp,br=c.pose(bolt);side='left' if bp[0]<0 else 'right'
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
