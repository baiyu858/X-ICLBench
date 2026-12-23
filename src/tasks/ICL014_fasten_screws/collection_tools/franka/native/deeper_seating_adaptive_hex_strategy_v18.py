"""Trial: retain adaptive measured helix; physically seat nut2 to5mm before rotation."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import hotload
adaptive=hotload.load('adaptive_hex_base_v18',Path(__file__).resolve().parent/'adaptive_hex_helix_strategy_v17.py')
pregrasp=adaptive.base
helix=pregrasp.base
pickup=helix.continuation.base
def finish_pair(c,i,tool):return pickup.finish_pair(c,i,tool)

def _run_with_measured_seating(c,start_index=0):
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
  hp,hr=c.hand(side);np_,nr=c.pose(nut);rel=hr.T@(np_-hp);bolt_top=c.box(bolt)[1][2];nut_low_local=c.bounds[nut][0][2];entry_root_z=bolt_top-nut_low_local-getattr(c,'entry_depth_override_m',{}).get(i,.0035)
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

def run(c,start_index=0):
 sentinel=object();prior=c.__dict__.get('entry_depth_override_m',sentinel);old_run=pickup.run
 c.entry_depth_override_m={2:.005};pickup.run=_run_with_measured_seating
 c.report['measured_seating_policy']={'version':18,'nut2_entry_target_m':.005,'other_entry_targets_m':.0035,'physical_robot_actuation_only':True,'source_fixture_and_dynamics_unchanged':True,'final_depth_min_m':.008,'whole_episode_frame_cap':2400}
 try:return adaptive.run(c,start_index=start_index)
 finally:
  pickup.run=old_run
  if prior is sentinel:c.__dict__.pop('entry_depth_override_m',None)
  else:c.entry_depth_override_m=prior
