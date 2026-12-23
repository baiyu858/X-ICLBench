"""Bounded native-safe alternative IK branches for third-tube insertion."""
import numpy as np
from scipy.spatial.transform import Rotation
# Physical source037 original-command replay qualified this high wrist branch.
SOURCE037_HIGH_SEED = [-1.8607038259506226, -0.037020739167928696, 0.9524822235107422, -2.592667818069458, 2.307523727416992, 1.9933505058288574, -1.9217795133590698]

def search_native_branches(c,s,label,hole,upright,high,reserve_frames=240):
 op,oR=c.pose(label);hp,hR=c.hand(s);relp=hR.T@(op-hp);relR=hR.T@oR
 turns=[-60,-90,-30,30,60,90,120,150,180]
 turns += [v for v in range(-165,181,15) if v not in turns]
 occupied=[a['tube'] for a in c.report.get('assignments',[]) if a['tube']!=label]
 cap_top=max((c.pose(other)[0][2]+.15*c.pose(other)[1][2,1]+.018*np.linalg.norm(c.pose(other)[1][2,[0,2]]) for other in occupied),default=.765)
 for turn in turns:
  candidate=Rotation.from_euler('z',turn,degrees=True).as_matrix()@upright;handR=candidate@relR.T;high_hand=high-handR@relp;low_hand=c.holes[hole]-np.array([0,0,.055])-handR@relp
  clearance=min((np.linalg.norm(low_hand[:2]-c.pose(other)[0][:2]) for other in occupied),default=1.)
  if clearance<.09:continue
  measured=c.rm.get_joint(c.robots[s])[0];solutions=[]
  if c.source_case=='clean/episode_037' and turn==-60:
   hint=c.closest_ik(s,high_hand,handR,np.asarray(SOURCE037_HIGH_SEED))
   if hint is not None:solutions.append(hint)
  generated=c.closest_ik(s,high_hand,handR,measured,all_solutions=True)
  for q in sorted(generated,key=lambda q:np.linalg.norm(q-measured)):
   if all(np.linalg.norm(q-other)>.05 for other in solutions):solutions.append(q)
  for index,joints in enumerate(solutions[:12]):
   item=dict(turn_deg=turn,branch=index,hole=hole,cap_clearance_m=float(clearance),status='corridor_rejected')
   c.report.setdefault('third_branch_search',[]).append(item)
   straight=c.straight_plan(s,high_hand,handR,low_hand,handR,joints)
   if straight is None:continue
   collision=c.pickup_rack_clearance.collision_other_tubes(s,straight['position'],label)
   if collision:item.update(status='native_neighbor_insertion_rejected',collision=collision);continue
   planner=c.rm.planner[c.robots[s].robot_name];path=planner.plan_joint(measured,joints)
   if path['status']!='Success':item['status']='high_joint_path_rejected';continue
   if not c.native_self_valid(s,path) or c.native_table_clearance.minimum(s,path['position'])<.001 or c.pickup_rack_clearance.collision(s,path['position']):item['status']='native_high_path_rejected';continue
   if c.pickup_rack_clearance.collision_other_tubes(s,path['position'],label):item['status']='native_neighbor_high_path_rejected';continue
   lowest=min(float((c.pickup_rack_clearance.poses(s,q)['panda_hand']@np.r_[relp,1.])[2]) for q in path['position'])
   item.update(minimum_carried_tip_z_m=lowest,cap_top_estimate_m=float(cap_top))
   if lowest<cap_top+.01:item['status']='carried_tip_path_low';continue
   points=np.vstack([measured,np.asarray(path['position'])]);path_frames=int(np.ceil(max(np.max(np.abs(np.diff(points,axis=0)),axis=1).sum()/1.9,.7)*30))+18
   if c.frames+path_frames+reserve_frames>=1199:item['status']='remaining_duration_budget_rejected';continue
   item.update(status='chosen',high_joints_rad=np.asarray(joints).tolist(),estimated_reorient_frames=path_frames)
   return candidate,path,turn,clearance
 return None
