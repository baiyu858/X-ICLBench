import json,time,numpy as np
from scipy.spatial.transform import Rotation
assert c.source_case=='clean/episode_037' and not c.capture and c.pose('tube2')[0][2]>.95
started=time.monotonic();error=None;search=[];found=None
s='left';label='tube2';hole=0;high=np.array([*c.holes[0][:2],.98]);op,oR=c.pose(label);hp,hR=c.hand(s);relp=hR.T@(op-hp);relR=hR.T@oR
axis=oR[:,1];cross=np.cross(axis,[0,0,1]);angle=np.arccos(np.clip(axis[2],-1,1));upright=Rotation.from_rotvec(cross/max(np.linalg.norm(cross),1e-9)*angle).as_matrix()@oR
try:
 for turn in [-60,120,-90,-30,150,-75,-45,-15,0,135]:
  candidate=Rotation.from_euler('z',turn,degrees=True).as_matrix()@upright;handR=candidate@relR.T;high_hand=high-handR@relp;low_hand=c.holes[hole]-np.array([0,0,.055])-handR@relp
  clearance=min(np.linalg.norm(low_hand[:2]-c.pose(other)[0][:2]) for other in ['tube0','tube1'])
  if clearance<.08:continue
  measured=c.rm.get_joint(c.robots[s])[0];solutions=c.closest_ik(s,high_hand,handR,measured,all_solutions=True);unique=[]
  for q in sorted(solutions,key=lambda q:np.linalg.norm(q-measured)):
   if all(np.linalg.norm(q-other)>.05 for other in unique):unique.append(q)
  for index,joints in enumerate(unique[:8]):
   before={k:c.report.get(k,0) for k in ['native_link6_table_rejections','native_link25_self_rejections','held_gripper_rack_rejections']}
   straight=c.straight_plan(s,high_hand,handR,low_hand,handR,joints)
   after={k:c.report.get(k,0) for k in before};item=dict(turn_deg=turn,branch=index,cap_clearance_m=float(clearance),status='corridor_rejected' if straight is None else 'corridor_safe',native_rejections={k:after[k]-before[k] for k in before});search.append(item)
   if straight is None:continue
   planner=c.rm.planner[c.robots[s].robot_name];path=planner.plan_joint(measured,joints)
   if path['status']!='Success':item['status']='joint_path_rejected';continue
   if not c.native_self_valid(s,path) or c.native_table_clearance.minimum(s,path['position'])<.001 or c.pickup_rack_clearance.collision(s,path['position']):item['status']='native_high_path_rejected';continue
   lowest=min(float((c.pickup_rack_clearance.poses(s,q)['panda_hand']@np.r_[relp,1.])[2]) for q in path['position']);item['minimum_carried_tip_z_m']=lowest
   cap_top=max(c.pose(other)[0][2]+.15*c.pose(other)[1][2,1]+.018*np.linalg.norm(c.pose(other)[1][2,[0,2]]) for other in ['tube0','tube1']);item['cap_top_estimate_m']=float(cap_top)
   if lowest<cap_top+.01:item['status']='carried_tip_path_low';continue
   item['status']='chosen';found=(candidate,path,turn,clearance);break
  if found:break
 if not found:raise RuntimeError('No safe alternate high IK branch for third insertion')
 upright,path,turn,clearance=found;c.path(s,path,'tube2_clearance_reorient',duration=.7,speed=1.9);c.report['third_cap_clearance_m']=float(clearance);c.report['third_clearance_turn_deg']=turn
 align=c.holes[hole]+np.array([0,0,.025])
 for correction in range(4):
  c.object_move(s,label,align,upright,'tube2_align'+str(correction),duration=.22);measured,mR=c.pose(label)
  if np.linalg.norm(measured-align)<.0015 and np.linalg.norm(mR[:,1]-[0,0,1])<.02:break
 else:raise RuntimeError('Precise hole alignment failed')
 op,oR=c.pose(label);hp,hR=c.hand(s);relp=hR.T@(op-hp);relR=hR.T@oR;handR=upright@relR.T;endp=c.holes[hole]-np.array([0,0,.055])-handR@relp
 safe=c.straight_plan(s,hp,hR,endp,handR,c.rm.get_joint(c.robots[s])[0]);assert safe is not None,'Measured preinsert corridor invalid'
 c.insert(s,label,c.holes[hole],upright);c.grips[s]=.04;c.tick('tube2_release',9);hp,hR=c.hand(s)
 try:c.linear(s,hp-hR[:,2]*.055+np.array([0,0,.025]),hR,'tube2_retreat',tcp=False,duration=.3)
 except RuntimeError as exc:
  if 'No continuous Cartesian path' not in str(exc):raise
  c.linear(s,hp+np.array([0,0,.06]),hR,'tube2_retreat_up',tcp=False,duration=.3)
 c.return_home(s,'tube2_home');c.report['assignments'].append(dict(tube=label,arm=s,hole=hole,lift_m=c.report['lift_m'][label]));c.tick('final_stability',61)
except Exception as exc:
 error=repr(exc)
 if getattr(c,'poisoned',None):raise
report={'source':'clean/episode_037','probe':'same held tube, alternative high IK branches for complete straight insertion','error':error,'search':search,'frames':c.frames,'simulation_duration_s':c.frames/30,'wall_s':time.monotonic()-started,'report':c.report,'tubes':{k:c.state(k) for k in c.rigid}}
(TASK/'reports/layout037_branches_capbound_probe.json').write_text(json.dumps(report,indent=2));print('THIRD_BRANCH_CAPBOUND_DONE',json.dumps(report),flush=True)
