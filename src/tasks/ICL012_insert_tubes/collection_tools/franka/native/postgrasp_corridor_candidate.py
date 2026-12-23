"""Motor-only candidate: re-evaluate insertion after measured grasp migration."""
import numpy as np
from scipy.spatial.transform import Rotation

def ensure_corridor(c,s,label,hole,upright):
 for revision in range(3):
  tip,oR=c.pose(label);hp,hR=c.hand(s);relp=hR.T@(tip-hp);relR=hR.T@oR
  desiredR=upright@relR.T;start=tip-desiredR@relp;goal=np.asarray(hole)-np.array([0,0,.055])-desiredR@relp
  seed=c.rm.get_joint(c.robots[s])[0]
  corridor=c.straight_plan(s,start,desiredR,goal,desiredR,seed)
  if corridor is not None:
   c.report.setdefault('postgrasp_corridor_checks',[]).append(dict(tube=label,revision=revision,relative_tip_m=relp.tolist(),native_table_clearance_m=c.native_table_clearance.minimum(s,corridor['position'])))
   return upright
  if revision==2:raise RuntimeError('No measured postgrasp insertion corridor '+label)
  found=None
  for turn in sorted(range(15,360,15),key=lambda v:abs((v+180)%360-180)):
   candidate=Rotation.from_euler('z',turn,degrees=True).as_matrix()@upright
   handR=candidate@relR.T;handp=tip-handR@relp
   solutions=c.closest_ik(s,handp,handR,c.rm.get_joint(c.robots[s])[0],all_solutions=True)
   for joints in sorted(solutions,key=lambda q:np.linalg.norm(q-c.rm.get_joint(c.robots[s])[0])):
    low=np.asarray(hole)-np.array([0,0,.055])-handR@relp
    segment=c.straight_plan(s,handp,handR,low,handR,joints)
    if segment is None:continue
    inserted=[x['tube'] for x in c.report.get('assignments',[]) if x['tube']!=label]
    if inserted and min(np.linalg.norm(low[:2]-c.pose(other)[0][:2]) for other in inserted)<.09:continue
    planner=c.rm.planner[c.robots[s].robot_name]
    path=planner.plan_joint(c.rm.get_joint(c.robots[s])[0],joints)
    if path['status']!='Success':continue
    if c.native_table_clearance.minimum(s,path['position'])<.003:continue
    if c.pickup_rack_clearance.collision(s,path['position']):continue
    found=(candidate,path,turn);break
   if found is not None:break
  if found is None:raise RuntimeError('No safe postgrasp wrist reorientation '+label)
  upright,path,turn=found
  print('POSTGRASP_REORIENT',label,revision,turn,relp.tolist(),flush=True)
  c.path(s,path,label+'_postgrasp_reorient',duration=.4,speed=1.9)
  c.object_move(s,label,tip,upright,label+'_postgrasp_restore_high',duration=.3)
  c.report.setdefault('postgrasp_reorientations',[]).append(dict(tube=label,turn_deg=turn,revision=revision))
