from scipy.spatial.transform import Rotation
import numpy as np,json
s='left';label='tube2';p,R=c.pose(label);p[2]=.98;c.object_move(s,label,p,R,'third_withdraw',duration=.5);c.tick('other_tubes_settle',30)
p,oR=c.pose(label);hp,hR=c.hand(s);relp=hR.T@(p-hp);relR=hR.T@oR;choices=[];rows=[]
for hole in [0,7]:
 for spin in range(-180,181,30):
  desired=Rotation.from_euler('z',spin,degrees=True).as_matrix()@oR;handR=desired@relR.T;target=np.array([*c.holes[hole][:2],.98]);handp=target-handR@relp
  goal_tip=c.holes[hole]-np.array([0,0,.055]);low_hand=goal_tip-handR@relp
  clearance=min(np.linalg.norm(low_hand[:2]-c.pose(other)[0][:2]) for other in ['tube0','tube1'])
  row={'hole':hole,'spin':spin,'clearance':float(clearance)}
  if clearance<.09:row['status']='clearance';rows.append(row);continue
  path=c.plan(s,handp,handR);row['status']=path['status']
  if path['status']=='Success':
   seed=np.asarray(path['position'][-1]);endp=goal_tip-handR@relp;straight=c.straight_plan(s,handp,handR,endp,handR,seed);row['straight']=straight is not None
   if straight is not None:choices.append((desired,path,hole,spin,clearance))
  rows.append(row)
(TASK/'reports/third_clearance_search.json').write_text(json.dumps(rows,indent=2));assert choices,rows
R,path,hole,spin,clearance=max(choices,key=lambda x:x[4]);print('THIRD_CLEARANCE_CHOICE',hole,spin,clearance,flush=True);c.path(s,path,'third_clearance_rotate',duration=.7,speed=1.5)
for correction in range(4):
 target=c.holes[hole]+np.array([0,0,.025]);c.object_move(s,label,target,R,'third_precise_align',duration=.3)
 if np.linalg.norm(c.pose(label)[0]-target)<.0015:break
c.object_move(s,label,c.holes[hole]-np.array([0,0,.055]),R,'third_clear_insert',duration=.65)
c.grips[s]=.04;c.tick('third_release',12);hp,hR=c.hand(s);c.move(s,hp-hR[:,2]*.055,hR,'third_retreat',tcp=False,duration=.3)
c.path(s,c.rm.planner[c.robots[s].robot_name].plan_joint(c.rm.get_joint(c.robots[s])[0],c.home[s]),'third_home',duration=.3,speed=2.0);c.tick('third_stability',61)
(TASK/'reports/third_clearance_physical_result.json').write_text(json.dumps({'hole':hole,'spin_delta':spin,'clearance':clearance,'tubes':{k:c.state(k) for k in c.rigid}},indent=2))
