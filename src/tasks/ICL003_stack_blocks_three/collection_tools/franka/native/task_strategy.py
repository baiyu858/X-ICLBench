"""Motor-only ordered stacking; measured grasp/lift/place and released stability."""
import numpy as np
from scipy.spatial.transform import Rotation

def hold(c,n,phase):
 for _ in range(n):c.tick(phase)
def down(angle):return (Rotation.from_euler('z',angle)*Rotation.from_euler('x',np.pi)).as_matrix()
def plan(c,s,point,rot,current=None):
 q=Rotation.from_matrix(rot).as_quat();hp=np.asarray(point)-rot@np.array([0,0,c.r['tcp_offset_m']]);rob=c.robots[s]
 return c.rm.planner[rob.robot_name].plan_path(c.rm.get_joint(rob)[0] if current is None else current,hp.tolist()+[q[3],*q[:3]],rob.entity_origin_pose)
def run_task(c):
 from replay_strategy import candidate_path,run as replay
 if candidate_path(c).is_file():return replay(c)
 hold(c,3,'initial_source_settle');initial={k:c.pose(k)[0].copy() for k in c.rigid};c.report['initial_positions']={k:p.tolist() for k,p in initial.items()};c.report['stack_steps']=[]
 support='block_0';last_side=None
 for label in ['block_1','block_2']:
  if label=='block_2':
   from return_collision import protect_stack
   c.report['second_grasp_collision_scene']=protect_stack(c,labels=('block_0','block_1'),margin=.006);c.save()
  pos,ori=c.pose(label);low,high=c.bounds(c.rigid[label]);supportpos,_=c.pose(support);_,supporthi=c.bounds(c.rigid[support]);height=high[2]-low[2]
  point=(low+high)/2;point[2]=max(point[2],.778)
  choice=None;trials=[]
  sides=sorted(c.arm_sides,key=lambda s:np.linalg.norm(np.asarray(c.r['arms'][s]['base_pos'])[:2]-supportpos[:2]))
  yaw=Rotation.from_matrix(ori).as_euler('xyz')[2]
  for s in sides:
   for angle in [yaw,yaw+np.pi/2,yaw+np.pi,yaw-np.pi/2]:
    rot=down(angle);last=c.rm.get_joint(c.robots[s])[0];paths=[]
    for p in [point+[0,0,.055],point,point+[0,0,.065]]:
     path=plan(c,s,p,rot,last)
     if path['status']!='Success':break
     paths.append(path);last=np.asarray(path['position'])[-1]
    trials.append(dict(side=s,yaw=float(angle),segments_passed=len(paths)))
    if len(paths)==3:choice=(s,rot,paths[0]);break
   if choice:break
  c.report.setdefault('grasp_candidates',{})[label]=trials;c.save()
  if choice is None:raise RuntimeError('No complete source grasp branch for '+label)
  s,rot,first=choice
  c.grips[s]=c.r['gripper_open_m'];c.move(s,point+[0,0,.055],rot,'approach_'+label,tcp=True,preplanned=first)
  c.move(s,point,rot,'grasp_'+label,tcp=True)
  c.grips[s]=.0;hold(c,8,'close_'+label)
  before,br=c.pose(label);hp,hr=c.hand(s)
  c.move(s,hp+[0,0,.065],hr,'lift_'+label)
  after,br=c.pose(label);rise=float(after[2]-before[2]);c.report.setdefault('lift_evidence',{})[label]=rise;c.save()
  if rise<.035:raise RuntimeError('Physical lift failed '+label+': '+str(rise))
  hp,hr=c.hand(s);rel=hr.T@(after-hp)
  supportpos,_=c.pose(support);_,supporthi=c.bounds(c.rigid[support]);destination=np.r_[supportpos[:2],supporthi[2]+height/2+.001]
  target=destination-hr@rel;target_above=target+[0,0,.045]
  c.move(s,target_above,hr,'carry_'+label)
  c.move(s,target,hr,'place_'+label)
  # Correct measured lateral slip before releasing, without pose commands.
  for correction in range(2):
   actual,_=c.pose(label);base,_=c.pose(support);delta=base[:2]-actual[:2]
   if np.linalg.norm(delta)<.002:break
   hp,hr=c.hand(s);hp[:2]+=delta;c.move(s,hp,hr,'correct_'+label)
  c.grips[s]=c.r['gripper_open_m'];hold(c,6,'release_'+label)
  hp,hr=c.hand(s);c.move(s,hp+[0,0,.06],hr,'retreat_'+label)
  final,_=c.pose(label);base,_=c.pose(support)
  c.report['stack_steps'].append(dict(block=label,support=support,arm=s,lift_m=rise,final_position=final.tolist(),xy_error_m=float(np.linalg.norm(final[:2]-base[:2])),physical_grasp=True,released=True));c.save()
  if np.linalg.norm(final[:2]-base[:2])>.015:raise RuntimeError('Block slipped during release '+label)
  support=label;last_side=s
 return {'passed':True,'physical_grasp_lifts':dict(c.report['lift_evidence']),'order_bottom_to_top':['block_0','block_1','block_2']}
