"""Measured side-lock presentation with a bounded native key insertion/turn preview."""
import math,time,numpy as np
from scipy.spatial.transform import Rotation

def predicted_shackle_travel(control,rotation):
 from pxr import UsdPhysics
 from task_packages.T13_insert_key_turn.tools.expert.geometry import PADLOCK_OPEN_TRAVEL
 mass=float(UsdPhysics.MassAPI(control.stage.GetPrimAtPath('/World/T13Padlock/shackle')).GetMassAttr().Get());stiffness=float(control.shackle_drive.GetStiffnessAttr().Get());gravity=np.asarray(getattr(getattr(control.env.sim.sim,'cfg',None),'gravity',(0.,0.,-9.81)),dtype=float)
 assert mass>0 and stiffness>0
 return float(np.clip(PADLOCK_OPEN_TRAVEL+mass*float(gravity@rotation[:,1])/stiffness,0.,PADLOCK_OPEN_TRAVEL))

def key_chain(control,body_position,body_rotation,branch_hints=None):
 from key_control import padlock_insertion_goal,quat
 side=control.assignment['key'];robot=control.robots[side];planner=control.rm.planner[robot.robot_name];seed=control.rm.get_joint(robot)[0].copy();relative_position,relative_rotation=control.relative(side,'key')
 art=control.rm.robot_key[control.rm.robot_list.index(robot)];limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,robot.arm_joint_indices,:];margin=10.;hints={}
 def target(depth,angle=0.):
  pos,rot=padlock_insertion_goal(body_position,quat(body_rotation),control.key_bbox,target_depth_m=depth);rot=rot@Rotation.from_euler('z',-angle,degrees=True).as_matrix();hr=rot@relative_rotation.T;return pos-hr@relative_position,hr
 def inspect(path,start):
  if path['status']!='Success':return None
  points=np.asarray(path['position']);return float(np.min(np.minimum(points-limits[:,0],limits[:,1]-points)))
 for depth,name in [(control.recipe['far_alignment_depth_m'],'key_align_far'),(-.025,'key_align')]:
  hp,hr=target(depth)
  if branch_hints and name in branch_hints:
   hint=np.asarray(branch_hints[name]);began=time.perf_counter();ik=planner.solve_ik_to_joint(hint,np.r_[hp,quat(hr)].tolist(),robot.entity_origin_pose);control.add_time('planner_ik_s',time.perf_counter()-began)
   if ik['status']!='Success' or np.max(np.abs(np.asarray(ik['joint_value'])-hint))>.35:return dict(passed=False,error=name+' attained seeded branch unavailable')
   began=time.perf_counter();path=planner.plan_joint(seed,ik['joint_value']);control.add_time('planner_joint_s',time.perf_counter()-began)
  else:path=control.plan(side,hp,hr,seed=seed)
  current=inspect(path,seed)
  if current is None:return dict(passed=False,error=name+' native free plan failed')
  margin=min(margin,current)
  if current<.02:return dict(passed=False,error=name+' native joint margin below0.02rad')
  seed=np.asarray(path['position'])[-1].copy();hints[name]=seed.tolist()
 commands=[(float(depth),0.) for depth in np.linspace(-.025,control.recipe['insertion_depth_m'],15)[1:]]+[(control.recipe['insertion_depth_m'],float(angle)) for angle in np.arange(2.5,65.1,2.5)]
 for depth,angle in commands:
  hp,hr=target(depth,angle);began=time.perf_counter();ik=planner.solve_ik_to_joint(seed,np.r_[hp,quat(hr)].tolist(),robot.entity_origin_pose);control.add_time('planner_ik_s',time.perf_counter()-began)
  if ik['status']!='Success':return dict(passed=False,error='Native contact IK failed',depth_m=depth,angle_deg=angle)
  goal=np.asarray(ik['joint_value']);jump=float(np.max(np.abs(goal-seed)))
  if jump>.12:return dict(passed=False,error='Native contact branch jump',joint_jump_rad=jump,depth_m=depth,angle_deg=angle)
  began=time.perf_counter();path=planner.plan_joint(seed,goal);control.add_time('planner_joint_s',time.perf_counter()-began);current=inspect(path,seed)
  if current is None:return dict(passed=False,error='Native contact joint plan failed',depth_m=depth,angle_deg=angle)
  if np.max(np.abs(np.asarray(path['position'])-seed))>.15:return dict(passed=False,error='Native contact intermediate detour',depth_m=depth,angle_deg=angle)
  margin=min(margin,current)
  if current<.02:return dict(passed=False,error='Native contact joint margin below0.02rad',depth_m=depth,angle_deg=angle)
  seed=goal.copy()
 return dict(passed=True,minimum_joint_limit_margin_rad=margin,key_branch_hints=hints)

def present(control):
 from key_control import quat
 side=control.assignment['slot'];robot=control.robots[side];body_position,body_rotation=control.pose('slot');key_position,_=control.pose('key');rp,rr=control.relative(side,'slot');rows=[];selected=None
 positions=[np.array([0.,-.02,1.10]),np.array([-control.workspace_sign*.08,.02,1.10]),np.array([control.workspace_sign*.04,.02,1.12])]
 preferred=control.recipe.get('side_operation_presentation_by_source',{}).get(control.source_case)
 if preferred:positions=[np.array(preferred['position'])]+[p for p in positions if not np.allclose(p,preferred['position'])]
 rotations=([('qualified_source',np.array(preferred['rotation']))] if preferred else [])+[('measured',body_rotation.copy()),('upright',control.operation_lock_rotation())]
 for degrees in [-45.,45.,-60.,60.,-30.,30.]:
  candidate=body_rotation@Rotation.from_euler('x',degrees,degrees=True).as_matrix();normal=-candidate[:,1];desired=key_position-positions[0]
  if np.linalg.norm(normal[:2])>.05:
   yaw=math.atan2(desired[1],desired[0])-math.atan2(normal[1],normal[0]);candidate=Rotation.from_euler('z',yaw).as_matrix()@candidate
  rotations.append(('body_tilt_'+str(degrees),candidate))
 for position in positions:
  for name,rotation in rotations:
   expected=predicted_shackle_travel(control,rotation);row=dict(position=position.tolist(),name=name,rotation=rotation.tolist(),predicted_shackle_open_m=expected);rows.append(row)
   if expected<control.state.report()['thresholds']['shackle_open_m']+.001:row['holder_status']='Rejected gravity-limited opening margin';continue
   hr=rotation@rr.T;hp=position-hr@rp;path=control.plan(side,hp,hr);row['holder_status']=path['status']
   if path['status']!='Success':continue
   preview=key_chain(control,position,rotation,branch_hints=preferred['key_branch_hints'] if preferred and name=='qualified_source' else None);row['key_preview']=preview
   if not preview['passed']:continue
   if selected is None or preview['minimum_joint_limit_margin_rad']>selected[-1]['key_preview']['minimum_joint_limit_margin_rad']:selected=(position,rotation,hp,hr,path,row)
   if preview['minimum_joint_limit_margin_rad']>=.12:break
  if selected and selected[-1]['key_preview']['minimum_joint_limit_margin_rad']>=.12:break
 control.report['side_presentation_search']=dict(candidates=rows,selected=None if selected is None else selected[-1])
 if selected is None:raise RuntimeError('Finite measured side presentation/full key turn preview exhausted')
 position,rotation,hp,hr,path,row=selected
 control.move(side,hp,hr,'position_lock_for_insertion',tcp=False,duration=1.5,planned_path=path)
 control.prepare_operation_grasps();actual_position,actual_rotation=control.pose('slot');control.report['attained_predicted_shackle_open_m']=predicted_shackle_travel(control,actual_rotation)
 if control.report['attained_predicted_shackle_open_m']<control.state.report()['thresholds']['shackle_open_m']+.0005:raise RuntimeError('Attained side presentation gravity margin insufficient for actual18mm opening')
 preview=key_chain(control,actual_position,actual_rotation,branch_hints=row['key_preview']['key_branch_hints']);control.report['attained_side_presentation_preview']=preview
 if not preview['passed']:raise RuntimeError('Attained side presentation needs a new key branch: '+str(preview))
 control.side_key_branch_hints=preview['key_branch_hints']
