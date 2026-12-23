"""Measured side-lock presentation with a bounded native key insertion/turn preview."""
import math,time,numpy as np
from scipy.spatial.transform import Rotation

def predicted_shackle_travel(control,rotation):
 from pxr import UsdPhysics
 from task_packages.T13_insert_key_turn.tools.expert.geometry import PADLOCK_OPEN_TRAVEL
 mass=float(UsdPhysics.MassAPI(control.stage.GetPrimAtPath('/World/T13Padlock/shackle')).GetMassAttr().Get());stiffness=float(control.shackle_drive.GetStiffnessAttr().Get());gravity=np.asarray(getattr(getattr(control.env.sim.sim,'cfg',None),'gravity',(0.,0.,-9.81)),dtype=float)
 assert mass>0 and stiffness>0
 return float(np.clip(PADLOCK_OPEN_TRAVEL+mass*float(gravity@rotation[:,1])/stiffness,0.,PADLOCK_OPEN_TRAVEL))

def free_limit_exit(points,start,limits,required=.02):
 points=np.asarray(points);start=np.asarray(start);limits=np.asarray(limits)
 if not all(np.isfinite(value).all() for value in [points,start,limits]):return None
 start_gaps=np.minimum(start-limits[:,0],limits[:,1]-start);gaps=np.minimum(points-limits[:,0],limits[:,1]-points)
 if float(start_gaps.min())<0. or float(start_gaps.min())>=required or float(gaps.min())<0.:return None
 if float(gaps[-1].min())<required or np.any(gaps<np.minimum(start_gaps,required)-1e-5):return None
 return dict(start_min_margin_rad=float(start_gaps.min()),path_min_margin_rad=float(gaps.min()),end_min_margin_rad=float(gaps[-1].min()),no_new_limit_proximity=True,native_path_collision_checked=True)

def _key_chain(control,body_position,body_rotation,branch_hints=None,holder_joints=None):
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
  from interarm_geometry import forearm_self_sweep
  forearm=forearm_self_sweep(control,side,dict(status='Success',position=np.vstack([seed,np.asarray(path['position'])])))
  if not forearm['passed']:return dict(passed=False,error=name+' forearm self collision',forearm_clearance=forearm)
  from interarm_geometry import sweep
  clearance=sweep(control,side,path,holder_joints)
  if not clearance['passed']:return dict(passed=False,error=name+' other-arm swept path blocked',interarm_clearance=clearance)
  from interarm_geometry import proximal_arm_sweep
  proximal=proximal_arm_sweep(control,side,dict(status='Success',position=np.vstack([seed,np.asarray(path['position'])])),holder_joints)
  if not proximal['passed']:return dict(passed=False,error=name+' proximal collider route blocked',proximal_clearance=proximal)
  from interarm_geometry import carried_key_sweep
  key_clearance=carried_key_sweep(control,side,dict(status='Success',position=np.vstack([seed,np.asarray(path['position'])])),holder_joints,minimum_support_clearance_m=control.recipe.get('key_free_path_minimum_lift_by_source_m',{}).get(control.source_case))
  if not key_clearance['passed']:return dict(passed=False,error=name+' held-key free path clearance failed',carried_key_clearance=key_clearance)
  control.report.setdefault('carried_key_free_path_previews',[]).append(dict(phase=name,**key_clearance))
  control.report.setdefault('interarm_free_path_previews',[]).append(dict(phase=name,**clearance))
  scored_margin=current
  if current<.02:
   exit_proof=free_limit_exit(path['position'],seed,limits) if name=='key_align_far' else None
   if exit_proof is None:return dict(passed=False,error=name+' native joint margin below0.02rad')
   control.report.setdefault('safe_free_limit_exits',[]).append(dict(phase=name,**exit_proof));scored_margin=exit_proof['end_min_margin_rad']
  margin=min(margin,scored_margin)
  seed=np.asarray(path['position'])[-1].copy();hints[name]=seed.tolist()
 contact_points=[seed.copy()]
 commands=[(float(depth),0.) for depth in np.linspace(-.025,control.recipe['insertion_depth_m'],15)[1:]]+[(control.recipe['insertion_depth_m'],float(angle)) for angle in np.arange(2.5,65.1,2.5)]
 withdrawal=control.recipe.get('preview_axial_withdrawal_by_source',{}).get(control.source_case,False)
 if withdrawal:
  commands.extend((float(depth),65.) for depth in np.linspace(control.recipe['insertion_depth_m'],-.040,20)[1:])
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
  contact_points.extend(np.asarray(path['position']).copy())
  seed=goal.copy()
 from interarm_geometry import proximal_arm_sweep
 proximal=proximal_arm_sweep(control,side,dict(status='Success',position=np.asarray(contact_points)),holder_joints)
 if not proximal['passed']:return dict(passed=False,error='Complete insertion/turn proximal collider route blocked',proximal_clearance=proximal)
 from interarm_geometry import forearm_self_sweep
 forearm=forearm_self_sweep(control,side,dict(status='Success',position=np.asarray(contact_points)))
 if not forearm['passed']:return dict(passed=False,error='Complete insertion/turn forearm self collision',forearm_clearance=forearm)
 return dict(passed=True,minimum_joint_limit_margin_rad=margin,key_branch_hints=hints,full_contact_proximal_clearance=proximal,full_contact_forearm_clearance=forearm,axial_withdrawal_checked=bool(withdrawal))

def key_chain(control,body_position,body_rotation,branch_hints=None,holder_joints=None):
 # Only free-space alignment may select a new redundant branch. Every branch
 # must pass the original native collision, margin and full contact-chain gates.
 from interarm_geometry import palm_turn_clearance
 palms=palm_turn_clearance(control,body_position,body_rotation)
 control.report.setdefault('palm_turn_geometry_previews',[]).append(palms)
 if not palms['passed']:return dict(passed=False,error='Held-grasp palm geometry blocks insertion/full turn',palm_clearance=palms)
 result=_key_chain(control,body_position,body_rotation,branch_hints,holder_joints)
 if result['passed']:return result
 from key_control import padlock_insertion_goal,quat
 side=control.assignment['key'];robot=control.robots[side];planner=control.rm.planner[robot.robot_name]
 current=control.rm.get_joint(robot)[0].copy();home=control.home[side];rp,rr=control.relative(side,'key')
 position,rotation=padlock_insertion_goal(body_position,quat(body_rotation),control.key_bbox,target_depth_m=control.recipe['far_alignment_depth_m']);hr=rotation@rr.T;hp=position-hr@rp
 failures=[dict(seed='nominal',result=result)];seen=[]
 for name,seed in [('home',home),('home_blend_0.25',.25*current+.75*home),('home_blend_0.5',.5*current+.5*home),('home_blend_0.75',.75*current+.25*home)]:
  began=time.perf_counter();ik=planner.solve_ik_to_joint(seed,np.r_[hp,quat(hr)].tolist(),robot.entity_origin_pose);control.add_time('planner_ik_s',time.perf_counter()-began)
  if ik['status']!='Success':failures.append(dict(seed=name,ik_status=ik['status']));continue
  goal=np.asarray(ik['joint_value'])
  if any(np.max(np.abs(goal-previous))<.03 for previous in seen):continue
  seen.append(goal.copy());alternate=_key_chain(control,body_position,body_rotation,{'key_align_far':goal.tolist()},holder_joints)
  if alternate['passed']:
   alternate['free_alignment_branch_seed']=name;alternate['failed_branch_attempts']=failures;return alternate
  failures.append(dict(seed=name,result=alternate))
 result=dict(result,free_alignment_branch_attempts=failures)
 return result

def present(control):
 from key_control import quat
 side=control.assignment['slot'];robot=control.robots[side];body_position,body_rotation=control.pose('slot');key_position,_=control.pose('key');rp,rr=control.relative(side,'slot');rows=[];selected=None
 positions=[np.array([0.,-.02,1.10]),np.array([-control.workspace_sign*.08,.02,1.10]),np.array([control.workspace_sign*.04,.02,1.12])]
 preferred=control.recipe.get('side_operation_presentation_by_source',{}).get(control.source_case)
 if preferred:positions=[np.array(preferred['position'])]+[p for p in positions if not np.allclose(p,preferred['position'])]
 rotations=([('qualified_source',np.array(preferred['rotation']))] if preferred else [])+[('measured',body_rotation.copy()),('upright',control.operation_lock_rotation())]
 for degrees in [-45.,45.,-60.,60.,-75.,75.,-90.,90.,-30.,30.]:
  candidate=body_rotation@Rotation.from_euler('x',degrees,degrees=True).as_matrix();normal=-candidate[:,1];desired=key_position-positions[0]
  if np.linalg.norm(normal[:2])>.05:
   yaw=math.atan2(desired[1],desired[0])-math.atan2(normal[1],normal[0]);candidate=Rotation.from_euler('z',yaw).as_matrix()@candidate
  rotations.append(('body_tilt_'+str(degrees),candidate))
 if 'side_grasp_readiness' in control.report:
  originals=list(rotations)
  rotations += [(name+'_world_yaw_'+str(yaw),Rotation.from_euler('z',yaw,degrees=True).as_matrix()@rotation) for yaw in [15.,-15.,30.,-30.,45.,-45.] for name,rotation in originals if predicted_shackle_travel(control,rotation)>=control.state.report()['thresholds']['shackle_open_m']+.001]
 if 'side_grasp_readiness' not in control.report:
  # Upright/inverted sources retain their established body orientation class;
  # preview full rotation at finite operating positions/yaws before insertion.
  positions=[body_position.copy(),np.array([-control.workspace_sign*.10,.05,1.02])]+positions
  yaws=[0.,15.,-15.,30.,-30.,45.,-45.]
  base=control.operation_lock_rotation();rotations=[('attained_yaw_'+str(yaw),Rotation.from_euler('z',yaw,degrees=True).as_matrix()@body_rotation) for yaw in yaws]+[('upright_yaw_'+str(yaw),Rotation.from_euler('z',yaw,degrees=True).as_matrix()@base) for yaw in yaws]
  if preferred:
   positions=[np.array(preferred['position'])]+[p for p in positions if not np.allclose(p,preferred['position'])]
   rotations=[('qualified_source',np.array(preferred['rotation']))]+rotations
 for position in positions:
  for name,rotation in rotations:
   expected=predicted_shackle_travel(control,rotation);row=dict(position=position.tolist(),name=name,rotation=rotation.tolist(),predicted_shackle_open_m=expected);rows.append(row)
   if expected<control.state.report()['thresholds']['shackle_open_m']+.001:row['holder_status']='Rejected gravity-limited opening margin';continue
   hr=rotation@rr.T;hp=position-hr@rp;path=control.plan(side,hp,hr);row['holder_status']=path['status']
   if path['status']!='Success':continue
   from interarm_geometry import sweep
   row['holder_interarm_clearance']=sweep(control,side,path)
   if not row['holder_interarm_clearance']['passed']:continue
   pairs=control.recipe.get('diagnosed_self_pairs_by_source',{}).get(control.source_case,{}).get(side,[])
   if pairs:
    from diagnosed_self_pair_screen import screen
    row['holder_diagnosed_self_pair_clearance']=screen(control,side,dict(status='Success',position=np.vstack([control.rm.get_joint(robot)[0],np.asarray(path['position'])])),pairs)
    if not row['holder_diagnosed_self_pair_clearance']['passed']:continue
   preview=key_chain(control,position,rotation,branch_hints=preferred.get('key_branch_hints',{}) if preferred and name=='qualified_source' else None,holder_joints=np.asarray(path['position'])[-1]);row['key_preview']=preview
   if not preview['passed']:continue
   if selected is None or preview['minimum_joint_limit_margin_rad']>selected[-1]['key_preview']['minimum_joint_limit_margin_rad']:selected=(position,rotation,hp,hr,path,row)
   if preview['minimum_joint_limit_margin_rad']>=.04:break
  if selected and selected[-1]['key_preview']['minimum_joint_limit_margin_rad']>=.04:break
 control.report['side_presentation_search']=dict(candidates=rows,selected=None if selected is None else selected[-1])
 if selected is None:raise RuntimeError('Finite measured side presentation/full key turn preview exhausted')
 position,rotation,hp,hr,path,row=selected
 control.move(side,hp,hr,'position_lock_for_insertion',tcp=False,duration=1.5,planned_path=path)
 control.prepare_operation_grasps()
 refinements=[];preview=None
 for attempt in range(3):
  actual_position,actual_rotation=control.pose('slot');opening=predicted_shackle_travel(control,actual_rotation);control.report['attained_predicted_shackle_open_m']=opening
  preview=key_chain(control,actual_position,actual_rotation,branch_hints=row['key_preview']['key_branch_hints'])
  if not preview['passed']:
   alternate=key_chain(control,actual_position,actual_rotation)
   if alternate['passed']:preview=alternate
  if preview['passed'] and opening>=control.state.report()['thresholds']['shackle_open_m']+.0005:break
  if attempt==2:break
  position_error=float(np.linalg.norm(actual_position-position));angle_error=float(np.degrees(Rotation.from_matrix(actual_rotation@rotation.T).magnitude()))
  if position_error>.05 or angle_error>35.:break
  rp,rr=control.relative(side,'slot');refined_rotation=rotation@rr.T;refined_position=position-refined_rotation@rp;refined_path=control.plan(side,refined_position,refined_rotation)
  if refined_path['status']!='Success':break
  refinements.append(dict(attempt=attempt+1,before_position_error_m=position_error,before_angle_error_deg=angle_error,reason=preview,native_collision_checked=True))
  control.move(side,refined_position,refined_rotation,'position_lock_for_insertion_attained_refine',tcp=False,duration=.6,planned_path=refined_path);control.prepare_operation_grasps()
 control.report['attained_presentation_refinements']=refinements;control.report['attained_side_presentation_preview']=preview
 if not preview['passed']:raise RuntimeError('Attained side presentation needs a new key branch: '+str(preview))
 if control.report['attained_predicted_shackle_open_m']<control.state.report()['thresholds']['shackle_open_m']+.0005:raise RuntimeError('Attained presentation gravity margin insufficient for actual18mm opening')
 control.side_key_branch_hints=preview['key_branch_hints']
