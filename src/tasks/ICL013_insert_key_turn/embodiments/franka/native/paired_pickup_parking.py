def park_holder_for_key_pickup(c):
 import json,time,numpy as np
 from scipy.spatial.transform import Rotation
 from key_control import topdown,quat
 from interarm_geometry import sweep,proximal_arm_sweep,carried_key_sweep,forearm_self_sweep
 assert 'slot' in c.refs and 'key' not in c.refs
 assert c.source_case=='clean/episode067' or c.recipe.get('adaptive_paired_parking_by_source',{}).get(c.source_case,False)
 prefix_contacts=[]
 before=int(c.env.sim.sim.current_time_step_index);began=time.monotonic();side=c.assignment['key'];holder=c.assignment['slot'];robot=c.robots[side];planner=c.rm.planner[robot.robot_name];start=c.rm.get_joint(robot)[0].copy()
 art=c.rm.robot_key[c.rm.robot_list.index(robot)];limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,robot.arm_joint_indices,:]
 p,r=c.pose('key');offset=np.asarray(c.recipe.get('key_grip_offset_by_source',{}).get(c.source_case,c.recipe['key_grip_offset_local_m']));grasp=p+r@offset;bp,br=c.pose('slot');sp,sr=c.relative(holder,'slot');holder_rotation=br@sr.T
 stored=json.loads((c.TASK/'configs/motion_recipe.json').read_text());seeds=[('home',start)]
 for prior in [c.source_case,'clean/episode053','clean/episode056','clean/episode055']:
  for hint in stored.get('grasp_joint_seed_by_source',{}).get(prior,{}).get('key',{}).values():seeds.append((prior,np.asarray(hint)))
 rows=[];parking_rows=[];selected=None
 for park in [[-c.workspace_sign*x,y,1.10] for x,y in [(.34,-.20),(.28,-.20),(.40,-.20),(.34,-.14),(.40,-.14),(.28,-.08)]]:
  hand=np.asarray(park)-holder_rotation@sp;holder_path=c.plan(holder,hand,holder_rotation);parkrow=dict(position=park,native_status=holder_path['status']);parking_rows.append(parkrow)
  if holder_path['status']!='Success':continue
  dense=dict(status='Success',position=np.vstack([c.rm.get_joint(c.robots[holder])[0],np.asarray(holder_path['position'])]));parkrow['checks']=dict(interarm=sweep(c,holder,dense),proximal=proximal_arm_sweep(c,holder,dense),forearm=forearm_self_sweep(c,holder,dense))
  pairs=c.recipe.get('diagnosed_self_pairs_by_source',{}).get(c.source_case,{}).get(holder,[])
  if pairs:
   from diagnosed_self_pair_screen import screen
   parkrow['checks']['diagnosed_self_pairs']=screen(c,holder,dense,pairs)
  if not all(v['passed'] for v in parkrow['checks'].values()):continue
  fixed=np.asarray(holder_path['position'])[-1]
  for yaw in [float(c.recipe.get('key_jaw_yaw_by_source_deg',{}).get(c.source_case,0.))]:
   for branch in [1.,-1.]:
    tool=Rotation.from_euler('z',yaw,degrees=True).as_matrix()@topdown(r[:,1]*branch);relative=(tool.T@(p-grasp)+np.array([0.,0.,c.r['tcp_offset_m']]),tool.T@r)
    for name,seed in seeds:
     row=dict(park_position=park,yaw_deg=yaw,branch=branch,seed=name,steps=[],minimum_margin_rad=10.,passed=False);rows.append(row);predicted=start.copy()
     for height in [.09,.072,.054,.036,.018,0.,.025,.19]:
      target=grasp+np.array([0.,0.,height])-tool@np.array([0.,0.,c.r['tcp_offset_m']]);ik=planner.solve_ik_to_joint(seed if height==.09 else predicted,np.r_[target,quat(tool)].tolist(),robot.entity_origin_pose);item=dict(height_m=height,ik_status=ik['status']);row['steps'].append(item)
      if ik['status']!='Success':break
      goal=np.asarray(ik['joint_value']);item['joint_value']=goal.tolist()
      if height not in [.09,.19] and np.max(np.abs(goal-predicted))>=.30:break
      path=planner.plan_joint(predicted,goal);item['native_status']=path['status']
      if path['status']!='Success':break
      points=np.vstack([predicted,np.asarray(path['position'])]);margin=float(np.minimum(points-limits[:,0],limits[:,1]-points).min());row['minimum_margin_rad']=min(row['minimum_margin_rad'],margin);item['margin_rad']=margin
      if margin<.02 or height not in [.09,.19] and np.max(np.abs(points-predicted))>.35:break
      dense=dict(status='Success',position=points);checks=dict(interarm=sweep(c,side,dense,other_joints=fixed),proximal=proximal_arm_sweep(c,side,dense,other_joints=fixed),forearm=forearm_self_sweep(c,side,dense))
      if height in [.025,.19]:checks['carried_key']=carried_key_sweep(c,side,dense,other_joints=fixed,relative_pose=relative)
      item['checks']=checks
      if not all(v['passed'] for v in checks.values()):break
      predicted=points[-1];item['passed']=True
     row['passed']=len(row['steps'])==8 and all(x.get('passed',False) for x in row['steps'])
     if row['passed']:selected=row;break
    if selected:break
   if selected:break
  if selected:
   chosen_holder_path=holder_path;chosen_holder_goal=hand.copy();chosen_holder_rotation=holder_rotation.copy();break
 assert before==int(c.env.sim.sim.current_time_step_index)
 proof=dict(source=c.source_case,planning_only_before_execution=True,parking_rows=parking_rows,rows=rows,selected=selected,wall_s=time.monotonic()-began,maximum_parking_candidates=6)
 c.report.setdefault('paired_pickup_parking_searches',[]).append(proof)
 if selected is None:raise RuntimeError('No bounded paired holder-parking and complete key-pickup route')
 c.recipe.setdefault('grasp_branch_by_source',{}).setdefault(c.source_case,{})['key']=selected['branch']
 c.recipe.setdefault('grasp_joint_seed_by_source',{}).setdefault(c.source_case,{}).setdefault('key',{})[str(selected['branch'])]=selected['steps'][0]['joint_value']
 c.recipe.setdefault('pickup_lift_joint_seed_by_source',{}).setdefault(c.source_case,{})['key']=selected['steps'][-1]['joint_value']
 c.move(holder,chosen_holder_goal,chosen_holder_rotation,'park_lock_clearance',tcp=False,duration=1.,planned_path=chosen_holder_path)
 proof['executed_parking']=True
 proof['attained_lock_position_m']=c.pose('slot')[0].tolist()
