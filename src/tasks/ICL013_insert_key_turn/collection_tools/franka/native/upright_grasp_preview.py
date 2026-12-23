"""Bounded native upright-grasp solver search before physical calibration."""
import json,time,math
import numpy as np
from scipy.spatial.transform import Rotation

def prepare(control):
 from key_control import topdown,quat
 c=control;assert not c.capture
 began=time.monotonic();before=int(c.env.sim.sim.current_time_step_index)
 side=c.assignment['slot'];robot=c.robots[side];planner=c.rm.planner[robot.robot_name]
 start=c.rm.get_joint(robot)[0].copy();art=c.rm.robot_key[c.rm.robot_list.index(robot)]
 limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,robot.arm_joint_indices,:]
 position,rotation=c.pose('slot');assert rotation[2,2]>.95
 policy=c.recipe.get('slot_grasp_by_source',{}).get(c.source_case,{})
 offset=np.asarray(policy.get('offset_local_m',c.recipe['slot_grip_offset_local_m']))
 grasp=position+rotation@offset
 preferred=float(policy.get('wrist_back_tilt_deg',c.recipe.get('upright_lock_wrist_back_tilt_deg',c.recipe['lock_wrist_back_tilt_deg'])))
 sign=-1. if preferred<0 else 1.
 nominal=list(dict.fromkeys([preferred,sign*25.,sign*30.,sign*35.]))
 expanded=[sign*x for x in [40.,45.,50.] if sign*x not in nominal]
 hints=c.recipe.get('grasp_joint_seed_by_source',{}).get(c.source_case,{}).get('slot',{})
 rows=[];valid=[]
 for angle_group in [nominal,expanded]:
  for angle in angle_group:
   for branch in [1.,-1.]:
    tool=topdown(rotation[:,1]*branch);tool=Rotation.from_rotvec(-math.radians(angle)*tool[:,1]).as_matrix()@tool
    seeds=[]
    if str(branch) in hints:seeds.append(('existing_source_hint',np.asarray(hints[str(branch)])))
    seeds.append(('current',start))
    for direction in [1.,-1.]:seeds.append(('bounded_'+str(direction),np.clip(start+direction*np.array([.5,0.,-.5,0.,.4,0.,.3]),limits[:,0]+.05,limits[:,1]-.05)))
    for seed_name,seed in seeds:
     predicted=start.copy();steps=[];minimum=10.;cost=0.;hint=None
     for height in [.09,.072,.054,.036,.018,0.,.025,.19]:
      target=grasp+np.array([0.,0.,height])-tool@np.array([0.,0.,c.r['tcp_offset_m']])
      ik=planner.solve_ik_to_joint(seed if height==.09 else predicted,np.r_[target,quat(tool)].tolist(),robot.entity_origin_pose)
      item=dict(height_m=height,ik_status=ik['status']);steps.append(item)
      if ik['status']!='Success':break
      joint=np.asarray(ik['joint_value']);item['joint_jump_rad']=float(np.max(np.abs(joint-predicted)))
      if height not in [.09,.19] and item['joint_jump_rad']>=.30:break
      path=planner.plan_joint(predicted,joint);item['path_status']=path['status']
      if path['status']!='Success':break
      points=np.vstack([predicted,np.asarray(path['position'])]);margin=float(np.minimum(points-limits[:,0],limits[:,1]-points).min());minimum=min(minimum,margin);item['joint_margin_rad']=margin
      if margin<.02:break
      item['path_excursion_rad']=float(np.max(np.abs(points-predicted)))
      if height not in [.09,.19] and item['path_excursion_rad']>.35:break
      cost+=float(np.max(np.abs(np.diff(points,axis=0)),axis=1).sum());predicted=points[-1].copy();item['passed']=True
      if height==.09:hint=predicted.tolist()
     good=len(steps)==8 and all(item.get('passed',False) for item in steps)
     row=dict(wrist_deg=angle,branch=branch,seed=seed_name,passed=good,minimum_margin_rad=minimum,cost_rad=cost,approach_joint_hint=hint,steps=steps);rows.append(row)
     if good:valid.append(row)
  if valid:break
 assert int(c.env.sim.sim.current_time_step_index)==before,'Planning preview advanced physics'
 selected=max(valid,key=lambda row:(row['minimum_margin_rad'],-row['cost_rad'])) if valid else None
 proof=dict(source=c.source_case,status='passed' if selected else 'no_complete_chain',planning_only=True,physics_executed=False,initial_source_poses_unchanged=True,wall_s=time.monotonic()-began,selected=selected,rows=rows)
 (c.TASK/'reports'/('upright_grasp_preview_'+c.source_case.replace('/','_')+'.json')).write_text(json.dumps(proof,indent=2))
 if selected:
  path=c.TASK/'configs/motion_recipe.json';recipe=json.loads(path.read_text())
  recipe.setdefault('slot_grasp_by_source',{}).setdefault(c.source_case,{})['wrist_back_tilt_deg']=selected['wrist_deg']
  recipe.setdefault('grasp_branch_by_source',{}).setdefault(c.source_case,{})['slot']=selected['branch']
  recipe.setdefault('grasp_joint_seed_by_source',{}).setdefault(c.source_case,{}).setdefault('slot',{})[str(selected['branch'])]=selected['approach_joint_hint']
  temp=path.with_suffix('.tmp');temp.write_text(json.dumps(recipe,indent=2));temp.replace(path);c.recipe=recipe
 return {key:proof[key] for key in ['source','status','planning_only','physics_executed','initial_source_poses_unchanged','wall_s','selected']}
