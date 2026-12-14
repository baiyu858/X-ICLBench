"""Finite native side-grasp preview; solver hints only, no physics or scene edits."""
import json,time,math
import numpy as np
from scipy.spatial.transform import Rotation

def prepare(control):
 from key_control import quat
 task=control.TASK;source=control.source_case
 existing=control.recipe.get('grasp_joint_seed_by_source',{}).get(source,{}).get('slot',{})
 if any(name.startswith('side:') for name in existing):
  return dict(status='existing_source_hint_retained',physics_executed=False)
 began=time.monotonic();before=int(control.env.sim.sim.current_time_step_index)
 policy=control.recipe['side_lock_grasp_policy'];side=control.assignment['slot'];robot=control.robots[side];planner=control.rm.planner[robot.robot_name]
 start=control.rm.get_joint(robot)[0].copy();art=control.rm.robot_key[control.rm.robot_list.index(robot)];limits=art.root_physx_view.get_dof_limits().detach().cpu().numpy()[0,robot.arm_joint_indices,:]
 position,rotation=control.pose('slot');up=1. if rotation[2,1]>=0 else -1.
 base=np.asarray(control.recipe.get('slot_grasp_by_source',{}).get(source,{}).get('offset_local_m',policy['offset_local_m']),dtype=float)
 required=control.recipe.get('grasp_branch_by_source',{}).get(source,{}).get('slot')
 seeds=[('current',start)]
 for sign in [1.,-1.]:
  seeds.append(('bounded_perturb_'+str(sign),np.clip(start+sign*np.array([.5,0.,-.5,0.,.4,0.,.3]),limits[:,0]+.05,limits[:,1]-.05)))
 rows=[];passed=[]
 for approach_sign in policy.get('approach_signs',[1.,-1.]):
  offset=base.copy();offset[0]*=approach_sign;offset[1]*=up;grasp=position+rotation@offset
  for branch in ([required] if required is not None else [1.,-1.]):
   axis=-approach_sign*rotation[:,0];tool=np.column_stack([np.cross(rotation[:,2]*branch,axis),rotation[:,2]*branch,axis]);tool=Rotation.from_rotvec(math.radians(policy['slope_deg'])*approach_sign*up*rotation[:,2]).as_matrix()@tool
   for name,seed in seeds:
    predicted=start.copy();steps=[];minimum=10.;cost=0.;hint=None
    for distance in [.09,.072,.054,.036,.018,0.,.025,.19]:
     target=grasp+(np.array([0.,0.,distance]) if distance in [.025,.19] else -tool[:,2]*distance)-tool@np.array([0.,0.,control.r['tcp_offset_m']])
     ik=planner.solve_ik_to_joint(seed if distance==.09 else predicted,np.r_[target,quat(tool)].tolist(),robot.entity_origin_pose);item=dict(distance_m=distance,ik_status=ik['status']);steps.append(item)
     if ik['status']!='Success':break
     joint=np.asarray(ik['joint_value']);jump=float(np.max(np.abs(joint-predicted)));item['joint_jump_rad']=jump
     if distance not in [.09,.19] and jump>=policy['grasp_native_joint_step_limit_rad']:break
     path=planner.plan_joint(predicted,joint);item['path_status']=path['status']
     if path['status']!='Success':break
     points=np.vstack([predicted,np.asarray(path['position'])]);margin=float(np.minimum(points-limits[:,0],limits[:,1]-points).min());item['joint_limit_margin_rad']=margin;minimum=min(minimum,margin)
     if margin<policy['minimum_joint_limit_margin_rad']:break
     excursion=float(np.max(np.abs(points-predicted)));item['path_excursion_rad']=excursion
     if distance not in [.09,.19] and excursion>policy['grasp_native_path_excursion_limit_rad']:break
     cost+=float(np.max(np.abs(np.diff(points,axis=0)),axis=1).sum());predicted=points[-1].copy();item['passed']=True
     if distance==.09:hint=predicted.tolist()
    good=len(steps)==8 and all(item.get('passed',False) for item in steps)
    row=dict(approach_sign=float(approach_sign),branch=float(branch),seed=name,passed=good,minimum_margin_rad=minimum,cost_rad=cost,approach_joint_hint=hint,steps=steps);rows.append(row)
    if good:passed.append(row)
 assert int(control.env.sim.sim.current_time_step_index)==before,'Planning preview advanced physics'
 chosen=max(passed,key=lambda row:(row['minimum_margin_rad'],-row['cost_rad'])) if passed else None
 proof=dict(source=source,status='passed' if chosen else 'no_complete_chain',planning_only=True,physics_executed=False,source_poses_unchanged=True,wall_s=time.monotonic()-began,chosen=chosen,rows=rows)
 (task/'reports'/('side_grasp_preview_'+source.replace('/','_')+'.json')).write_text(json.dumps(proof,indent=2))
 if chosen:
  path=task/'configs/motion_recipe.json';recipe=json.loads(path.read_text());branch_key='side:'+str(chosen['approach_sign'])+':'+str(chosen['branch'])
  recipe.setdefault('grasp_joint_seed_by_source',{}).setdefault(source,{}).setdefault('slot',{})[branch_key]=chosen['approach_joint_hint']
  recipe.setdefault('grasp_branch_by_source',{}).setdefault(source,{})['slot']=chosen['branch']
  temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(recipe,indent=2));temporary.replace(path);control.recipe=recipe
 return {key:proof[key] for key in ['status','planning_only','physics_executed','source_poses_unchanged','wall_s','chosen']}
