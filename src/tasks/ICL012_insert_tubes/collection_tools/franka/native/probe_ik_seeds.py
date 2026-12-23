from env.planner_manager.curobo_planner import calculate_target_pose
from scipy.spatial.transform import Rotation
import numpy as np,json
s='left';planner=c.rm.planner[c.robots[s].robot_name];p,R=c.hand(s);q=Rotation.from_matrix(R).as_quat();target=calculate_target_pose(c.robots[s].entity_origin_pose,planner.robot_origin_pose,list(p)+[q[3],*q[:3]])
pp,qq=planner._trans_from_world_to_base(np.asarray(planner.robot_origin_pose,dtype=np.float32),np.asarray(target,dtype=np.float32));pp+=planner.frame_bias
current=c.rm.get_joint(c.robots[s])[0];res=planner.ik_solver.solve_pose(goal_tool_poses=planner._build_goal_pose(pp,qq),current_state=planner._build_joint_state(current),return_seeds=32)
print('IK_SEEDS',res.js_solution.position.shape,res.success.shape,res.js_solution.joint_names,flush=True)
positions=res.js_solution.position.detach().cpu().numpy();print('IK_POS',positions.tolist(),res.success.detach().cpu().tolist(),'CURRENT',current.tolist(),flush=True)
