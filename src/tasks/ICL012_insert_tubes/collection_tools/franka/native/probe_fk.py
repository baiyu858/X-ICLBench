from curobo._src.robot.kinematics.kinematics import Kinematics
import numpy as np
planner=c.rm.planner[c.robots['right'].robot_name]
model=Kinematics(planner.ik_solver.kinematics.config,compute_jacobian=True)
state=model.compute_kinematics(planner._build_joint_state(c.rm.get_joint(c.robots['right'])[0]))
print('LOCAL_FK',state.tool_poses.position,state.tool_poses.quaternion,state.tool_jacobians.shape,model.get_joint_limits().position,flush=True)
