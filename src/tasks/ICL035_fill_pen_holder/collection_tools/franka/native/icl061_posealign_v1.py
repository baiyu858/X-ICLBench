"""Measured object-hand SE(3) control; no simulator or object-state writes."""
import numpy as np
from scipy.spatial.transform import Rotation

def rotation(q):
    return Rotation.from_quat(np.roll(np.asarray(q,dtype=float),-1)).as_matrix()

def quaternion(r):
    return np.roll(Rotation.from_matrix(r).as_quat(),1).tolist()

def hand_goal(object_p,object_r,relative_p,relative_r):
    hand_r=np.asarray(object_r)@np.asarray(relative_r).T
    return np.asarray(object_p)-hand_r@relative_p,hand_r

def pose_errors(p,r,target_p,target_r):
    return dict(position_m=float(np.linalg.norm(p-target_p)),
        xy_m=float(np.linalg.norm(np.asarray(p)[:2]-np.asarray(target_p)[:2])),
        rotation_deg=float(np.rad2deg((Rotation.from_matrix(r)*Rotation.from_matrix(target_r).inv()).magnitude())),
        x_axis_deg=float(np.rad2deg(np.arccos(np.clip(np.dot(r[:,0],target_r[:,0]),-1,1)))),
        y_axis_deg=float(np.rad2deg(np.arccos(np.clip(np.dot(r[:,1],target_r[:,1]),-1,1)))))

def as_array(value):
    if hasattr(value,'detach'):value=value.detach().cpu().numpy()
    return np.asarray(value)

def closest_ik(solver,current,goal):
    p=np.asarray(goal[:3],dtype=np.float32)+np.asarray(solver.frame_bias)
    result=solver.ik_solver.solve_pose(goal_tool_poses=solver._build_goal_pose(p,np.asarray(goal[3:],dtype=np.float32)),
        current_state=solver._build_joint_state(current.tolist()),return_seeds=32)
    raw=as_array(result.js_solution.position);raw=raw.reshape(-1,raw.shape[-1])
    indices=[list(result.js_solution.joint_names).index(n) for n in solver.active_joints_name]
    q=raw[:,indices];valid=as_array(result.success).reshape(-1).astype(bool)&np.isfinite(q).all(axis=1)
    if not valid.any():raise RuntimeError('No collision-free native IK for corrected object pose')
    q=q[valid];chosen=q[np.argmin(np.linalg.norm(q-current,axis=1))]
    if np.max(np.abs(chosen-current))>.22:raise RuntimeError('Pose correction would jump IK branch')
    return chosen
