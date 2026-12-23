"""Task-local vertical Cartesian descent; no shared hardware or planner edits."""
import numpy as np

def rotation(q):
    w,x,y,z=np.asarray(q,dtype=float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def pose_quality(positions,quaternions,target_xy,target_quaternion):
    xy=np.linalg.norm(np.asarray(positions)[:,:2]-target_xy,axis=1)
    q=np.asarray(quaternions);q=q/np.linalg.norm(q,axis=1,keepdims=True);t=np.asarray(target_quaternion)/np.linalg.norm(target_quaternion)
    angular=2*np.arccos(np.clip(np.abs(q@t),0,1))
    return {'max_xy_error_m':float(xy.max()),'max_orientation_error_deg':float(np.degrees(angular).max()),'max_upward_step_m':float(max(0,np.diff(np.asarray(positions)[:,2]).max(initial=0)))}

def plan_vertical_descent(planner,start,goal,base,tcp_offset):
    from curobo.types import ToolPoseCriteria,JointState
    import torch
    motion=planner.motion_planner
    default={f:ToolPoseCriteria(device_cfg=planner.device_cfg) for f in motion.tool_frames}
    criteria=dict(default);criteria[planner.ee_link]=ToolPoseCriteria(
        terminal_pose_axes_weight_factor=[1,1,1,1,1,1],
        non_terminal_pose_axes_weight_factor=[1,1,0,1,1,1],
        project_distance_to_goal=False,device_cfg=planner.device_cfg)
    old_graph=planner.use_graph_planner
    try:
        motion.update_tool_pose_criteria(criteria);planner.use_graph_planner=False
        path=planner.plan_path(start,goal,base)
    finally:
        motion.update_tool_pose_criteria(default);planner.use_graph_planner=old_graph
    if path['status']!='Success':return path
    points=np.asarray(path['position']);full=np.stack([planner._build_cspace_joint_values(q) for q in points])
    js=JointState.from_position(torch.as_tensor(full,dtype=torch.float32,device=planner.device_cfg.device),joint_names=planner.cspace_joint_names)
    poses=motion.compute_kinematics(js).tool_poses.to_dict()[planner.ee_link]
    pos=poses.position.detach().cpu().numpy().reshape(-1,3);quat=poses.quaternion.detach().cpu().numpy().reshape(-1,4)
    from scipy.spatial.transform import Rotation
    br=rotation(base[3:]);world_rot=np.einsum('ij,njk->nik',br,np.stack([rotation(q) for q in quat]))
    tcp=(pos-np.asarray(planner.frame_bias))@br.T+np.asarray(base[:3])+world_rot[:,:,2]*tcp_offset
    world_q=Rotation.from_matrix(world_rot).as_quat()[:,[3,0,1,2]]
    metrics=pose_quality(tcp,world_q,np.asarray(goal[:2]),goal[3:]);metrics['samples']=len(points);metrics['max_z_step_m']=float(np.max(np.abs(np.diff(tcp[:,2])),initial=0))
    path['vertical_validation']=metrics
    if metrics['max_xy_error_m']>.0015 or metrics['max_orientation_error_deg']>1.5 or metrics['max_upward_step_m']>.0005:
        path['status']='Rejected_nonvertical_path';path['diagnostics']=metrics
    return path
