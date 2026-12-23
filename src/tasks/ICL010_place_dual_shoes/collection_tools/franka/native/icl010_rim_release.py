"""Derive a rim-clear release pose from the unchanged cuRobo gripper sphere model."""
import math
import numpy as np
import transforms3d as t3d
from icl010_collision_audit import forward_kinematics

def rim_safe_release(tcp_target,yaw,robot,box,table_top,kinematics,clearance_m=.008):
 q=dict(zip(robot['arm_joint_names'],robot['rest_joints']))
 q.update({n:robot['gripper_open_m'] for n in robot['finger_joint_names']})
 fk=forward_kinematics(kinematics,q);hand_inv=np.linalg.inv(fk[robot['tcp_parent_link']]);R=t3d.euler.euler2mat(math.pi,0,float(yaw));tcp=np.array(tcp_target,dtype=float);hp=tcp-R[:,2]*robot['tcp_offset_m'];mins=[]
 for link in [robot['tcp_parent_link'],*['panda_leftfinger','panda_rightfinger']]:
  for sphere in kinematics['collision_spheres'][link]:
   local=hand_inv@fk[link]@np.r_[sphere['center'],1.];mins.append(float(hp[2]+(R@local[:3])[2]-sphere['radius']))
 rim=float(table_top+box['floor_thickness_m']+box['wall_height_m']);minimum=min(mins);extra=max(0.,rim+clearance_m-minimum);result=tcp+[0,0,extra]
 return result,{'strategy':'keep open-gripper hand/finger sphere model above rim; gravity settle after release','rim_top_z_m':rim,'minimum_gripper_sphere_z_before_m':minimum,'minimum_gripper_sphere_z_at_release_m':minimum+extra,'rim_clearance_m':clearance_m,'additional_release_height_m':extra,'release_tcp_world_m':result.tolist(),'box_dimensions_unchanged':True}
