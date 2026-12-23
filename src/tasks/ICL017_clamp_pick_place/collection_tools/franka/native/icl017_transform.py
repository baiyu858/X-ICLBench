"""Measured grasp offset for transfer without a required object orientation."""
import numpy as np
import transforms3d as t3d

def placement_target(position,quaternion,hand_position,hand_quaternion,target_position,target_yaw,tcp_offset,table_top):
    rotation=t3d.quaternions.quat2mat(hand_quaternion)
    tcp=np.asarray(hand_position)+rotation[:,2]*tcp_offset
    goal=tcp+np.asarray(target_position)-np.asarray(position)
    yaw=float(t3d.euler.mat2euler(rotation)[2])
    return goal,yaw,{'measured_object_to_tcp_world_m':(np.asarray(position)-tcp).tolist(),'method':'translate_measured_grasp_offset_preserve_hand_yaw'}
