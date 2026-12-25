"""Place the measured held shoe center using the hand orientation actually executed."""
from itertools import product
import math
import numpy as np
import transforms3d as t3d

def placement_target(shoe_position,shoe_quaternion,hand_position,hand_quaternion,
                     target_position,target_yaw,tcp_offset,table_top):
    hand_rot=t3d.quaternions.quat2mat(hand_quaternion)
    shoe_rot=t3d.quaternions.quat2mat(shoe_quaternion)
    local=hand_rot.T@(np.asarray(shoe_position)-hand_position)
    relative=hand_rot.T@shoe_rot
    desired=t3d.euler.euler2mat(0,0,target_yaw)@relative.T
    yaw=float(t3d.euler.mat2euler(desired)[2])
    # The motion API commands roll=pi, pitch=0, yaw=yaw, not `desired`.
    commanded=t3d.euler.euler2mat(math.pi,0,yaw)
    predicted_shoe_rot=commanded@relative
    corners=np.array(list(product([-.13,.13],[-.050537,.050537],[0.,.133633])))
    min_z=float((corners@predicted_shoe_rot.T)[:,2].min())
    # run_icl010 adds 12mm before release. Keep the whole tilted shoe above the table.
    release_extra=max(0.,float(table_top)+.005-(float(target_position[2])+.012+min_z))
    center=np.asarray(target_position,dtype=float)+[0.,0.,release_extra]
    hand_target=center-commanded@local
    tcp_target=hand_target+commanded[:,2]*float(tcp_offset)
    diagnostic={'shoe_in_hand_m':local.tolist(),'shoe_in_hand_rotation':relative.tolist(),
                'commanded_hand_rotation':commanded.tolist(),'predicted_shoe_rotation':predicted_shoe_rot.tolist(),
                'shoe_min_relative_z_m':min_z,'release_extra_height_m':release_extra,
                'center_error_from_old_orientation_formula_m':float(np.linalg.norm((commanded-desired)@local))}
    return tcp_target,yaw,diagnostic
