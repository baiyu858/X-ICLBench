"""Franka geometry adapted from custom_env/skills_lib.py, for thin tokens."""
import numpy as np


def world_bbox(vertices, scale, position, quaternion):
    points = np.asarray(vertices, dtype=float) * np.asarray(scale, dtype=float)
    w, x, y, z = np.asarray(quaternion, dtype=float) / np.linalg.norm(quaternion)
    rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                         [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                         [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    world = points @ rotation.T + np.asarray(position)
    return world.min(0), world.max(0)


def grasp_center(low, high, table_z, tcp_offset, fingertip_offset, depth=0., clearance=.001):
    center = (np.asarray(low) + np.asarray(high)) / 2
    center[2] = max(center[2]-depth, table_z+fingertip_offset-tcp_offset+clearance)
    return center


def release_tcp(token_position, token_low_z, hand_position, destination_xy,
                support_z, tcp_offset, clearance=.01):
    """Keep the measured hand/object offset; place the token bottom above support."""
    token_position = np.asarray(token_position)
    desired_origin = np.r_[destination_xy, support_z+(token_position[2]-token_low_z)+clearance]
    hand = desired_origin + np.asarray(hand_position)-token_position
    hand[2] -= tcp_offset
    return hand
