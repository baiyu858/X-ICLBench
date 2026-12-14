"""T32 nearest-tick recording and measured-link geometry; no Isaac imports."""
import numpy as np
from scipy.spatial.transform import Rotation

def capture_step(frame,dt,fps):
    if frame<0 or dt<=0 or fps<=0 or fps*dt>1:raise ValueError('Invalid capture clock')
    return int(np.floor(frame/fps/dt+.5))

def pose_matrix(pose):
    pose=np.asarray(pose,float)
    if pose.shape!=(7,) or not np.isfinite(pose).all():raise ValueError('Expected XYZ+wxyz')
    result=np.eye(4);result[:3,3]=pose[:3]
    result[:3,:3]=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix()
    return result

def world_tcp(hand_pose,offset):
    hand=pose_matrix(hand_pose)
    return hand[:3,3]+hand[:3,:3]@np.asarray(offset,float)
