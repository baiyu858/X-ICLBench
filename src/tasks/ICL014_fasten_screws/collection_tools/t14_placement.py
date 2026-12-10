"""Measured nut seating targets using the same bbox contract as official reward."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
from t14_tightening import TARGET_DEPTH_M
PREFERRED_GRASP_YAW_DEG = 90
SEAT_STEP_M = 0.002
MAX_GRASP_SLIP_M = 0.006
X5_FINGER_INNER_GAP_AT_ZERO_M = 0.0008
X5_FINGER_TIP_OVERHANG_M = 0.00657
PRESS_CONTACT_OVERLAP_M = 0.001

def grasp_priority(yaw):
    """Prefer the final pinch direction shared by the two successful pairs."""
    return 0 if abs((float(yaw) - PREFERRED_GRASP_YAW_DEG + 180) % 360 - 180) < 1e-06 else 1

def world_vertices(pose, vertices):
    r = Rotation.from_quat(np.roll(pose['quaternion_wxyz'], -1)).as_matrix()
    return np.asarray(vertices, float) @ r.T + np.asarray(pose['position_m'], float)

def projected_width(pose, vertices, axis):
    """Return the object's oriented bounding width along a world-space axis."""
    direction = np.asarray(axis, float)
    norm = float(np.linalg.norm(direction))
    if not np.isfinite(norm) or norm < 1e-09:
        raise ValueError('Projection axis must be finite and nonzero')
    projection = world_vertices(pose, vertices) @ (direction / norm)
    return float(np.ptp(projection))

def press_gripper_joint(width_m, overlap_m=PRESS_CONTACT_OVERLAP_M):
    """Set X5 jaw joints so the fingertips overlap the nut rim slightly."""
    (width_m, overlap_m) = (float(width_m), float(overlap_m))
    if not np.isfinite([width_m, overlap_m]).all() or width_m <= 0 or overlap_m < 0:
        raise ValueError('Nut width must be positive and overlap must be nonnegative')
    return float(np.clip((width_m - overlap_m - X5_FINGER_INNER_GAP_AT_ZERO_M) / 2.0, 0.0, 0.044))

def vertical_press_rotation(rotation):
    """Keep both finger tips level even when grasp alignment tilted the tool."""
    down = np.array([0.0, 0.0, -1.0])
    jaw = np.asarray(rotation, float)[:, 1].copy()
    jaw[2] = 0.0
    if np.linalg.norm(jaw) < 1e-06:
        raise ValueError('Cannot choose horizontal press jaw direction')
    jaw /= np.linalg.norm(jaw)
    return np.column_stack((down, jaw, np.cross(down, jaw)))

def world_rotation_delta(current, previous):
    return Rotation.from_matrix(np.asarray(current) @ np.asarray(previous).T).as_rotvec()

def seating_target(nut_pose, bolt_pose, nut_vertices, bolt_vertices):
    top = float(world_vertices(bolt_pose, bolt_vertices)[:, 2].max())
    r = Rotation.from_quat(np.roll(nut_pose['quaternion_wxyz'], -1)).as_matrix()
    local_bottom = float((np.asarray(nut_vertices) @ r.T)[:, 2].min())
    target = np.asarray(bolt_pose['position_m'], float).copy()
    target[2] = top - TARGET_DEPTH_M - local_bottom
    return target

def seating_metrics(nut_pose, bolt_pose, nut_vertices, bolt_vertices):
    top = float(world_vertices(bolt_pose, bolt_vertices)[:, 2].max())
    bottom = float(world_vertices(nut_pose, nut_vertices)[:, 2].min())
    depth = top - bottom
    xy = float(np.linalg.norm(np.asarray(nut_pose['position_m'])[:2] - np.asarray(bolt_pose['position_m'])[:2]))
    r = Rotation.from_quat(np.roll(nut_pose['quaternion_wxyz'], -1)).as_matrix()
    angle = float(np.degrees(np.arccos(np.clip(r[2, 2], -1.0, 1.0))))
    finite = np.isfinite([depth, xy, angle]).all()
    return {'depth_m': depth, 'depth_threshold_m': TARGET_DEPTH_M, 'xy_error_m': xy, 'axis_error_deg': angle, 'passed': bool(finite and depth >= TARGET_DEPTH_M and (xy < 0.001) and (angle < 10.0))}
