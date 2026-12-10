"""Geometry and rigid-transform targets for a partially closed T-stem grasp."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
STEM_WIDTH_M = 0.02
OPEN_GRIP_M = 0.044
UNLOAD_M = 0.002

def stem_grasp(position, rotation, gripper, sign=1.0, along=0.015):
    if sign not in (-1.0, 1.0) or not 0.012 <= along <= 0.024:
        raise ValueError('Invalid T stem grasp branch')
    down = np.array([0.0, 0.0, -1.0])
    stem = sign * np.asarray(rotation)[:, 0]
    tool = np.column_stack([down, np.cross(stem, down), stem])
    contact = np.asarray(position) + np.asarray(rotation) @ np.array([along, 0.0, 0.0])
    grip = (STEM_WIDTH_M - gripper.opening(0.0)) / 2 - 0.0006
    if not 0.0 < grip < OPEN_GRIP_M:
        raise ValueError('T stem does not fit the official gripper')
    return dict(contact=contact, rotation=tool, grip=grip, stem_width_m=STEM_WIDTH_M, along=along, sign=sign)

def held_targets(start_p, start_r, goal_p, goal_r, ee_p, ee_r, max_step=0.025):
    """Keep the measured object-to-tool transform while interpolating the object."""
    (start_p, goal_p) = (np.asarray(start_p), np.asarray(goal_p))
    relative_p = ee_r.T @ (start_p - np.asarray(ee_p))
    relative_r = ee_r.T @ start_r
    delta = Rotation.from_matrix(goal_r @ start_r.T).as_rotvec()
    count = max(1, int(np.ceil(np.linalg.norm(goal_p - start_p) / max_step)), int(np.ceil(np.linalg.norm(delta) / np.radians(5))))
    targets = []
    for fraction in np.linspace(1 / count, 1.0, count):
        block_r = Rotation.from_rotvec(delta * fraction).as_matrix() @ start_r
        block_p = start_p + (goal_p - start_p) * fraction
        tool_r = block_r @ relative_r.T
        targets.append((block_p - tool_r @ relative_p, tool_r))
    return targets
