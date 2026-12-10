"""Execute the exact collision-checked contact paths, with measured tracking gates."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation

def execute_contact_paths(arm, route, paths, execute, push_phase):
    if len(paths) != len(route):
        raise RuntimeError('Missing preflight paths')
    for ((point, rotation, phase), path) in zip(route, paths):
        if np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - path[0])) > 0.05:
            raise RuntimeError(f'{phase}: preflight start no longer matches measured joints')
        execute(arm.follow(path, 0.4 if phase == push_phase else 0.6, phase))
        (p, r) = arm.pose()
        if np.linalg.norm(p - point) > 0.015 or Rotation.from_matrix(rotation @ r.T).magnitude() > np.radians(10):
            raise RuntimeError(f'{phase}: measured preflight tracking error')
