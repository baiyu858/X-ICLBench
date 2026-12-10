"""Physical screening of an explicitly supplied task scene."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from .manipulation_geometry import hammer_collision_vertices
def _geometry_ok(layout):
    from itertools import product
    polygons = []
    for name in ('hammer', 'block'):
        obj = layout[name]
        rotation = Rotation.from_quat(np.roll(obj['orientation_wxyz'], -1)).as_matrix() if 'orientation_wxyz' in obj else Rotation.from_euler('z', obj['yaw_deg'], degrees=True).as_matrix()
        vertices = hammer_collision_vertices() if name == 'hammer' else np.array(list(product(*[(-x / 2, x / 2) for x in obj['extents_m']])))
        xy = (vertices @ rotation.T)[:, :2] + obj['initial_xy']
        if np.any(xy.min(0) < [-0.65, -0.55]) or np.any(xy.max(0) > [0.65, 0.45]):
            return False
        polygons.append(xy[ConvexHull(xy).vertices])
    for polygon in polygons:
        for edge in np.roll(polygon, -1, axis=0) - polygon:
            axis = np.array([-edge[1], edge[0]])
            axis /= np.linalg.norm(axis)
            (a, b) = [p @ axis for p in polygons]
            if max(b.min() - a.max(), a.min() - b.max()) >= 0.005:
                return True
    return False

def screen_fixed_layout(layout, screen):
    """Vary the arm and swing heading while preserving the object poses."""
    failures = []
    preferred = layout['manipulation']['arm_index']
    base_lift = layout['manipulation']['lift_height_m']
    base_flip = layout['manipulation'].get('top_grasp_flip', False)
    for lift in dict.fromkeys((base_lift, min(base_lift, 0.14), min(base_lift, 0.1))):
        for flip in (base_flip, not base_flip):
            blocked_arms = set()
            for offset in (0.0, -30.0, 30.0, -60.0, 60.0, 180.0):
                for arm in (preferred, 1 - preferred):
                    if arm in blocked_arms:
                        continue
                    candidate = copy.deepcopy(layout)
                    policy = candidate['manipulation']
                    policy.update(arm_index=arm, lift_height_m=lift, top_grasp_flip=flip)
                    policy['strike_heading_world_deg'] += offset
                    check = screen(candidate)
                    if check.get('passed'):
                        candidate['reachability'] = check
                        policy['grip_angle_deg'] = check['grip_angle_deg']
                        correspondence = candidate.setdefault('human_correspondence', {})
                        correspondence['strike_heading_adjustment_deg'] = layout.get('human_correspondence', {}).get('strike_heading_adjustment_deg', 0.0) + offset
                        correspondence.update(cpu_screen_failures=failures, lift_height_m=lift, top_grasp_flip=flip)
                        return candidate
                    failures.append(dict(arm_index=arm, heading_adjustment_deg=offset, lift_height_m=lift, top_grasp_flip=flip, result=check))
                    if any((phase in ('approach_hammer_grasp', 'grasp_hammer', 'lift_hammer') for phase in check.get('failed_phases', []))):
                        blocked_arms.add(arm)
    raise ValueError('Fixed-layout CPU screening failed: ' + json.dumps(failures))
