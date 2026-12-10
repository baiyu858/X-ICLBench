"""Table proxy with the fixed mounting interface derived from the robot's own spheres."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np

def boxes_overlap(p, r, bounds, q, s, other_bounds):
    """Separating-axis test for a held object and an obstacle box."""
    (bounds, other_bounds) = (np.asarray(bounds), np.asarray(other_bounds))
    (c1, c2) = (p + r @ bounds.mean(axis=0), q + s @ other_bounds.mean(axis=0))
    (h1, h2) = ((bounds[1] - bounds[0]) / 2, (other_bounds[1] - other_bounds[0]) / 2)
    delta = c2 - c1
    if np.linalg.norm(delta) > np.linalg.norm(h1) + np.linalg.norm(h2):
        return False
    axes = [*r.T, *s.T, *(np.cross(a, b) for a in r.T for b in s.T)]
    for axis in axes:
        if np.linalg.norm(axis) > 1e-10 and abs(delta @ axis) > np.abs(r.T @ axis) @ h1 + np.abs(s.T @ axis) @ h2:
            return False
    return True

def mounted_table_scene(kinematics, table_height=0.0, thickness=0.05, extent=1.5):
    if kinematics.get('base_link') != 'base_link':
        raise ValueError('Mounting interface must be expressed in the fixed base_link frame')
    spheres = kinematics['collision_spheres']['base_link']
    active = [s for s in spheres if s['radius'] > 0 and s['center'][2] - s['radius'] < table_height and (s['center'][2] + s['radius'] > table_height - thickness)]
    if not active:
        rectangles = [(-extent, extent, -extent, extent)]
        hole = None
    else:
        centers = np.array([s['center'][:2] for s in active])
        radii = np.array([s['radius'] for s in active])[:, None]
        low = (centers - radii).min(axis=0) - 1e-06
        high = (centers + radii).max(axis=0) + 1e-06
        (x0, y0) = low
        (x1, y1) = high
        if not (-extent < x0 < x1 < extent and -extent < y0 < y1 < extent):
            raise ValueError('Mounting footprint is outside the table proxy')
        rectangles = [(-extent, x0, -extent, extent), (x1, extent, -extent, extent), (x0, x1, -extent, y0), (x0, x1, y1, extent)]
        hole = [low.tolist(), high.tolist()]
    scene = {'cuboid': {f'table_{i}': {'dims': [float(b - a), float(d - c), thickness], 'pose': [float((a + b) / 2), float((c + d) / 2), table_height - thickness / 2, 1.0, 0.0, 0.0, 0.0]} for (i, (a, b, c, d)) in enumerate(rectangles)}}
    return (scene, {'table_top_in_robot_base_m': table_height, 'fixed_base_support_exclusion_xy_m': hole, 'robot_collision_spheres_removed': 0, 'self_collision_disabled': False})
