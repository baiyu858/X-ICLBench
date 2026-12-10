"""Mesh-checked mug pinch profiles used by the official cuRobo planner."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
import numpy as np
from scipy.spatial.transform import Rotation
from functools import lru_cache
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = ROOT / 'assets/t02_usd_bundle/single_wall_pinch_profiles.json'

@lru_cache(maxsize=1)
def profiles():
    if not PROFILE_PATH.is_file():
        raise ValueError('Missing official mug pinch profiles')
    return _public_loads(PROFILE_PATH.read_text())

def select_profile(category, source, sign):
    if source.get('scaled_mesh_verified'):
        if source.get('scaled_profile_version') != 'scaled_mesh_open_descent_v1' or source.get('finger_sign') != sign or (not source.get('fully_open_descent_checked')) or (source.get('pregrasp_command_m') != 0.044):
            raise ValueError('Scaled mug profile lacks native finite-pad/open-descent validation')
        return source
    for profile in profiles()['mugs'][str(category)]['profiles']:
        if abs(profile['angle_rad'] - source['angle_rad']) < 1e-06 and abs(profile['depth_below_rim_m'] - source['depth_below_rim_m']) < 1e-06 and (profile['finger_sign'] == sign):
            if not profile.get('fully_open_descent_checked') or profile['pregrasp_command_m'] != 0.044:
                raise ValueError('Mug profile lacks the full-open descent check')
            return profile
    raise ValueError('No mesh-checked finite-pad mug pinch for this angle/depth/sign')

def finger_roles(sign):
    return {'inner': 'link8' if sign > 0 else 'link7', 'outer': 'link7' if sign > 0 else 'link8'}

def cavity_probe_paths(profile, rim_z, state):
    """Short rays along the inner finger entry path in the cooked physics scene."""
    radial = np.array([np.cos(profile['angle_rad']), np.sin(profile['angle_rad']), 0.0])
    tangent = np.cross([0.0, 0.0, 1.0], radial)
    inner = np.asarray(profile['grasp_local_m']) - radial * (profile['pregrasp_command_m'] + 0.000404)
    r = Rotation.from_quat(np.roll(state['quaternion_wxyz'], -1)).as_matrix()
    p = np.asarray(state['position_m'])
    paths = []
    for offset in (np.zeros(3), tangent * 0.0045, -tangent * 0.0045, radial * 0.001, -radial * 0.001):
        local = inner + offset
        origin = local.copy()
        origin[2] = rim_z + 0.02
        length = origin[2] - (local[2] - 0.008)
        paths.append((p + r @ origin, -r[:, 2], float(length)))
    return paths

def measured_wall_pinch(pads_local, profile):
    """Classify actual pad centres relative to the source wall, not cup diameter."""
    roles = finger_roles(profile['finger_sign'])
    radial = np.array([np.cos(profile['angle_rad']), np.sin(profile['angle_rad'])])
    center = np.asarray(profile['body_center_xy_m'])
    inner = np.asarray(pads_local[roles['inner']])
    outer = np.asarray(pads_local[roles['outer']])
    values = np.r_[inner, outer]
    inner_radius = float(np.linalg.norm(inner[:2] - center))
    outer_radius = float(np.linalg.norm(outer[:2] - center))
    height_error = max(abs(inner[2] - profile['grasp_local_m'][2]), abs(outer[2] - profile['grasp_local_m'][2]))
    passed = bool(np.isfinite(values).all() and 0.0 < inner_radius < profile['inner_wall_radius_m'] + 0.0005 and (outer_radius > profile['outer_wall_radius_m'] - 0.0005) and (height_error < 0.004))
    return {'passed': passed, 'inner_finger': roles['inner'], 'outer_finger': roles['outer'], 'inner_pad_radius_m': inner_radius, 'outer_pad_radius_m': outer_radius, 'inner_wall_radius_m': profile['inner_wall_radius_m'], 'outer_wall_radius_m': profile['outer_wall_radius_m'], 'pad_height_error_m': float(height_error), 'pad_centres_in_mug_m': {name: np.asarray(value).tolist() for (name, value) in pads_local.items()}}

def pinch_centering_offset(pads_local, profile, deadband_m=0.00075):
    """Align the measured pad midline with the source mesh wall midline."""
    radial = np.array([np.cos(profile['angle_rad']), np.sin(profile['angle_rad']), 0.0])
    middle = (np.asarray(pads_local['link7']) + np.asarray(pads_local['link8'])) / 2
    wall = np.asarray(profile['source_wall_midpoint_local_m'])
    error = float((middle - wall) @ radial)
    if not np.isfinite(error) or abs(error) > 0.004:
        raise RuntimeError('Single-wall pinch center error exceeds bounded 4 mm correction')
    return np.zeros(3) if abs(error) < deadband_m else -error * radial
