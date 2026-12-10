"""Native hang_mugs thresholds plus release and post-release stability checks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import Point, Polygon
from t02_hook_policy import highest_tier_indices, CONTRACT_VERSION
VERSION = CONTRACT_VERSION

def _rotation(q):
    return Rotation.from_quat(np.roll(q, -1)).as_matrix()

def mug_metrics(state, initial, geometry, hooks, assigned_hook=None):
    (p, r) = (np.asarray(state['position_m']), _rotation(state['quaternion_wxyz']))
    frame = geometry['handle_frames'][0]
    functional_p = p + r @ frame[:3]
    functional_r = r @ _rotation(frame[3:])
    lift = float(p[2] - initial['position_m'][2])
    options = []
    for hook in hooks:
        if assigned_hook is not None and hook['index'] != assigned_hook:
            continue
        (hp, hr) = (np.asarray(hook['position_m']), np.asarray(hook['rotation']))
        distance = float(np.linalg.norm(functional_p - hp))
        z_angle = float(np.degrees(np.arccos(np.clip(functional_r[:, 2] @ hr[:, 2], -1, 1))))
        x_angle = float(np.degrees(np.arccos(np.clip(abs(functional_r[:, 0] @ hr[:, 0]), -1, 1))))
        local_p = r.T @ (hp - p)
        local_axis = r.T @ np.asarray(hook['axis'])
        threaded = False
        penetration = None
        if abs(local_axis[1]) > 0.5:
            t = (geometry['hole_center_local_m'][1] - local_p[1]) / local_axis[1]
            intersection = local_p + t * local_axis
            aperture = Polygon(geometry['hole_polygon_xz_m']).buffer(-hook['peg_radius_m'] - 0.0005)
            threaded = not aperture.is_empty and aperture.contains(Point(intersection[0], intersection[2])) and (-0.025 < t < hook['tip_projection_m'] - 0.002)
            penetration = float(hook['tip_projection_m'] - t)
        native = lift > 0.045 and functional_p[2] > 0.9 and (distance < 0.045) and (z_angle < 60) and (x_angle < 60)
        options.append({'hook': hook['index'], 'functional_distance_m': distance, 'functional_z_m': float(functional_p[2]), 'z_axis_angle_deg': z_angle, 'x_axis_angle_deg': x_angle, 'peg_through_handle_section': bool(threaded), 'peg_tip_beyond_handle_plane_m': penetration, 'thread_check_diagnostic_only': True, 'native_geometry_passed': bool(native), 'passed': bool(native)})
    if not options:
        return {'passed': False, 'failure': 'No assigned hook'}
    best = min(options, key=lambda x: (not x['passed'], x['functional_distance_m']))
    return {**best, 'lift_from_initial_m': lift, 'speed_m_s': state['speed'], 'angular_speed_rad_s': state['angular_speed']}

def evaluate(states, initial, geometry, hooks, assigned_hooks, grippers_open, parked, physics_dt=1 / 240):
    (failures, results) = ([], {})
    if not np.isfinite(physics_dt) or physics_dt <= 0:
        raise ValueError('Invalid physics dt')
    required = int(np.ceil(0.5 / physics_dt))
    if len(states) < required:
        failures.append(f'Fewer than {required} final state samples')
    if not grippers_open:
        failures.append('Grippers are not released')
    if not parked:
        failures.append('Arms have not returned to their initial parking joints')
    window = states[-required:]
    for label in ('mug0',):
        records = []
        for row in window:
            state = row[label]
            if not all((np.isfinite(np.asarray(state[key], float)).all() for key in ('position_m', 'quaternion_wxyz', 'speed', 'angular_speed'))):
                failures.append(label + ': nonfinite state')
                continue
            records.append(mug_metrics(state, initial[label], geometry['mugs'][str(state['category_idx'])], hooks, assigned_hooks.get(label)))
        passed = len(records) == required and all((row['passed'] for row in records))
        positions = np.asarray([row[label]['position_m'] for row in window])
        span = float(np.linalg.norm(np.ptp(positions, axis=0))) if len(positions) else float('inf')
        stable = span < 0.005 and records and (max((r['speed_m_s'] for r in records)) < 0.03) and (max((r['angular_speed_rad_s'] for r in records)) < 0.5)
        if not passed:
            failures.append(label + ': mug is not supported near the assigned hook')
        if not stable:
            failures.append(label + ': not stable after release')
        results[label] = {'passed': bool(passed and stable), 'position_span_m': span, 'last': records[-1] if records else None}
    top_indices = highest_tier_indices(geometry)
    assigned = assigned_hooks.get('mug0')
    if set(assigned_hooks) != {'mug0'} or assigned not in top_indices:
        failures.append('The mug is not assigned a highest-tier hook')
    return {'success': not failures, 'score': 100 if not failures else 0, 'target_hook_index': assigned, 'highest_tier_hook_indices': sorted(top_indices), 'mug_count': 1, 'failure_reasons': sorted(set(failures)), 'mugs': results, 'contract_version': VERSION, 'stable_window_s': 0.5, 'scope': 'mug supported near an assigned highest-tier hook with open grippers and stable post-release pose; section threading is diagnostic only'}
